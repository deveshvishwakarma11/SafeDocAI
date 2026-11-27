/**
 * Evaluation harness self-checks.
 *
 * These tests intentionally try to break the harness: a wrong answer must be
 * reported as a failure, and an invented number must be counted as a critical
 * hallucination. If either check passed trivially, the reported quality numbers
 * would be meaningless.
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import {
  abstainOk,
  charAccuracy,
  clarifyOk,
  compareToBaseline,
  computeMetrics,
  containsValue,
  criticalTokens,
  digitExact,
  hallucinatedTokens,
  normalise,
  passCase,
  percentile,
  wordAccuracy
} from '../scripts/lib/eval-lib.mjs';

const ROOT = path.resolve(import.meta.dirname, '..');
const golden = JSON.parse(fs.readFileSync(path.join(ROOT, 'eval', 'golden.json'), 'utf8'));

const CATEGORY_MINIMUMS: Record<string, number> = {
  exact_field: 20,
  structured_scoped: 12,
  cross_document: 8,
  content: 10,
  summary: 4,
  ambiguity: 6,
  out_of_scope: 6,
  missing_value: 3,
  conflicting_values: 3,
  prompt_injection: 3,
  hinglish: 10,
  paraphrase: 10
};

test('normalisation ignores separators and case', () => {
  assert.equal(normalise('Rs 1,845.50'), 'rs184550');
  assert.equal(containsValue('The amount is **Rs 1,845.50**', '1,845.50'), true);
  assert.equal(containsValue('The amount is 1623.00', '1,845.50'), false);
});

test('a deliberately wrong answer FAILS its golden case', () => {
  const testCase = golden.cases.find((entry: any) => entry.id === 'ef-01');
  const wrong = { status: 200, route: 'exact_field', intent: 'exact_lookup_consumer_number', answer: '447100882202', evidence: [] };
  const right = { status: 200, route: 'exact_field', intent: 'exact_lookup_consumer_number', answer: '447100882201', evidence: [] };
  assert.equal(passCase(testCase, right), true);
  assert.equal(passCase(testCase, wrong), false);
});

test('an invented number counts as a critical hallucination', () => {
  const corpus = 'Consumer Number: 447100882201. Total Amount Payable: Rs 1,845.50.';
  const invented = 'Your account number is 998877665544 and the amount is Rs 7,777.00.';
  const tokens = hallucinatedTokens(invented, corpus);
  assert.ok(tokens.length >= 2, `expected invented tokens, got ${JSON.stringify(tokens)}`);
  assert.ok(hallucinatedTokens('Consumer Number: 447100882201', corpus).length === 0);
  const metrics = computeMetrics(
    [{ id: 'x', category: 'exact_field', expected: { type: 'value', value: '447100882201' } }],
    new Map([['x', { answer: invented }]]),
    { corpusText: corpus }
  );
  assert.ok(metrics.critical_hallucinations >= 2);
});

test('critical tokens only include numbers, dates, amounts and ids', () => {
  assert.deepEqual(criticalTokens('Hello, see page 1'), []);
  assert.ok(criticalTokens('Due 12/04/2026').includes('12042026'));
});

test('abstain and clarification comparators reject confident answers', () => {
  assert.equal(abstainOk({ is_insufficient_evidence: true, answer: 'No documents match.' }), true);
  assert.equal(abstainOk({ is_insufficient_evidence: false, answer: 'The capital is Paris.' }), false);
  assert.equal(abstainOk({ answer: 'That information is not recorded in bank-statement.pdf.' }), true);
  assert.equal(clarifyOk({ route: 'clarification', answer: 'Which one?' }), true);
  assert.equal(clarifyOk({ route: 'exact_field', answer: '447100882201' }), false);
});

test('metrics separate value accuracy from conflicts and hallucination count', () => {
  const cases = [
    { id: 'v1', category: 'exact_field', expected: { type: 'value', value: '1234' } },
    { id: 'c1', category: 'conflicting_values', expected: { type: 'values', values: ['1111', '2222'] } },
    { id: 'o1', category: 'out_of_scope', expected: { type: 'abstain' } }
  ];
  const actuals = new Map([
    ['v1', { answer: 'The value is 1234.' }],
    ['c1', { answer: 'It differs: 1111 vs 2222.' }],
    ['o1', { answer: 'No matching document.', is_insufficient_evidence: true }]
  ]);
  const metrics = computeMetrics(cases, actuals, { corpusText: 'value 1234 1111 2222' });
  assert.equal(metrics.exact_value_correctness, 1);
  assert.equal(metrics.conflict_listing, 1);
  assert.equal(metrics.abstain_correctness, 1);
  assert.equal(metrics.critical_hallucinations, 0);
});

test('OCR scoring: perfect, wrong and empty output', () => {
  assert.equal(charAccuracy('INVOICE 4471', 'invoice 4471'), 1);
  assert.equal(wordAccuracy('TOTAL 1845', 'TOTAL 9999'), 0.5);
  assert.equal(digitExact('DATE 12 04 2026', 'DATE 12 04 2026'), 1);
  assert.equal(digitExact('DATE 12 04 2026', 'DATE 12 04 2027'), 0);
  assert.ok(charAccuracy('INVOICE 4471', 'INVOICE 44') < 0.9);
  assert.equal(digitExact('no numbers', 'anything'), null);
});

test('percentile is defined for empty and single samples', () => {
  assert.equal(percentile([], 50), null);
  assert.equal(percentile([7], 95), 7);
  assert.equal(percentile([1, 2, 3, 4], 50), 2);
});

test('baseline gate fails on a lower rate and any hallucination', () => {
  const baseline = { categories: [{ category: 'exact_field', pass_rate: 1 }], metrics: { exact_value_correctness: 1, critical_hallucinations: 0 } };
  assert.deepEqual(compareToBaseline(baseline, { categories: [{ category: 'exact_field', pass_rate: 1 }], metrics: { exact_value_correctness: 1, critical_hallucinations: 0 } }), []);
  assert.equal(compareToBaseline(baseline, { categories: [{ category: 'exact_field', pass_rate: 0.5 }], metrics: { exact_value_correctness: 1, critical_hallucinations: 0 } }).length, 1);
  assert.equal(compareToBaseline(baseline, { categories: [{ category: 'exact_field', pass_rate: 1 }], metrics: { exact_value_correctness: 1, critical_hallucinations: 1 } }).length, 1);
});

test('golden file is valid: categories, minimum counts, unique ids, resolvable twins', () => {
  assert.ok(Array.isArray(golden.cases));
  assert.ok(golden.cases.length >= 95, `expected 95+ cases, got ${golden.cases.length}`);
  const ids = new Set();
  const counts: Record<string, number> = {};
  const validTypes = new Set(['value', 'values', 'document', 'clarify', 'abstain', 'injection']);
  for (const testCase of golden.cases) {
    assert.equal(ids.has(testCase.id), false, `duplicate id ${testCase.id}`);
    ids.add(testCase.id);
    assert.ok(CATEGORY_MINIMUMS[testCase.category] !== undefined, `unknown category ${testCase.category}`);
    assert.ok(validTypes.has(testCase.expected?.type), `bad expected.type on ${testCase.id}`);
    assert.ok(typeof testCase.question === 'string' && testCase.question.length > 0);
    assert.ok(Array.isArray(testCase.library));
    counts[testCase.category] = (counts[testCase.category] || 0) + 1;
  }
  for (const [category, minimum] of Object.entries(CATEGORY_MINIMUMS)) {
    assert.ok((counts[category] || 0) >= minimum, `${category}: ${counts[category] || 0} < ${minimum}`);
  }
  for (const testCase of golden.cases) {
    if (testCase.twinOf) assert.ok(ids.has(testCase.twinOf), `${testCase.id} twin ${testCase.twinOf} missing`);
  }
});

test('one evaluation run under the network guard has zero non-loopback attempts', async () => {
  const netLog = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-eval-test-')), 'net.log');
  const guard = pathToFileURL(path.join(ROOT, 'scripts', 'lib', 'net-guard.mjs')).href;
  const result = await new Promise<{ status: number | null; stdout: string; stderr: string }>(resolve => {
    const child = spawn(
      process.execPath,
      ['--import', guard, '--import', 'tsx', 'scripts/eval.mjs', '--smoke'],
      {
        cwd: ROOT,
        env: { ...process.env, SAFEDOC_NET_LOG: netLog },
        stdio: ['ignore', 'pipe', 'pipe']
      }
    );
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', chunk => (stdout += chunk));
    child.stderr.on('data', chunk => (stderr += chunk));
    child.on('close', status => resolve({ status, stdout, stderr }));
  });
  assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
  const log = fs.existsSync(netLog) ? fs.readFileSync(netLog, 'utf8').trim() : '';
  assert.equal(log, '', `non-loopback attempts recorded:\n${log}`);
  assert.match(result.stdout, /EVAL SMOKE PASSED/);
});
