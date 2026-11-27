/**
 * Product copy must not claim capabilities the local implementation does not have.
 * Explicit limits such as "not embeddings" and "unencrypted" are allowed.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const BANNED = [
  /AI embeddings/i,
  /Semantic RAG/i,
  /cannot be fabricated/i,
  /Offline Verified/i,
  /Verified against source/i,
  /Vector Embeddings/i,
  /Vector Search/i,
  /Vector Index/i,
  /(?:['"])verified(?:['"])/,
  /Zero Hallucination/i,
  /100% private/i,
  /100% privacy/i,
  /guaranteed/i,
  /bank-grade/i,
  /military-grade/i,
  /secure vault/i,
  /encrypted at rest/i,
  /zero leak/i,
  /always accurate/i
];
const ALLOWED = /(?:not|no) embeddings|not encrypted|unencrypted|no encryption/i;

function walk(dir: string, files: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'node_modules' || entry.name === 'dist' || entry.name === 'data') continue;
      walk(full, files);
    } else if (/\.(ts|tsx)$/.test(entry.name)) {
      files.push(full);
    }
  }
  return files;
}

test('source and product metadata contain no misleading capability claims', () => {
  const files = [
    ...walk(path.join(ROOT, 'src')),
    path.join(ROOT, 'index.html'),
    path.join(ROOT, 'README.md'),
    path.join(ROOT, 'metadata.json')
  ];
  const offenders: string[] = [];

  for (const file of files) {
    const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
    lines.forEach((line, index) => {
      if (ALLOWED.test(line)) return;
      for (const pattern of BANNED) {
        if (pattern.test(line)) {
          offenders.push(`${path.relative(ROOT, file)}:${index + 1}: ${line.trim()}`);
          break;
        }
      }
    });
  }

  assert.deepEqual(offenders, [], `Misleading claims found:\n${offenders.join('\n')}`);
});
