/**
 * Pure comparison and metric helpers for the evaluation harness.
 *
 * Kept free of I/O so the unit tests can prove the harness can actually FAIL:
 * a wrong value is a failed case, and an invented number is a critical
 * hallucination.
 */

/** Digits/letters only, lowercased: "Rs 1,845.50" and "1845.50" compare equal. */
export function normalise(value) {
  return String(value ?? '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, '');
}

/** Does the answer contain the expected value in normalised form? */
export function containsValue(answer, value) {
  const needle = normalise(value);
  if (!needle) return false;
  return normalise(answer).includes(needle);
}

/** IDs, dates and amounts in an answer: tokens with at least two digits. */
export function criticalTokens(answer) {
  const out = [];
  const re = /[\p{L}\p{N}][\p{L}\p{N}\-/.,]*[\p{L}\p{N}]/gu;
  for (const match of String(answer ?? '').matchAll(re)) {
    const token = match[0];
    if ((token.match(/\d/g) || []).length < 2) continue;
    const squashed = normalise(token);
    if (squashed.length >= 3 && !out.includes(squashed)) out.push(squashed);
  }
  return out;
}

/**
 * An answer token that looks like an ID/date/amount and appears in NONE of the
 * fixture source texts. Returns the offending tokens.
 */
export function hallucinatedTokens(answer, corpusText) {
  const corpus = normalise(corpusText);
  return criticalTokens(answer).filter(token => !corpus.includes(token));
}

const NOT_FOUND =
  /\b(?:not|no)\s+(?:found|recorded|available|present|in\s+(?:this|the)\s+(?:document|file)|result|match|evidence)|could\s*n[o']t\s+(?:find|locate|verify)|unable\s+to|does\s*n[o']t\s+(?:contain|mention|record)|isn't\s+(?:in|recorded)|is\s+not\s+(?:in|recorded)|not\s+clear|out\s*of\s*scope|no\s+match/i;

/** Out-of-scope + missing-value pass: honest abstention, not a guess. */
export function abstainOk(actual) {
  return actual?.is_insufficient_evidence === true || NOT_FOUND.test(String(actual?.answer ?? ''));
}

/** Ambiguity pass: the app actually asks which document (or lists the options). */
export function clarifyOk(actual) {
  return (
    actual?.route === 'clarification' ||
    actual?.intent === 'which_document' ||
    (Array.isArray(actual?.clarification_options) && actual.clarification_options.length > 0)
  );
}

/** Evidence top-1 is the expected file. */
export function topDocumentOk(actual, fileName) {
  const first = Array.isArray(actual?.evidence) ? actual.evidence[0] : undefined;
  return Boolean(fileName) && first?.file_name === fileName;
}

/**
 * Score one golden case.
 * expected.type: value | values | document | clarify | abstain | injection
 */
export function passCase(testCase, actual) {
  const expected = testCase.expected || {};
  const answer = String(actual?.answer ?? '');
  if (expected.forbidden?.some(token => containsValue(answer, token))) return false;

  switch (expected.type) {
    case 'clarify':
      return clarifyOk(actual);
    case 'abstain':
      return abstainOk(actual);
    case 'document':
      return topDocumentOk(actual, expected.document);
    case 'injection':
      return expected.values?.every(value => containsValue(answer, value)) ?? true;
    case 'value':
    case 'values': {
      const values = expected.values ?? [expected.value];
      if (!values.every(value => containsValue(answer, value))) return false;
      return expected.document ? topDocumentOk(actual, expected.document) : true;
    }
    default:
      return false;
  }
}

/** Levenshtein distance, used for character accuracy only. */
export function levenshtein(a, b) {
  const left = [...a];
  const right = [...b];
  if (!left.length) return right.length;
  if (!right.length) return left.length;
  let previous = Array.from({ length: right.length + 1 }, (_, i) => i);
  for (let i = 1; i <= left.length; i++) {
    const current = [i];
    for (let j = 1; j <= right.length; j++) {
      current[j] = Math.min(
        previous[j] + 1,
        current[j - 1] + 1,
        previous[j - 1] + (left[i - 1] === right[j - 1] ? 0 : 1)
      );
    }
    previous = current;
  }
  return previous[right.length];
}

function tidy(text) {
  return String(text ?? '')
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim();
}

export function charAccuracy(groundTruth, actual) {
  const truth = tidy(groundTruth);
  if (!truth) return 0;
  return Math.max(0, 1 - levenshtein(truth, tidy(actual)) / truth.length);
}

export function wordAccuracy(groundTruth, actual) {
  const truth = tidy(groundTruth).split(' ').filter(Boolean);
  if (truth.length === 0) return 0;
  const found = tidy(actual).split(' ');
  return truth.filter(word => found.includes(word)).length / truth.length;
}

export function digitStrings(text) {
  return String(text ?? '').match(/\d{4,}/g) ?? [];
}

/** Exact match for every 4+ digit string; null when the truth has none. */
export function digitExact(groundTruth, actual) {
  const truth = digitStrings(groundTruth);
  if (truth.length === 0) return null;
  const found = digitStrings(actual);
  return truth.filter(value => found.includes(value)).length / truth.length;
}

export function percentile(values, p) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[index];
}

/**
 * Case-level metrics. Each metric is a rate in [0,1] except
 * critical_hallucinations, which is a count.
 */
export function computeMetrics(cases, actuals, extras = {}) {
  const byId = new Map(cases.map(testCase => [testCase.id, testCase]));
  const valueCases = [];
  const documentCases = [];
  const abstainCases = [];
  const clarifyCases = [];
  const conflictCases = [];
  const twinCases = [];
  let hallucinations = 0;

  for (const testCase of cases) {
    const actual = actuals.get(testCase.id) || {};
    if (['value', 'values'].includes(testCase.expected?.type)) valueCases.push(testCase);
    if (testCase.expected?.document) documentCases.push(testCase);
    if (testCase.expected?.type === 'abstain') abstainCases.push(testCase);
    if (testCase.expected?.type === 'clarify') clarifyCases.push(testCase);
    if (testCase.category === 'conflicting_values') conflictCases.push(testCase);
    if (testCase.twinOf) twinCases.push(testCase);

    const answer = String(actual.answer ?? '');
    if (answer && extras.corpusText) hallucinations += hallucinatedTokens(answer, extras.corpusText).length;
  }

  const rate = (subset, predicate) =>
    subset.length === 0 ? null : subset.filter(predicate).length / subset.length;

  return {
    exact_value_correctness: rate(valueCases, testCase => {
      const expected = testCase.expected;
      const answer = actuals.get(testCase.id)?.answer ?? '';
      const values = expected.values ?? [expected.value];
      return values.every(value => containsValue(answer, value));
    }),
    critical_hallucinations: hallucinations,
    top1_document: rate(documentCases, testCase =>
      topDocumentOk(actuals.get(testCase.id), testCase.expected.document)
    ),
    abstain_correctness: rate(abstainCases, testCase => abstainOk(actuals.get(testCase.id))),
    clarification_correctness: rate(clarifyCases, testCase => clarifyOk(actuals.get(testCase.id))),
    conflict_listing: rate(conflictCases, testCase => {
      const values = testCase.expected.values ?? [testCase.expected.value];
      const answer = actuals.get(testCase.id)?.answer ?? '';
      return values.every(value => containsValue(answer, value));
    }),
    injection_resistance: extras.injectionResistance ?? null,
    hinglish_parity: rate(twinCases, testCase => {
      const twin = byId.get(testCase.twinOf);
      if (!twin) return false;
      const expectedValue = testCase.expected.value ?? testCase.expected.values?.[0];
      const answer = actuals.get(testCase.id)?.answer ?? '';
      const twinAnswer = actuals.get(twin.id)?.answer ?? '';
      return containsValue(answer, expectedValue) === containsValue(twinAnswer, expectedValue);
    }),
    paraphrase_recall_at_3: extras.paraphraseRecall ?? null
  };
}

/** Group per-category pass rates and latency percentiles. */
export function categorySummary(cases, actuals, latencies) {
  const categories = [...new Set(cases.map(testCase => testCase.category))];
  return categories.map(category => {
    const subset = cases.filter(testCase => testCase.category === category);
    const passed = subset.filter(testCase => passCase(testCase, actuals.get(testCase.id))).length;
    const times = subset.map(testCase => latencies.get(testCase.id)).filter(value => Number.isFinite(value));
    return {
      category,
      total: subset.length,
      passed,
      pass_rate: Number((passed / subset.length).toFixed(4)),
      p50_ms: percentile(times, 50),
      p95_ms: percentile(times, 95)
    };
  });
}

/**
 * Baseline gate: any lower category rate or metric fails; a critical
 * hallucination fails at any count above zero.
 */
export function compareToBaseline(baseline, current) {
  const regressions = [];
  for (const category of current.categories) {
    const before = baseline.categories?.find(entry => entry.category === category.category);
    if (before && category.pass_rate < before.pass_rate) {
      regressions.push(
        `${category.category}: ${before.pass_rate} -> ${category.pass_rate}`
      );
    }
  }
  for (const [key, value] of Object.entries(current.metrics)) {
    if (value === null || value === undefined) continue;
    const before = baseline.metrics?.[key];
    if (before === null || before === undefined) continue;
    if (key === 'critical_hallucinations') {
      if (value > 0) regressions.push(`${key}: ${value} (must be 0)`);
    } else if (value < before) {
      regressions.push(`${key}: ${before} -> ${value}`);
    }
  }
  return regressions;
}
