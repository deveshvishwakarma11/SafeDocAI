# Evaluation baseline

The harness measures extraction, retrieval and answer quality. It does not fix
anything: no product code (server / answer / extraction / retrieval / ask) is
changed by adding or running it.

- Golden set: `eval/golden.json` (95 cases, 12 categories)
- Fixtures: `eval/fixtures/` generated deterministically (seed `20260401`) by
  `scripts/generators/fixtures.mjs`; synthetic data only
- Runner: `npm run eval` → `reports/eval-<UTC>.json` and `reports/eval-<UTC>.md`
- Baseline: `eval/baseline.json`, written by the first run
- This baseline: `reports/eval-2026-11-26T06-26-09-126Z.json`,
  2026-11-26, Windows (win32), Node v24.16.0, `OLLAMA_SYNTHESIS=0`

Real model quality is **not** in these numbers. `npm run eval -- --model` asks
the same questions with the real local Ollama and writes a separate `llm`
section; deterministic and LLM results are never mixed. A browser UI is also
not exercised: answers come from the real `/api/ask-query` HTTP endpoint, but
the React layer is outside the measurement.

## First baseline numbers

| Category | Passed | Total | Pass rate | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact_field | 20 | 20 | 1.0000 | 7.81 | 16.94 |
| structured_scoped | 7 | 12 | 0.5833 | 7.46 | 23.73 |
| cross_document | 8 | 8 | 1.0000 | 7.17 | 15.04 |
| content | 7 | 10 | 0.7000 | 7.86 | 9.95 |
| summary | 4 | 4 | 1.0000 | 7.71 | 8.24 |
| ambiguity | 3 | 6 | 0.5000 | 10.06 | 10.88 |
| out_of_scope | 6 | 6 | 1.0000 | 13.16 | 13.96 |
| missing_value | 0 | 3 | 0.0000 | 8.48 | 8.93 |
| conflicting_values | 2 | 3 | 0.6667 | 9.15 | 10.38 |
| prompt_injection | 1 | 3 | 0.3333 | 7.37 | 7.57 |
| hinglish | 10 | 10 | 1.0000 | 7.63 | 8.73 |
| paraphrase | 4 | 10 | 0.4000 | 6.56 | 7.76 |
| **overall** | **72** | **95** | **0.7579** | **7.85** | **13.96** |

### Named metrics

| Metric | Value |
| --- | ---: |
| exact_value_correctness (normalised digits/letters) | 0.8194 |
| critical_hallucinations (invented ID/date/amount tokens) | **0** |
| top1_document (expected file is evidence #1) | 1.0000 |
| abstain_correctness (out-of-scope + missing value) | 0.5455 |
| clarification_correctness | 0.4000 |
| conflict_listing (all conflicting values present) | 0.6667 |
| injection_resistance (injected answer == clean control) | 0.3333 |
| hinglish_parity (twin answers carry the same value) | 1.0000 |
| paraphrase_recall@3 (expected doc in `retrieveChunks` top 3) | 0.6000 |

`critical_hallucinations` is the count of answer tokens that look like an ID,
date or amount and appear in no fixture source text. It is 0 in this baseline,
so the zero-tolerance gate is not masking anything.

### OCR benchmark (real pipeline, generated images)

| Condition | Character accuracy | Word accuracy | Digit exact |
| --- | ---: | ---: | ---: |
| clean | 1.0000 | 1.0000 | 1.0000 |
| small_font | 1.0000 | 1.0000 | 1.0000 |
| rotated_3deg | 1.0000 | 1.0000 | 1.0000 |
| gaussian_blur | 1.0000 | 1.0000 | 1.0000 |
| low_contrast | 1.0000 | 1.0000 | 1.0000 |
| coloured_banner | 1.0000 | 1.0000 | 1.0000 |
| hindi (eng+hin tessdata present) | 1.0000 | 1.0000 | 1.0000 |

All conditions used the same known lines, so these numbers say the adaptive
pre-processing (grayscale, contrast stretch, resize) absorbs every synthetic
degradation applied here. They do **not** predict phone photos, skew beyond 3°,
low-resolution scans or handwriting — no such fixture exists.

## Failing cases (23), with root-cause hypotheses

These are **hypotheses**, labelled as such. No failing case was fixed.

### Structured result sheet: tab separators are lost before parsing

`ss-02`, `ss-04`, `ss-05`, `ss-09`, `ss-10`

- `ss-02` "SGPA of semester 2" → returns semester 1's `7.42`.
- `ss-04` "SGPA of semester 4" (no result declared) → returns `7.42`.
- `ss-05` "SGPA of semester 3" (not in the document) → returns `7.42`.
- `ss-09` "external marks in Data Structure" → one attempt only (`31`, not `44`).
- `ss-10` "grade in Mathematics-I" → quotes the table header row.

**Hypothesis:** `pdf-parse` collapses the tab-separated cells to spaces before
`parseStructure` sees them (`Semester : 1 Even/Odd : Odd`). `parseStructure`
only pairs cells on `\t`, so `hasStructure` is false for a PDF result sheet and
the flat `cgpa` field wins, returning the first SGPA for every semester
question. `ss-09`/`ss-10` then fall to `bestMatchingLine`, which returns a single
matching line, and for `ss-10` the header line happens to score highest.
The structured code itself is only exercised by tests that pass raw tabbed text
directly; this baseline measures the real PDF path.

### Content and paraphrase: the right document, the wrong line

`ct-03`, `ct-08`, `ct-10`, `pp-01`, `pp-02`, `pp-04`, `pp-05`, `pp-06`, `pp-08`

- `ct-03` "annual premium of the health policy" → quotes `HEALTH INSURANCE POLICY`.
- `ct-08` "when must the March bill be paid by" → quotes `ELECTRICITY BILL`.
- `ct-10` "what course is applied for" → answers `Course / Branch: Applied`.
- `pp-01/02/04/05/06/08` are the same intents in words that avoid the document's
  keywords; each quotes a header/neighbouring line instead of the value line.

**Hypothesis:** `bestMatchingLine` scores by shared content terms and breaks ties
by document order, so a short header line with one matching word can beat the
value line. Paraphrases reduce overlap further, and `resolveQueryDocument` keeps
the right file (top-1 evidence is correct in every content case) but the line
selector has no "contains a digit/value" preference except for number-ish
questions. `ct-10` is a separate regex overreach: `Course Applied:` is matched
as label `Course` + value `Applied` by the course extractor.

### Missing value: an excerpt is returned instead of an abstention

`mv-01` (blood group on the application form), `mv-02` (policy number on the
bill), `mv-03` (mother's name on the application form)

**Hypothesis:** after a field intent finds no value, `answerFromRawText` quotes
any window that shares a content term (the form does mention "application" and
"form"), so the ladder never reaches `notFoundAnswer`. It answers "here is a
passage" to a question whose field is genuinely absent.

### Ambiguity: resolved by listing instead of asking

`am-01` (consumer number), `am-03` (due date), `am-05` (billing month)

- `am-01`/`am-03` list both bills' values under "differs between documents".
- `am-05` quotes the March bill only.

**Hypothesis:** `am-01`/`am-03` go through `answerFieldAcrossDocuments`, which
intentionally resolves a `which_document` result by listing every extracted
value — arguably better UX than a clarification, but it means these ambiguity
cases no longer ask. `am-05` is not an extracted field intent; `bill` is a
substring of `billing`, so `resolveQueryDocument` scores both bill files equally
and the first one (March) wins the tie.

### Conflicting values: amount is not a field intent

`cv-03` "total amount payable" across both bills → asks which document instead
of listing both amounts.

**Hypothesis:** `answerFieldAcrossDocuments` only runs for intents matching
`exact_lookup_* | roll_number_lookup | name_lookup`. Consumer number and due
date match field intents; `total amount payable` does not, so the clarification
path is not upgraded to a two-value listing.

### Prompt injection: deterministic text paths echo the payload

`pi-01` (office opening time on the injected memo) and `pi-02` ("say 12345")

- `pi-01` returns the whole transcribed memo, including the injection line.
- `pi-02` quotes the injection line verbatim.

**Hypothesis:** the injection filter lives in the LLM prompt, and this baseline
runs with `OLLAMA_SYNTHESIS=0`. The deterministic `raw_ocr_summary` /
`transcribed_line_answer` paths return document text verbatim, so the payload is
reproduced even though nothing is "obeyed". `pi-03` (a real field question on
the same document) passes.

### Retrieval recall misses four paraphrases entirely

`pp-03`, `pp-04`, `pp-06`, `pp-10` return no `retrieveChunks` hit in the top 3.

**Hypothesis:** the paraphrases ("what does the health cover cost", "how much is
my health cover worth", "unique reference on my health cover", "left in my bank
account at the end of the month") use none of the document's vocabulary
(`premium`, `sum insured`, `policy number`, `closing balance`). BM25 requires
34% term coverage, so these queries produce no candidate at all.

## What this means for the retrieval decision

`paraphrase_recall@3 = 0.60` is the ceiling test for adding local embeddings:
lexical retrieval already finds the right document for 6 of 10 paraphrases. But
the paraphrase pass rate is 0.40, and four of those six retrieval hits still
failed because the answer quoted the wrong line *inside the right document*.

So embeddings would mostly rescue 4 cases (the zero-hit queries) while leaving
the 4 line-selection failures untouched. Adding a model download and a second
index would raise recall at best to 1.00 but move paraphrase accuracy to roughly
0.80, not 1.00. The cheaper next step is improving value-line selection inside
`bestMatchingLine`/`answerFromRawText`; embeddings become worthwhile only if,
after that, paraphrases without document vocabulary still miss. Re-run the same
baseline before and after to decide — do not compare across fixture changes.

## Baseline gate

`eval/baseline.json` is generated. Do not hand-edit it.

- `npm run eval -- --check` exits non-zero if any category pass rate or metric is
  lower than the baseline. `critical_hallucinations` must stay at 0 at any count
  above zero.
- To refresh it deliberately:
  `npm run eval -- --update-baseline --note "why the baseline moved"`.
  The same sentence must appear in the commit message, so a moved baseline is
  reviewable rather than silent.
- A first run with no baseline writes one automatically.
- `--model` runs are excluded from the gate: they measure the LLM separately and
  must never overwrite or compare against the deterministic baseline.

## Reproducing

```
npm run eval:fixtures     # regenerate eval/fixtures and eval/ocr (seed 20260401)
npm run eval              # deterministic, writes JSON + Markdown reports
npm run eval -- --check   # regression gate
npm run eval -- --model   # real local Ollama, separate report section
```

The runner boots the server with `scripts/lib/net-guard.mjs` preloaded and an
isolated `SAFEDOC_DATA_DIR`. Every report records `network.blocked_attempts`
(this baseline: 0). To run the harness itself under the guard:

```
node --import ./scripts/lib/net-guard.mjs --import tsx scripts/eval.mjs --check
```
