# Phase 0 — stabilise Step 6 (10 Nov 2026)

## Fixed

- **Scanned PDFs were never OCR'd.** `pdf-parse` emits `-- 1 of 3 --` page
  markers even for pages with no text; three markers are 40 characters, so the
  `text.length < 30` "has a text layer" test passed and the OCR branch was
  skipped. A 3-page scan was stored as 40 characters of markers with zero
  fields. `hasTextLayer()` (`server/ingest.ts`) now ignores page markers when
  deciding whether a real text layer exists. Verified: the same 5-page scan now
  stores 5 pages and 504 characters of OCR text.
- **Cancelled reprocess answered HTTP 500.** `POST /api/documents/:id/reprocess`
  now maps `JobCancelledError` to **409** `{ status: 'cancelled' }`, matching the
  legacy upload route. The mapping lives in one shared `ingestFailure()` helper
  used by both routes, so the two can no longer drift.
- **Offline OCR assets were corrupt.** `data/tessdata/eng.traineddata` and
  `hin.traineddata` had been mangled by a text-mode round trip (both began with
  UTF-8 replacement bytes `efbfbd`), so Tesseract reported "LSTM requested, but
  not present" and OCR was unavailable. Replaced with the valid LSTM files from
  the local Tesseract install; `ocr_engine` now reports `active_eng_hin`.

## Verified in this environment

- Real OCR through the app: scanned PDF and PNG, English and Hindi, 93%
  confidence, correct text and page count; 4 fields extracted from the English
  card, Hindi text preserved verbatim.
- Real browser run (Chromium): drag & drop, single and multi-file upload,
  progress/stepper, duplicate detection, unsupported-format error, Retry, View
  modal, and Cancel (job cancelled at 55%, "Cancelled — nothing was stored").
- Cancellation: queued, running, mid-OCR, aborted upload, cancelled reprocess
  (409, previous result intact), same-name preservation, temp cleanup.
- `npm test` 189/189, `tsc --noEmit` clean, `npm run build` clean,
  `scripts/verify-upload-flow.mjs` 9/9.

# Step 6 — streaming upload, ingestion queue, offline fonts

## Added

### Backend

- `server/jobs.ts` — `JobQueue` with FIFO order, default concurrency 1
  (`INGEST_CONCURRENCY`), monotonic progress, stages
  `queued → saving → extracting → ocr → understanding → indexing → completed | failed | cancelled`,
  immediate cancel for queued jobs, cooperative cancel for running ones
  (`JobContext.throwIfCancelled`), pruning to the last 50 jobs, and a `done`
  promise that is always handled (no `unhandledRejection` from a fire-and-forget job).
- `server/upload.ts` — `receiveUpload()` streams the raw request body to
  `data/tmp/<uuid>.part` while computing SHA-256 (constant memory),
  `UploadTooLargeError`, `MAX_UPLOAD_MB`, `fileTypeFromName()`, temp cleanup on
  error/abort and `clearStaleTempFiles()` at startup.
- `server/ingest.ts` — `extractDocument()`, `ingestUpload()` and
  `reprocessStored()` with stage hooks, event-loop yields between heavy steps,
  `Reading page i of n` OCR detail, and strict cancellation semantics:
  a cancelled upload deletes its row and every managed file; a failure is stored
  as `failed` (and purged on retry); a reprocess writes nothing until the new
  result is complete.
- `server/db.ts` — `PRAGMA journal_mode=WAL`, `synchronous=NORMAL`,
  `busy_timeout=5000`, `foreign_keys=ON`; `applyDocumentResult()` writes
  fields + chunks + status in one transaction; `listFailedByHash()`.
- `server/fileStore.ts` — `data/tmp/` in the managed store,
  `storeOriginalFromFile()` (rename instead of a second write), `toDataUrl()` removed.
- `server/extract.ts` — `warmPdfParser()`: the first pdf-parse call initialises
  pdfjs (measured **1946 ms cold vs 7 ms warm**), so it now runs once before the
  server starts listening instead of stalling the first upload.
- `server.ts` — `POST /api/uploads` (raw body, 202 + `job_id`, 200 duplicate,
  400/413/422), `GET /api/jobs`, `GET /api/jobs/:id` (includes `document` when
  completed), `POST /api/jobs/:id/cancel`, `ingest_jobs_active` in
  `/api/diagnostics`, startup temp cleanup, `SAFEDOC_DATA_DIR` override.
  Legacy `POST /api/documents` and `POST /api/documents/:id/reprocess` now run
  through the same queue; `data_url` is no longer returned.

### Frontend

- `src/utils/storage.ts` — `uploadFile()` uses `XMLHttpRequest` with the raw
  `File` as the body and real upload progress; `getJob()`, `listJobs()`,
  `cancelJob()`. The base64 path is gone.
- `src/utils/documentProcessor.ts` — validate → upload → follow the job. All
  active jobs share **one** 500 ms polling timer that stops when the last job
  ends; cancel aborts the XHR or calls `cancelJob`.
- `src/components/DocumentsView.tsx` — real drag & drop, `multiple` input, one
  row per file with a six-step stepper, progress bar, server detail text
  (`Reading page 3 of 10`), per-file Cancel, Retry on failure, View for
  duplicates, batch summary (`3 indexed, 1 duplicate, 1 failed`), `aria-live`
  status and a progressbar role.
- `src/types/index.ts` — `IngestionStage` and the extended `IngestionJob`.

### Offline

- Removed the Google Fonts `<link>` tags from `index.html`.
- Added `@fontsource/plus-jakarta-sans` (300–800) and
  `@fontsource/jetbrains-mono` (400–600), imported in `src/main.tsx` so Vite
  bundles the WOFF2 files locally.

### Tests and tooling

- `tests/jobs.test.ts` — FIFO, concurrency 1 vs 2, monotonic progress, cancel
  queued/running, failure capture, pruning, done result, no unhandled rejection.
- `tests/upload.test.ts` — hash equality, multi-chunk, size cap cleanup, aborted
  stream cleanup, stale temp pruning, extension mapping, `MAX_UPLOAD_MB`.
- `tests/ingest.test.ts` — stage order, temp file move, cancel leaves no
  row/files, cancelled new version keeps the old one, failure + retry purge,
  duplicate, supersede on success only, cancelled reprocess keeps the old
  result, real text-PDF end to end.
- `tests/offline.test.ts` — static scan for non-loopback URLs.
- `tests/db.test.ts` — WAL / busy_timeout / foreign_keys assertions.
- `scripts/verify-upload-flow.mjs` — boots an isolated server and measures the
  acceptance criteria.

## Changed

- `package.json` — `"engines": { "node": ">=22.5.0" }`; the new test files are
  part of `npm test`.
- `README.md` — Node >= 22.5, upload flow diagram, environment table, offline
  guarantees.
- `.env.example` — `MAX_UPLOAD_MB`, `INGEST_CONCURRENCY`, `SAFEDOC_DATA_DIR`.

## Commands

```bash
npm install
npm test                                # node:test via tsx, one process per file
npx tsc --noEmit
npm run build
node scripts/verify-upload-flow.mjs     # VERBOSE=1 to see server logs
npm run dev                             # http://127.0.0.1:3000
```

## Not verified in this environment

- OCR quality on real camera photos and on printed Hindi scans: the fixtures are
  synthetic rendered images, not photographs. Hindi OCR was verified on a clean
  rendered page only.
- Cancellation *between* OCR pages of one document: the per-page check exists
  (`server/ingest.ts`), but the fixtures OCR in ~3 s per page and the cancel was
  observed during OCR, not exactly at a page boundary.
- Ollama answers were not exercised (out of scope; the answering logic is untouched).
