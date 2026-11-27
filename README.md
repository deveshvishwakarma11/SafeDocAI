# SafeDocAI

Local-first personal document intelligence. Upload PDFs/images, ask questions in
English, Hindi or Hinglish, and get answers grounded in your own documents.
Everything runs on your machine: no cloud APIs, no telemetry.

## Run

Prerequisites: **Node.js >= 22.5** (the server uses `node:sqlite`), optional
[Ollama](https://ollama.com) with `ollama pull qwen2.5:3b`.
OCR language data lives in `data/tessdata/` (`eng`, `hin`).

`npm install` and `ollama pull qwen2.5:3b` are the only steps that need the
internet — once. After that the app, the OCR models and the fonts are offline.

```bash
npm install
cp .env.example .env     # optional
npm run dev              # http://127.0.0.1:3000
npm test
node scripts/verify-upload-flow.mjs   # measures the upload flow end to end
```

## How an upload is processed

1. `POST /api/uploads?fileName=...` streams the raw bytes to `data/tmp/` while
   hashing them — no base64, no JSON copy — and answers **202** with a `job_id`.
   The request is never held open for OCR.
2. An exact duplicate is answered **200 duplicate** before anything is queued.
3. One job runs at a time (`INGEST_CONCURRENCY`, default 1). The UI polls
   `GET /api/jobs/:id` with a single timer for all files and shows
   `Queued → Uploading → Reading text (OCR) → Understanding → Indexing → Done`.
4. Cancel aborts the XHR while uploading, or asks the queue to stop at the next
   safe point. A cancelled upload leaves no row and no files; a reprocess never
   overwrites the previous result until the new one is complete. A previous
   version of the same file name stays intact.
5. The original is moved into `data/documents/`, fields and chunks are written in
   one transaction, and an older version of the same file name becomes
   `superseded` only after the new one succeeds.

### Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` / `HOST` | `3000` / `127.0.0.1` | Loopback only. |
| `MAX_UPLOAD_MB` | `50` | Per-file upload cap. |
| `INGEST_CONCURRENCY` | `1` | Parallel ingestion jobs. |
| `OCR_RESCUE` | `1` | One extra colour OCR pass on poor results. |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Loopback only. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local model. |
| `OLLAMA_SYNTHESIS` | `1` | `0` disables LLM answers. |
| `OLLAMA_NUM_THREAD` | half the cores | CPU threads for generation. |
| `OLLAMA_TIMEOUT_MS` | `60000` | One generation cap. |
| `SAFEDOC_DATA_DIR` | `./data` | Store root (tests and verification). |

## Backup

SQLite runs in WAL mode: while `safedoc.sqlite-wal` exists, copying only
`safedoc.sqlite` can lose recent data. Pick one:

- Stop the app, then copy `safedoc.sqlite`, `safedoc.sqlite-wal` and
  `safedoc.sqlite-shm` from `data/` together; or
- Make a consistent single-file copy at any time with SQLite itself:

```bash
node -e "const {DatabaseSync}=require('node:sqlite');const db=new DatabaseSync('data/safedoc.sqlite');db.exec(\"VACUUM INTO 'backup-safedoc.sqlite'\");db.close()"
```

Originals live in `data/documents/` and derived JSON in `data/understood/`.
During deletion the original is briefly moved to `data/trash/`; back up the
whole `data/` folder (including any non-empty `trash/`) to keep the library
usable.

## Deletion recovery

Deleting a document removes its derived files, moves the original into
`data/trash/`, then deletes the SQLite row. If the row survives, the original is
restored. On startup, an interrupted deletion is reconciled: a quarantine copy
with a live row is restored, a copy without a row is purged, and abandoned
`.part` files are discarded. A visible document whose original is gone and has
no recoverable copy is marked `failed` with a clear message; its extracted text
and chunks are kept. Superseded versions keep their originals, so they are
included in the same integrity check.

## How a question is answered

1. **Exact fields** (roll number, DOB, amount...) come straight from SQLite. Instant, no model.
2. **Content search**: the server picks the document by what it *says* (BM25 over stored chunks), not only by file name. It asks "which document?" only when two files genuinely match.
3. **Local LLM** (Ollama) answers from just the top 3 chunks (~800 chars prompt). Stop cancels generation immediately.
4. **Verification**: every ID/date/amount in the answer must appear in the retrieved text. Otherwise you get the document's own passage or an honest "couldn't verify", never an unverified number or ID.
   Names and ordinary words are not checked this way — only identifiers, dates and amounts.

No model running? Steps 1, 2 and the verbatim passage still work.

### Result sheets, statements and other multi-section documents

Documents that repeat sections (sessions, semesters, periods) and tables are parsed
into **scoped facts** and **table rows** (`server/structure.ts`). Questions like
"Semester 3 ka SGPA", "Maths-I ke marks", "kis subject me fail hua" are answered
exactly from that structure. A value that exists in several sections (e.g. the SGPA of
semester 1 in a regular and a back session) is shown for **every** section, never
collapsed to the first one. Chunks follow the sections too, so a table is kept whole when it fits in one chunk.

The browser client no longer answers from stored fields itself: the server owns every answer.

## Privacy

- Server listens on `127.0.0.1` only.
- Originals, SQLite and derived artifacts stay under `data/` (git-ignored).
- Ollama is called over loopback only.
- Fonts and OCR data are bundled locally; `tests/offline.test.ts` fails the build
  if any non-loopback URL appears in the app shell, `src/` or `server/`.

Product docs: PRD, TRD and App Flow (kept outside this repo).
