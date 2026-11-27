import express, { Request, Response } from 'express';
import { createServer as createViteServer } from 'vite';
import path from 'node:path';
import fs from 'node:fs';
import crypto from 'node:crypto';
import dotenv from 'dotenv';

import {
  openDatabase,
  reconcileInterrupted,
  listDocuments,
  listDocumentRows,
  getDocument,
  findByContentHash,
  setDocumentChunks,
  getDeleteRow,
  getDiagnosticCounts,
  runIntegrityCheck,
  getSchemaVersion
} from './server/db';
import {
  ensureStoreDirs,
  originalExists,
  originalAbsolutePath,
  bytesUsed,
  mimeForType
} from './server/fileStore';
import { chunkText } from './server/chunker';
import { getTesseractWorker, ocrErrorMessage, ocrStatus, warmPdfParser } from './server/extract';
import { askQuestion } from './server/ask';
import { ollamaStatus, ollamaGenerate, synthesisEnabled, OLLAMA_MODEL } from './server/ollama';
import { JobQueue, JobQueueBusyError } from './server/jobs';
import {
  clearStaleTempFiles,
  fileTypeFromName,
  maxUploadBytes,
  receiveUpload,
  removeTempFile,
  UploadTooLargeError
} from './server/upload';
import { ingestFailure, ingestUpload, reprocessStored } from './server/ingest';
import {
  apiNotFound,
  asyncHandler,
  errorHandler,
  hostGuard,
  inlineContentDisposition,
  isLoopbackBindHost,
  originGuard,
  requireOctetStream,
  securityHeaders
} from './server/http-security';
import {
  deleteAllDocumentsWithArtifacts,
  deleteDocumentWithArtifacts,
  reconcileMissingOriginals,
  reconcileOrphanedArtifacts,
  reconcileTrash
} from './server/maintenance';

dotenv.config();

const app = express();
const PORT = Number(process.env.PORT) || 3000;
// Loopback only (TRD §9): a bad HOST is refused, never used to expose documents.
const requestedHost = process.env.HOST?.trim();
const HOST =
  requestedHost && isLoopbackBindHost(requestedHost)
    ? requestedHost === '[::1]'
      ? '::1'
      : requestedHost
    : '127.0.0.1';
if (requestedHost && HOST !== requestedHost) {
  console.warn(`[startup] refusing non-loopback HOST="${requestedHost}"; binding 127.0.0.1`);
}

app.disable('x-powered-by');
app.use(securityHeaders);
// Host runs before every route and before Vite/static: rebinding never reaches them.
app.use(hostGuard);
app.use(originGuard);
// JSON is only used by ask-query and the legacy base64 route now; uploads are raw.
app.use(express.json({ limit: '50mb' }));

/* ------------------------------------------------------------------ */
/* Managed store + SQLite database (Backend Schema §03/§04)             */
/* ------------------------------------------------------------------ */

const DATA_ROOT = path.resolve(process.env.SAFEDOC_DATA_DIR || path.join(process.cwd(), 'data'));
const STORE_DIRS = ensureStoreDirs(DATA_ROOT);
const TMP_DIR = STORE_DIRS.tmpDir;
const database = openDatabase(path.join(DATA_ROOT, 'safedoc.sqlite'));

// A crash mid-upload must never leave .part files behind.
const staleTemps = clearStaleTempFiles(TMP_DIR);
if (staleTemps > 0) {
  console.warn(`[startup] removed ${staleTemps} stale upload temp file(s)`);
}

// One ingestion at a time by default: an 8 GB laptop must stay responsive.
const jobs = new JobQueue({ concurrency: Number(process.env.INGEST_CONCURRENCY) || 1 });

// §08 status contract: rows stuck in `processing` after a crash are marked failed.
const reconciled = reconcileInterrupted(database);
if (reconciled > 0) {
  console.warn(`[startup-reconcile] marked ${reconciled} interrupted 'processing' document(s) as failed`);
}

const trashRecovery = reconcileTrash(database, DATA_ROOT);
if (trashRecovery.restored || trashRecovery.purged || trashRecovery.partials || trashRecovery.kept) {
  console.warn(
    `[startup-reconcile] trash: restored ${trashRecovery.restored}, purged ${trashRecovery.purged}, ` +
      `discarded ${trashRecovery.partials} abandoned .part, kept ${trashRecovery.kept}`
  );
}

const missingOriginals = reconcileMissingOriginals(database, DATA_ROOT);
if (missingOriginals.marked > 0) {
  console.warn(
    `[startup-reconcile] marked ${missingOriginals.marked} document(s) failed: original file missing`
  );
}

const orphanArtifacts = reconcileOrphanedArtifacts(database, DATA_ROOT);
if (orphanArtifacts.removed > 0) {
  console.warn(`[startup-reconcile] removed ${orphanArtifacts.removed} orphan understood artifact(s)`);
}

// Pre-warm the Tesseract worker in the background (tolerates offline failure)
getTesseractWorker()
  .then(() => console.log(`  ocr     : ready (${ocrStatus()})`))
  .catch(e => console.warn('Tesseract worker pre-warm warning:', e.message));

/* ------------------------------------------------------------------ */
/* Health                                                               */
/* ------------------------------------------------------------------ */

app.get(
  '/api/health',
  asyncHandler(async (req: Request, res: Response) => {
    res.json({
      status: 'ok',
      ollama_ready: await ollamaStatus(),
      ollama_model: OLLAMA_MODEL,
      ocr_engine: ocrStatus(),
      ocr_error: ocrErrorMessage(),
      db_schema_version: getSchemaVersion(database),
      ingest_jobs_active: jobs.activeCount(),
      timestamp: new Date().toISOString()
    });
  })
);

/* ------------------------------------------------------------------ */
/* Upload + queue (Backend Schema §08 status contract)                  */
/* ------------------------------------------------------------------ */

function duplicateMessage(existing: { file_name: string; upload_timestamp: string }): string {
  return `Exact duplicate detected: This file matches "${existing.file_name}" already indexed on ${new Date(existing.upload_timestamp).toLocaleDateString()}.`;
}

function unsupportedFormat(fileName: string): string {
  const extension = fileName.split('.').pop()?.toLowerCase() || '';
  return `Unsupported format: .${extension}. SafeDocAI accepts PDF, JPG, JPEG, and PNG.`;
}

/**
 * Raw-bytes upload: the body is streamed to data/tmp while SHA-256 is computed,
 * then the job is queued and the request answers 202 immediately — the UI learns
 * about OCR through /api/jobs/:id instead of a request that never returns.
 */
app.post(
  '/api/uploads',
  requireOctetStream,
  asyncHandler(async (req: Request, res: Response) => {
  const fileName = typeof req.query.fileName === 'string' ? req.query.fileName.trim() : '';
  if (!fileName) {
    res.status(400).json({ status: 'failed', error: 'fileName query parameter is required' });
    return;
  }

  const fileType = fileTypeFromName(fileName);
  if (fileType === 'other') {
    res.status(422).json({ status: 'failed', error: unsupportedFormat(fileName) });
    return;
  }

  let received;
  try {
    received = await receiveUpload(req as unknown as NodeJS.ReadableStream, TMP_DIR, maxUploadBytes());
  } catch (error: any) {
    if (error instanceof UploadTooLargeError) {
      // Close the connection instead of reusing a socket the client is still writing to.
      res.setHeader('Connection', 'close');
      res.status(413).json({ status: 'failed', error: error.message });
      req.resume();
      return;
    }
    // Client aborted (cancelled XHR / closed tab): receiveUpload already cleaned up.
    if (!res.headersSent && !req.destroyed) {
      res.status(400).json({ status: 'failed', error: 'Upload was interrupted.' });
    }
    return;
  }

  if (received.size === 0) {
    removeTempFile(received.tmp_path);
    res.status(400).json({ status: 'failed', error: 'File content is empty.' });
    return;
  }

  // Duplicate check happens before queueing: no row, no OCR, no job.
  const existing = findByContentHash(database, received.sha256);
  if (existing) {
    removeTempFile(received.tmp_path);
    res.status(200).json({
      status: 'duplicate',
      document: existing,
      error: duplicateMessage(existing)
    });
    return;
  }

  let job_id: string;
  try {
    ({ job_id } = jobs.enqueue({ file_name: fileName, file_size: received.size }, ctx =>
      ingestUpload({
        db: database,
        dataRoot: DATA_ROOT,
        ctx,
        fileName,
        fileType,
        sha256: received.sha256,
        size: received.size,
        tmpPath: received.tmp_path
      })
    ));
  } catch (error) {
    removeTempFile(received.tmp_path);
    if (error instanceof JobQueueBusyError) {
      res.status(503).json({ status: 'failed', error: error.message });
      return;
    }
    throw error;
  }

  res.status(202).json({ status: 'queued', job_id });
  })
);

/** Legacy JSON/base64 route — kept, but queued so it shares the single worker. */
app.post(
  '/api/documents',
  asyncHandler(async (req: Request, res: Response) => {
  try {
    const { fileName, base64Data } = req.body || {};

    if (!fileName || typeof fileName !== 'string') {
      res.status(400).json({ status: 'failed', error: 'File name is required' });
      return;
    }

    const fileType = fileTypeFromName(fileName);
    if (fileType === 'other') {
      res.status(422).json({ status: 'failed', error: unsupportedFormat(fileName) });
      return;
    }

    if (!base64Data || typeof base64Data !== 'string') {
      res.status(400).json({ status: 'failed', error: 'File content (base64Data) is required' });
      return;
    }

    const buffer = Buffer.from(base64Data, 'base64');
    if (buffer.length === 0) {
      res.status(400).json({ status: 'failed', error: 'File content is empty or not valid base64' });
      return;
    }
    const limit = maxUploadBytes();
    if (buffer.length > limit) {
      res.status(413).json({
        status: 'failed',
        error: `File exceeds the ${Math.round(limit / (1024 * 1024))} MB limit (received ${(buffer.length / (1024 * 1024)).toFixed(1)} MB).`
      });
      return;
    }

    // Content-hash dedupe (FR-04) — server-authoritative
    const hash = crypto.createHash('sha256').update(buffer).digest('hex');
    const existing = findByContentHash(database, hash);
    if (existing) {
      res.status(409).json({ status: 'duplicate', document: existing, error: duplicateMessage(existing) });
      return;
    }

    const job = jobs.enqueue({ file_name: fileName, file_size: buffer.length }, ctx =>
      ingestUpload({
        db: database,
        dataRoot: DATA_ROOT,
        ctx,
        fileName,
        fileType,
        sha256: hash,
        size: buffer.length,
        buffer
      })
    );

    const result = await job.done;
    if (result.status === 'duplicate') {
      res.status(409).json({ status: 'duplicate', document: result.document, error: duplicateMessage(result.document!) });
      return;
    }
    res.json({ status: 'success', job_id: job.job_id, document: result.document });
  } catch (error: any) {
    if (error instanceof JobQueueBusyError) {
      res.status(503).json({ status: 'failed', error: error.message });
      return;
    }
    const failure = ingestFailure(error, 'Document ingestion failed unexpectedly.');
    if (failure.status === 500) console.error('Error processing document:', error);
    res.status(failure.status).json(failure.body);
  }
  })
);

app.get('/api/jobs', (req: Request, res: Response) => {
  res.json(jobs.list());
});

app.get('/api/jobs/:id', (req: Request, res: Response) => {
  const job = jobs.get(req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Job not found' });
    return;
  }
  res.json(job);
});

app.post('/api/jobs/:id/cancel', (req: Request, res: Response) => {
  res.json({ result: jobs.cancel(req.params.id) });
});

app.get('/api/documents', (req: Request, res: Response) => {
  const includeSuperseded = req.query.include_superseded === '1';
  res.json(listDocuments(database, includeSuperseded));
});

app.get('/api/documents/:id', (req: Request, res: Response) => {
  const doc = getDocument(database, Number(req.params.id));
  if (!doc) {
    res.status(404).json({ error: 'Document not found' });
    return;
  }
  res.json(doc);
});

/** Original bytes straight from the managed store — previews survive reloads. */
app.get('/api/documents/:id/file', (req: Request, res: Response) => {
  const doc = getDocument(database, Number(req.params.id));
  if (!doc) {
    res.status(404).json({ error: 'Document not found' });
    return;
  }
  if (!originalExists(DATA_ROOT, doc.file_path)) {
    res.status(404).json({ error: 'Original file is not present in the managed store' });
    return;
  }
  res.setHeader('Content-Type', mimeForType(doc.file_type));
  res.setHeader('Cache-Control', 'private, max-age=3600');
  res.setHeader('Content-Disposition', inlineContentDisposition(doc.file_name));
  const stream = fs.createReadStream(originalAbsolutePath(DATA_ROOT, doc.file_path));
  stream.on('error', error => {
    console.warn('[file] stream failed:', (error as Error).message);
    if (!res.headersSent) {
      res.status(404).json({ error: 'Original file is not present in the managed store' });
    } else {
      res.destroy();
    }
  });
  res.on('close', () => stream.destroy());
  stream.pipe(res);
});

/** Re-run OCR + field extraction from the STORED original (no client bytes needed). */
app.post(
  '/api/documents/:id/reprocess',
  asyncHandler(async (req: Request, res: Response) => {
  const id = Number(req.params.id);
  const doc = getDocument(database, id);
  if (!doc) {
    res.status(404).json({ error: 'Document not found' });
    return;
  }
  if (!originalExists(DATA_ROOT, doc.file_path)) {
    res.status(409).json({
      error: 'Original bytes are missing from the managed store. Please re-upload the file.'
    });
    return;
  }

  try {
    const job = jobs.enqueue(
      { file_name: doc.file_name, file_size: doc.file_size_bytes, documentId: id },
      ctx =>
      reprocessStored({ db: database, dataRoot: DATA_ROOT, document: doc, ctx })
    );
    const result = await job.done;
    res.json({ status: 'success', job_id: job.job_id, document: result.document });
  } catch (error: any) {
    if (error instanceof JobQueueBusyError) {
      res.status(503).json({ status: 'failed', error: error.message });
      return;
    }
    const failure = ingestFailure(error, 'Reprocess failed');
    if (failure.status === 500) console.error('Reprocess error:', error);
    res.status(failure.status).json(failure.body);
  }
  })
);

app.delete('/api/documents/:id', (req: Request, res: Response) => {
  const id = Number(req.params.id);
  const row = getDeleteRow(database, id);
  if (!row) {
    res.status(404).json({ success: false, error: 'Document not found' });
    return;
  }
  // Refuse only while THIS document is being ingested/reprocessed.
  if (jobs.activeForDocument(id) || jobs.activeForFileName(row.file_name)) {
    res.status(409).json({
      success: false,
      error: 'This document is being processed. Cancel the job or wait for it to finish.'
    });
    return;
  }
  // Blocks new jobs between this check and the synchronous unlink/delete.
  if (!jobs.beginMaintenance()) {
    res.status(409).json({ success: false, error: 'The local index is being updated. Retry in a moment.' });
    return;
  }
  try {
    const outcome = deleteDocumentWithArtifacts(database, DATA_ROOT, id);
    if (!outcome.ok) {
      if (outcome.error === 'not_found') {
        res.status(404).json({ success: false, error: 'Document not found' });
        return;
      }
      if (outcome.error === 'row') {
        res.status(500).json({
          success: false,
          error: 'Deletion could not be completed; the document was kept so no row is left half-deleted.'
        });
        return;
      }
      if (outcome.error === 'restore') {
        res.status(500).json({
          success: false,
          error:
            'Deletion could not be completed. The original is preserved in quarantine and will be restored on the next restart.'
        });
        return;
      }
      res.status(500).json({
        success: false,
        error: 'Could not remove the managed files; the document was kept so nothing is half-deleted.'
      });
      return;
    }
    res.json({ success: true, removedId: id });
  } finally {
    jobs.endMaintenance();
  }
});

app.delete('/api/documents', (req: Request, res: Response) => {
  // Clearing everything must not race any running ingest.
  if (jobs.activeCount() > 0) {
    res.status(409).json({
      success: false,
      error: 'Wait for running jobs to finish or cancel them before clearing the library.'
    });
    return;
  }
  if (!jobs.beginMaintenance()) {
    res.status(409).json({ success: false, error: 'The local index is being updated. Retry in a moment.' });
    return;
  }
  try {
    const result = deleteAllDocumentsWithArtifacts(database, DATA_ROOT);
    if (result.failed > 0) {
      res.json({
        success: false,
        removed: result.removed,
        failed: result.failed,
        error: `${result.failed} document(s) could not be fully removed and were kept.`
      });
      return;
    }
    res.json({ success: true, removed: result.removed });
  } finally {
    jobs.endMaintenance();
  }
});

/** Settings → Rebuild search index: re-chunk every success document from raw_text. */
app.post('/api/index/rebuild', (req: Request, res: Response) => {
  const rows = listDocumentRows(database);
  let rebuilt = 0;
  for (const row of rows) {
    if (row.status !== 'success') continue;
    const chunks = chunkText(row.id, row.file_name, row.raw_text);
    setDocumentChunks(database, row.id, row.file_name, chunks);
    rebuilt++;
  }
  res.json({ success: true, rebuilt });
});

app.get(
  '/api/diagnostics',
  asyncHandler(async (req: Request, res: Response) => {
  const counts = getDiagnosticCounts(database);
  const integrity = runIntegrityCheck(database);
  const ollamaReady = await ollamaStatus();
  res.json({
    sqlite_status: integrity.ok ? 'healthy' : 'degraded',
    sqlite_records_count: counts.documents,
    sqlite_metadata_count: counts.fields,
    schema_version: getSchemaVersion(database),
    retrieval_engine: 'bm25_lexical',
    text_chunks_count: counts.chunks,
    local_llm_status: ollamaReady ? 'connected_ollama' : 'unavailable',
    ollama_synthesis_enabled: synthesisEnabled(),
    ocr_engine_status: ocrStatus(),
    ocr_error: ocrErrorMessage(),
    storage_bytes_used: bytesUsed(DATA_ROOT),
    ingest_jobs_active: jobs.activeCount()
  });
  })
);

/* ------------------------------------------------------------------ */
/* Grounded Q&A: engines → retrieval → local Ollama (verified) → honest */
/* ------------------------------------------------------------------ */

app.post(
  '/api/ask-query',
  asyncHandler(async (req: Request, res: Response) => {
  // The client sends only the question (+ optional open-document id). Documents
  // are read here from SQLite: no library upload per question, and the server
  // is the single source of truth for what is searchable.
  const query = typeof req.body?.query === 'string' ? req.body.query.trim() : '';
  if (!query) {
    res.status(400).json({ error: 'Query is required' });
    return;
  }
  const scopeId = typeof req.body?.activeDocFilter === 'number' ? req.body.activeDocFilter : undefined;

  // Stop button / closed tab => cancel generation so the CPU is freed at once.
  const abort = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) abort.abort();
  });

  try {
    const documents = listDocuments(database).filter(d => d.status === 'success');
    const result = await askQuestion(
      query,
      documents,
      scopeId,
      {
        synthesis: synthesisEnabled(),
        ollamaReady: ollamaStatus,
        generate: (prompt, opts) => ollamaGenerate(prompt, { signal: opts.signal, numPredict: opts.numPredict }),
        log: m => console.warn(m)
      },
      abort.signal
    );
    if (!res.writableEnded && !abort.signal.aborted) res.json(result);
  } catch (error: any) {
    console.error('Error answering query:', error);
    if (!res.writableEnded && !abort.signal.aborted) {
      res.status(500).json({ error: 'Could not answer this question. Please try again.' });
    }
  }
  })
);

// Unknown API paths are JSON 404s, never the SPA shell.
app.use('/api', apiNotFound);

/* ------------------------------------------------------------------ */
/* Vite dev middleware / static prod build                              */
/* ------------------------------------------------------------------ */

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa'
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  // Must be last: catches JSON parser, Vite/static and async route failures.
  app.use(errorHandler);

  const warmStart = Date.now();
  await warmPdfParser();

  const ollamaReady = await ollamaStatus();
  app.listen(PORT, HOST, () => {
    console.log(`SafeDocAI server running on http://${HOST}:${PORT}`);
    console.log(`  storage : ${DATA_ROOT}`);
    console.log(`  pdf     : ready (${Date.now() - warmStart} ms warm-up)`);
    console.log(`  queue   : ${jobs.activeCount()} active, concurrency ${process.env.INGEST_CONCURRENCY || 1}`);
    console.log(`  llm     : ${ollamaReady ? `ollama (${OLLAMA_MODEL})` : 'none detected'}`);
    console.log('  ocr     : warming up in background...');
  });
}

startServer();
