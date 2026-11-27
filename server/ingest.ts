/**
 * Ingestion pipeline (queued)
 * ---------------------------
 * Stage order: saving -> extracting -> ocr -> understanding -> indexing.
 * Cancellation is cooperative and safe at every point:
 *  - before finalize: the row is deleted and every managed artifact removed;
 *  - during reprocess: no write happens until the new result is complete, so
 *    the previous good data survives a cancel or a failure.
 * The last cancel check sits immediately before applyDocumentResult(), so a
 * cancelled upload can never leave a half-indexed document.
 */
import fs from 'node:fs';
import path from 'node:path';
import type { DatabaseSync } from 'node:sqlite';

import { chunkText } from './chunker';
import {
  applyDocumentResult,
  createProcessingDocument,
  deleteDocument,
  documentExists,
  finalizeDocument,
  findByContentHash,
  getDocument,
  listFailedByHash,
  purgeFailedByHash,
  supersedeOlderVersions
} from './db';
import {
  deleteManagedArtifacts,
  readOriginal,
  saveOriginal,
  storeOriginalFromFile,
  writeUnderstoodArtifact
} from './fileStore';
import {
  OcrOfflineError,
  extractImagesFromPdfBuffer,
  extractRealEntities,
  extractTextFromPdfBuffer,
  joinOcrPageTexts,
  normalizeOcrText,
  recognizeImage,
  selectOcrImages
} from './extract';
import { JobCancelledError, type JobContext } from './jobs';
import { removeTempFile } from './upload';
import type { ExtractedField, StoredDocument } from '../src/types/index';

/**
 * A cancelled ingestion is not a server fault (409, same as the legacy upload
 * route) and must not look like one: the document was left untouched.
 */
export function ingestFailure(
  error: any,
  fallback: string
): { status: 409 | 500; body: { status: string; error: string } } {
  const message = error?.message || fallback;
  return error?.name === 'JobCancelledError'
    ? { status: 409, body: { status: 'cancelled', error: message } }
    : { status: 500, body: { status: 'failed', error: message } };
}

type StageContext = Pick<JobContext, 'stage' | 'progress' | 'throwIfCancelled' | 'yieldToLoop'>;

export interface ExtractedDocument {
  raw_text: string;
  category: string;
  page_count: number;
  fields: Array<{
    field_name: string;
    display_label: string;
    field_value: string;
    evidence_text: string;
    page_number: number;
    confidence: number;
    value_type: string;
  }>;
}

export type ExtractFn = (buffer: Buffer, fileName: string, fileType: string, ctx: StageContext) => Promise<ExtractedDocument>;

const tick = () => new Promise<void>(resolve => setImmediate(resolve));

export function artifactStemFor(fileName: string, hash: string): string {
  // Stems must stay stable end-to-end: documents on disk are keyed by them.
  const cleanName = fileName.replace(/[^a-zA-Z0-9_-]/g, '_').toLowerCase();
  return `${cleanName}_${hash.substring(0, 10)}`;
}

function honestNoTextNote(fileName: string, fileType: string): string {
  return `DOCUMENT: ${fileName}\nType: ${fileType.toUpperCase()}\nUploaded: ${new Date().toLocaleDateString()}\n\nNote: OCR scanned this file but could not identify clear text characters. Please verify document clarity and resolution.`;
}

function toExtractedFields(docId: number, rawFields: ExtractedDocument['fields']): ExtractedField[] {
  return (rawFields || [])
    .filter(f => f && f.field_name && f.field_value)
    .map((f, idx) => ({
      id: `f_${docId}_${idx + 1}`,
      document_id: docId,
      field_name: String(f.field_name),
      display_label: f.display_label || String(f.field_name).replace(/_/g, ' '),
      field_value: String(f.field_value),
      evidence_text: f.evidence_text || String(f.field_value),
      page_number: f.page_number || 1,
      confidence: typeof f.confidence === 'number' ? f.confidence : 0.95,
      value_type: (f.value_type || 'text') as ExtractedField['value_type'],
      created_at: new Date().toISOString()
    }));
}

/**
 * pdf-parse emits "-- 1 of 3 --" page markers even for pages with no text. They
 * must not count as a text layer, or a scanned PDF never reaches OCR (three
 * markers are 40 chars and silently passed the old `length < 30` check).
 */
export function hasTextLayer(text: string): boolean {
  return text.replace(/--\s*\d+\s+of\s+\d+\s*--/g, '').trim().length >= 30;
}

/** Text extraction + understanding for one file buffer (OCR included when needed). */
export const extractDocument: ExtractFn = async (buffer, fileName, fileType, ctx) => {
  let extractedText = '';
  let pageCount = 1;

  const isPdf = fileType === 'pdf';
  const isImage = fileType === 'png' || fileType === 'jpg' || fileType === 'jpeg';

  if (isPdf) {
    ctx.stage('extracting', 'Reading the PDF text layer');
    await tick();
    try {
      const pdfExtract = await extractTextFromPdfBuffer(buffer);
      extractedText = pdfExtract.text;
      pageCount = pdfExtract.pages;

      // No real text layer (page markers only): OCR every embedded page image,
      // in stream order, capped by MAX_OCR_PAGES.
      if (!hasTextLayer(extractedText)) {
        const images = selectOcrImages(extractImagesFromPdfBuffer(buffer));
        if (images.length > 0) {
          const pageTexts: string[] = [];
          for (let i = 0; i < images.length; i++) {
            ctx.throwIfCancelled();
            ctx.stage('ocr', `Reading page ${i + 1} of ${images.length}`);
            ctx.progress(30 + Math.round((i / images.length) * 40));
            await tick();
            try {
              pageTexts.push(await recognizeImage(images[i]));
            } catch (tessErr) {
              // Missing/broken offline model must fail the upload, not index an empty note.
              if (tessErr instanceof OcrOfflineError || tessErr instanceof JobCancelledError) throw tessErr;
              console.warn('Tesseract OCR on scanned PDF page failed:', (tessErr as Error).message);
            }
          }
          const ocrText = joinOcrPageTexts(pageTexts);
          if (ocrText.length > extractedText.length) {
            extractedText = ocrText;
            pageCount = Math.max(pageCount, images.length);
          }
        }
      }
    } catch (error) {
      // Cancellation and offline-OCR failures must never be swallowed by the fallback path.
      if (error instanceof JobCancelledError || error instanceof OcrOfflineError) throw error;
      console.warn('PDF processing error:', (error as Error).message);
    }
  } else if (isImage) {
    ctx.stage('ocr', 'Reading the image with local OCR');
    await tick();
    try {
      const ocrText = await recognizeImage(buffer);
      if (ocrText.length > 0) extractedText = ocrText;
    } catch (error) {
      if (error instanceof JobCancelledError || error instanceof OcrOfflineError) throw error;
      console.warn('Tesseract OCR on image failed:', (error as Error).message);
    }
  }

  ctx.throwIfCancelled();
  ctx.stage('understanding', 'Extracting fields from the recognised text');
  await tick();

  const cleanText = normalizeOcrText(extractedText);
  const analysis = extractRealEntities(cleanText, fileName, fileType);
  const rawText = cleanText.trim().length > 0 ? cleanText : honestNoTextNote(fileName, fileType);

  return {
    raw_text: rawText,
    category: analysis.category,
    page_count: Math.max(pageCount, analysis.page_count),
    fields: analysis.fields
  };
};

export interface IngestUploadInput {
  db: DatabaseSync;
  dataRoot: string;
  ctx: JobContext;
  fileName: string;
  fileType: string;
  sha256: string;
  size: number;
  /** Temp file produced by receiveUpload (moved into the managed store). */
  tmpPath?: string;
  /** Legacy JSON base64 path: bytes already in memory. */
  buffer?: Buffer;
  /** Test seam: replace the real OCR/extraction step. */
  extract?: ExtractFn;
}

export interface IngestOutcome {
  status: 'success' | 'duplicate';
  document?: StoredDocument;
}

export async function ingestUpload(input: IngestUploadInput): Promise<IngestOutcome> {
  const { db, dataRoot, ctx, fileName, fileType, sha256, size } = input;
  const extract = input.extract ?? extractDocument;

  try {
    const raced = findByContentHash(db, sha256);
    if (raced) return { status: 'duplicate', document: raced };

    // A retry of previously failed bytes starts clean, files included.
    for (const row of listFailedByHash(db, sha256)) {
      deleteManagedArtifacts(dataRoot, row.file_path, row.artifact_stem);
    }
    purgeFailedByHash(db, sha256);

    ctx.throwIfCancelled();
    ctx.stage('saving', 'Saving the original to the managed store');

    const buffer = input.buffer ?? (input.tmpPath ? fs.readFileSync(input.tmpPath) : Buffer.alloc(0));
    const stem = artifactStemFor(fileName, sha256);
    const relativePath = path.posix.join('documents', `${stem}.${fileType}`);

    let docId: number;
    try {
      docId = createProcessingDocument(db, {
        file_name: fileName,
        file_type: fileType,
        file_path: relativePath,
        content_hash: sha256,
        artifact_stem: stem,
        file_size_bytes: size
      });
    } catch (error) {
      // Two identical uploads can pass the duplicate check together; the unique
      // index decides, and the loser is honestly reported as a duplicate.
      const duplicate = findByContentHash(db, sha256);
      if (duplicate) return { status: 'duplicate', document: duplicate };
      throw error;
    }

    ctx.setDocumentId?.(docId);

    try {
      if (input.tmpPath) storeOriginalFromFile(dataRoot, input.tmpPath, stem, fileType);
      else saveOriginal(dataRoot, buffer, stem, fileType);
    } catch (storeErr: any) {
      finalizeDocument(db, docId, {
        raw_text: '',
        category: 'General Document',
        page_count: 1,
        status: 'failed',
        error_message: `Could not persist original to managed store: ${storeErr.message}`
      });
      throw storeErr;
    }

    try {
      const extracted = await extract(buffer, fileName, fileType, ctx);
      ctx.throwIfCancelled();

      ctx.stage('indexing', 'Building retrieval chunks');
      await ctx.yieldToLoop();
      const chunks = chunkText(docId, fileName, extracted.raw_text);

      // Last safe point: nothing has been written to the document yet.
      ctx.throwIfCancelled();

      applyDocumentResult(db, docId, {
        raw_text: extracted.raw_text,
        category: extracted.category,
        page_count: extracted.page_count,
        fields: toExtractedFields(docId, extracted.fields),
        chunks,
        fileName
      });
      supersedeOlderVersions(db, fileName, docId);

      // Defense in depth: a row deleted mid-flight must not leave an orphan JSON.
      if (documentExists(db, docId)) {
        writeUnderstoodArtifact(dataRoot, stem, {
          document_id: docId,
          file_name: fileName,
          file_type: fileType,
          content_hash: sha256,
          artifact_stem: stem,
          category: extracted.category,
          file_path: relativePath,
          created_at: new Date().toISOString(),
          extracted_metadata: extracted.fields,
          chunks_count: chunks.length
        });
      }

      return { status: 'success', document: getDocument(db, docId)! };
    } catch (error) {
      if (error instanceof JobCancelledError) {
        deleteDocument(db, docId);
        deleteManagedArtifacts(dataRoot, relativePath, stem);
        throw error;
      }
      const message = (error as Error)?.message || 'Ingestion failed';
      finalizeDocument(db, docId, {
        raw_text: '',
        category: 'General Document',
        page_count: 1,
        status: 'failed',
        error_message: message
      });
      throw error;
    }
  } finally {
    if (input.tmpPath) removeTempFile(input.tmpPath);
  }
}

export interface ReprocessInput {
  db: DatabaseSync;
  dataRoot: string;
  document: StoredDocument;
  ctx: JobContext;
  extract?: ExtractFn;
}

/** Re-run OCR + extraction from the stored original; never touches the old result until the end. */
export async function reprocessStored(input: ReprocessInput): Promise<IngestOutcome> {
  const { db, dataRoot, ctx, document: doc } = input;
  const extract = input.extract ?? extractDocument;

  const buffer = readOriginal(dataRoot, doc.file_path);
  const extracted = await extract(buffer, doc.file_name, doc.file_type, ctx);
  ctx.throwIfCancelled();

  ctx.stage('indexing', 'Rebuilding retrieval chunks');
  await ctx.yieldToLoop();
  const chunks = chunkText(doc.id, doc.file_name, extracted.raw_text);
  ctx.throwIfCancelled();

  applyDocumentResult(db, doc.id, {
    raw_text: extracted.raw_text,
    category: extracted.category,
    page_count: extracted.page_count,
    fields: toExtractedFields(doc.id, extracted.fields),
    chunks,
    fileName: doc.file_name
  });

  if (documentExists(db, doc.id)) {
    writeUnderstoodArtifact(dataRoot, doc.artifact_stem, {
      document_id: doc.id,
      file_name: doc.file_name,
      file_type: doc.file_type,
      content_hash: doc.content_hash,
      artifact_stem: doc.artifact_stem,
      category: extracted.category,
      file_path: doc.file_path,
      created_at: new Date().toISOString(),
      extracted_metadata: extracted.fields,
      chunks_count: chunks.length
    });
  }

  return { status: 'success', document: getDocument(db, doc.id)! };
}
