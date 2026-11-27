import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';

import { getDocument, listDocuments, openDatabase } from '../server/db';
import { ensureStoreDirs } from '../server/fileStore';
import {
  artifactStemFor,
  hasTextLayer,
  ingestFailure,
  ingestUpload,
  reprocessStored,
  type ExtractedDocument,
  type ExtractFn
} from '../server/ingest';
import { JobCancelledError, type JobContext } from '../server/jobs';

/* ------------------------------------------------------------------ */
/* Sandbox: the managed store resolves paths against process.cwd()     */
/* ------------------------------------------------------------------ */

interface Sandbox {
  dataRoot: string;
  db: DatabaseSync;
  cleanup: () => void;
}

function sandbox(): Sandbox {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-ingest-'));
  const previousCwd = process.cwd();
  process.chdir(root);
  const dataRoot = path.join(root, 'data');
  ensureStoreDirs(dataRoot);
  const db = openDatabase(path.join(dataRoot, 'safedoc.sqlite'));
  return {
    dataRoot,
    db,
    cleanup: () => {
      try {
        db.close();
      } catch {
        // already closed
      }
      process.chdir(previousCwd);
      fs.rmSync(root, { recursive: true, force: true });
    }
  };
}

const sha256 = (bytes: Buffer) => crypto.createHash('sha256').update(bytes).digest('hex');

interface CtxOptions {
  /** throw JobCancelledError on the Nth throwIfCancelled() call */
  cancelAtCall?: number;
}

function makeCtx(options: CtxOptions = {}): { ctx: JobContext; stages: string[] } {
  const stages: string[] = [];
  const controller = new AbortController();
  let calls = 0;
  const ctx: JobContext = {
    jobId: 'test-job',
    signal: controller.signal,
    get isCancelled() {
      return controller.signal.aborted;
    },
    stage: stage => {
      if (!stages.includes(stage) || stages[stages.length - 1] !== stage) stages.push(stage);
    },
    progress: () => {},
    throwIfCancelled: () => {
      calls += 1;
      if (options.cancelAtCall !== undefined && calls >= options.cancelAtCall) {
        throw new JobCancelledError();
      }
    },
    yieldToLoop: async () => {}
  };
  return { ctx, stages };
}

const FIELDS: ExtractedDocument['fields'] = [
  {
    field_name: 'candidate_name',
    display_label: 'Candidate Name',
    field_value: 'Ravi Kumar',
    evidence_text: 'Name : Ravi Kumar',
    page_number: 1,
    confidence: 0.99,
    value_type: 'name'
  }
];

function fakeExtract(text = 'Name : Ravi Kumar\nRoll No. : 2211001234567', fields = FIELDS): ExtractFn {
  return async (_buffer, _fileName, _fileType, ctx) => {
    ctx.stage('extracting');
    ctx.stage('ocr');
    ctx.stage('understanding');
    return { raw_text: text, category: 'Identity Document', page_count: 1, fields };
  };
}

/** Cancels at the first safe point inside extraction (row + file already exist). */
function cancellingExtract(): ExtractFn {
  return async (_buffer, _fileName, _fileType, ctx) => {
    ctx.stage('extracting');
    ctx.throwIfCancelled();
    return { raw_text: 'never', category: 'General Document', page_count: 1, fields: [] };
  };
}

function minimalPdf(text: string): Buffer {
  const content = `BT /F1 12 Tf 20 150 Td (${text}) Tj ET`;
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
    `<< /Length ${Buffer.byteLength(content)} >>\nstream\n${content}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'
  ];

  let pdf = '%PDF-1.4\n';
  const offsets: number[] = [];
  objects.forEach((body, index) => {
    offsets.push(Buffer.byteLength(pdf));
    pdf += `${index + 1} 0 obj\n${body}\nendobj\n`;
  });
  const xrefStart = Buffer.byteLength(pdf);
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const offset of offsets) pdf += `${String(offset).padStart(10, '0')} 00000 n \n`;
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`;
  return Buffer.from(pdf, 'latin1');
}

/* ------------------------------------------------------------------ */
/* Tests                                                               */
/* ------------------------------------------------------------------ */

test('success stores the row, the original, fields and chunks in stage order', async () => {
  const box = sandbox();
  try {
    const bytes = Buffer.from('synthetic identity document bytes');
    const hash = sha256(bytes);
    const { ctx, stages } = makeCtx();

    const outcome = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx,
      fileName: 'id.pdf',
      fileType: 'pdf',
      sha256: hash,
      size: bytes.length,
      buffer: bytes,
      extract: fakeExtract()
    });

    assert.equal(outcome.status, 'success');
    assert.deepEqual(stages, ['saving', 'extracting', 'ocr', 'understanding', 'indexing']);

    const doc = getDocument(box.db, outcome.document!.id)!;
    assert.equal(doc.status, 'success');
    assert.equal(doc.fields.length, 1);
    assert.ok(doc.chunks.length > 0);
    assert.ok(doc.raw_text.includes('Ravi Kumar'));

    const stem = artifactStemFor('id.pdf', hash);
    assert.ok(fs.existsSync(path.join(box.dataRoot, 'documents', `${stem}.pdf`)));
    assert.ok(fs.existsSync(path.join(box.dataRoot, 'understood', `${stem}.json`)));
  } finally {
    box.cleanup();
  }
});

test('a received temp file is moved into the managed store', async () => {
  const box = sandbox();
  try {
    const bytes = Buffer.from('temp-file bytes');
    const hash = sha256(bytes);
    const tmpDir = path.join(box.dataRoot, 'tmp');
    fs.mkdirSync(tmpDir, { recursive: true });
    const tmpPath = path.join(tmpDir, 'upload.part');
    fs.writeFileSync(tmpPath, bytes);

    const { ctx } = makeCtx();
    const outcome = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx,
      fileName: 'scan.pdf',
      fileType: 'pdf',
      sha256: hash,
      size: bytes.length,
      tmpPath,
      extract: fakeExtract()
    });

    assert.equal(outcome.status, 'success');
    assert.equal(fs.existsSync(tmpPath), false);
    const stem = artifactStemFor('scan.pdf', hash);
    assert.deepEqual(
      fs.readFileSync(path.join(box.dataRoot, 'documents', `${stem}.pdf`)),
      bytes
    );
  } finally {
    box.cleanup();
  }
});

test('cancel during extraction leaves no row and no files', async () => {
  const box = sandbox();
  try {
    const bytes = Buffer.from('cancelled bytes');
    const hash = sha256(bytes);
    // Call 1 is the pre-save check; call 2 happens inside extraction, after the row and file exist.
    const { ctx } = makeCtx({ cancelAtCall: 2 });

    await assert.rejects(
      ingestUpload({
        db: box.db,
        dataRoot: box.dataRoot,
        ctx,
        fileName: 'cancel.pdf',
        fileType: 'pdf',
        sha256: hash,
        size: bytes.length,
        buffer: bytes,
        extract: cancellingExtract()
      }),
      JobCancelledError
    );

    assert.equal(listDocuments(box.db, true).length, 0);
    assert.deepEqual(fs.readdirSync(path.join(box.dataRoot, 'documents')), []);
    assert.deepEqual(fs.readdirSync(path.join(box.dataRoot, 'understood')), []);
  } finally {
    box.cleanup();
  }
});

test('a cancelled new version leaves the previous version untouched', async () => {
  const box = sandbox();
  try {
    const first = Buffer.from('version one');
    const { ctx } = makeCtx();
    const v1 = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx,
      fileName: 'statement.pdf',
      fileType: 'pdf',
      sha256: sha256(first),
      size: first.length,
      buffer: first,
      extract: fakeExtract('Version one text')
    });

    const before = getDocument(box.db, v1.document!.id)!;

    const second = Buffer.from('version two');
    const cancelled = makeCtx({ cancelAtCall: 2 }).ctx;
    await assert.rejects(
      ingestUpload({
        db: box.db,
        dataRoot: box.dataRoot,
        ctx: cancelled,
        fileName: 'statement.pdf',
        fileType: 'pdf',
        sha256: sha256(second),
        size: second.length,
        buffer: second,
        extract: cancellingExtract()
      }),
      JobCancelledError
    );

    const after = getDocument(box.db, before.id)!;
    assert.equal(after.status, 'success');
    assert.equal(after.raw_text, 'Version one text');
    assert.equal(listDocuments(box.db, true).length, 1);
  } finally {
    box.cleanup();
  }
});

test('a failure is stored as failed and the retry purges it', async () => {
  const box = sandbox();
  try {
    const bytes = Buffer.from('bytes that fail once');
    const hash = sha256(bytes);
    const { ctx } = makeCtx();

    await assert.rejects(
      ingestUpload({
        db: box.db,
        dataRoot: box.dataRoot,
        ctx,
        fileName: 'retry.pdf',
        fileType: 'pdf',
        sha256: hash,
        size: bytes.length,
        buffer: bytes,
        extract: async () => {
          throw new Error('ocr exploded');
        }
      }),
      /ocr exploded/
    );

    const failed = listDocuments(box.db, true);
    assert.equal(failed.length, 1);
    assert.equal(failed[0].status, 'failed');
    assert.equal(failed[0].error_message, 'ocr exploded');

    const retry = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx: makeCtx().ctx,
      fileName: 'retry.pdf',
      fileType: 'pdf',
      sha256: hash,
      size: bytes.length,
      buffer: bytes,
      extract: fakeExtract()
    });

    assert.equal(retry.status, 'success');
    const docs = listDocuments(box.db, true);
    assert.equal(docs.length, 1);
    assert.equal(docs[0].status, 'success');
  } finally {
    box.cleanup();
  }
});

test('an exact duplicate is reported without a second row', async () => {
  const box = sandbox();
  try {
    const bytes = Buffer.from('duplicate bytes');
    const hash = sha256(bytes);
    const base = {
      db: box.db,
      dataRoot: box.dataRoot,
      fileName: 'id.pdf',
      fileType: 'pdf',
      sha256: hash,
      size: bytes.length,
      buffer: bytes,
      extract: fakeExtract()
    } as const;

    const first = await ingestUpload({ ...base, ctx: makeCtx().ctx });
    const second = await ingestUpload({ ...base, ctx: makeCtx().ctx });

    assert.equal(first.status, 'success');
    assert.equal(second.status, 'duplicate');
    assert.equal(second.document!.id, first.document!.id);
    assert.equal(listDocuments(box.db, true).length, 1);
  } finally {
    box.cleanup();
  }
});

test('a new version of the same file name supersedes the old one only after success', async () => {
  const box = sandbox();
  try {
    const v1Bytes = Buffer.from('version one bytes');
    const v1 = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx: makeCtx().ctx,
      fileName: 'marksheet.pdf',
      fileType: 'pdf',
      sha256: sha256(v1Bytes),
      size: v1Bytes.length,
      buffer: v1Bytes,
      extract: fakeExtract('Version one')
    });

    const v2Bytes = Buffer.from('version two bytes');
    const v2 = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx: makeCtx().ctx,
      fileName: 'marksheet.pdf',
      fileType: 'pdf',
      sha256: sha256(v2Bytes),
      size: v2Bytes.length,
      buffer: v2Bytes,
      extract: fakeExtract('Version two')
    });

    assert.equal(getDocument(box.db, v1.document!.id)!.status, 'superseded');
    assert.equal(getDocument(box.db, v2.document!.id)!.status, 'success');
    assert.equal(listDocuments(box.db).length, 1);
    assert.equal(listDocuments(box.db, true).length, 2);
  } finally {
    box.cleanup();
  }
});

test('pdf page markers alone are not a text layer', () => {
  assert.equal(hasTextLayer(''), false);
  assert.equal(hasTextLayer('-- 1 of 3 --\n\n-- 2 of 3 --\n\n-- 3 of 3 --'), false);
  assert.equal(hasTextLayer('-- 1 of 1 --'), false);
  assert.equal(hasTextLayer('-- 1 of 1 --\nName: Rahul Sharma\nDate of Birth: 15/08/2005'), true);
});

test('a cancelled job answers 409, a real failure answers 500', () => {
  const cancelled = ingestFailure(new JobCancelledError(), 'Reprocess failed');
  assert.equal(cancelled.status, 409);
  assert.equal(cancelled.body.status, 'cancelled');
  assert.match(cancelled.body.error, /cancel/i);

  const failed = ingestFailure(new Error('disk on fire'), 'Reprocess failed');
  assert.equal(failed.status, 500);
  assert.equal(failed.body.status, 'failed');
  assert.equal(failed.body.error, 'disk on fire');

  assert.equal(ingestFailure(new Error(''), 'Reprocess failed').body.error, 'Reprocess failed');
});

test('a cancelled reprocess keeps the previous result', async () => {
  const box = sandbox();
  try {
    const bytes = Buffer.from('stable original bytes');
    const created = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx: makeCtx().ctx,
      fileName: 'policy.pdf',
      fileType: 'pdf',
      sha256: sha256(bytes),
      size: bytes.length,
      buffer: bytes,
      extract: fakeExtract('Old verified text')
    });

    const original = getDocument(box.db, created.document!.id)!;

    await assert.rejects(
      reprocessStored({
        db: box.db,
        dataRoot: box.dataRoot,
        document: original,
        ctx: makeCtx({ cancelAtCall: 1 }).ctx,
        extract: cancellingExtract()
      }),
      JobCancelledError
    );

    const after = getDocument(box.db, original.id)!;
    assert.equal(after.raw_text, 'Old verified text');
    assert.equal(after.fields.length, 1);
    assert.equal(after.status, 'success');
  } finally {
    box.cleanup();
  }
});

test('a real text PDF is ingested end to end without OCR', async () => {
  const box = sandbox();
  try {
    const pdf = minimalPdf('Ravi Kumar Roll No 2211001234567');
    const outcome = await ingestUpload({
      db: box.db,
      dataRoot: box.dataRoot,
      ctx: makeCtx().ctx,
      fileName: 'id-card.pdf',
      fileType: 'pdf',
      sha256: sha256(pdf),
      size: pdf.length,
      buffer: pdf
    });

    assert.equal(outcome.status, 'success');
    const doc = getDocument(box.db, outcome.document!.id)!;
    assert.equal(doc.status, 'success');
    assert.ok(doc.raw_text.includes('Ravi Kumar'), `expected the PDF text, got: ${doc.raw_text.slice(0, 120)}`);
    assert.ok(doc.page_count >= 1);
  } finally {
    box.cleanup();
  }
});
