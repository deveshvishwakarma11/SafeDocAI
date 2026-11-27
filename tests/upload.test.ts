import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { Readable } from 'node:stream';

import {
  clearStaleTempFiles,
  fileTypeFromName,
  maxUploadBytes,
  receiveUpload,
  UploadTooLargeError
} from '../server/upload';

function tempDir(): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-upload-'));
}

test('receiveUpload writes the bytes it hashes', async () => {
  const dir = tempDir();
  const payload = Buffer.from('roll number 2211001234567');

  const received = await receiveUpload(Readable.from([payload]), dir, 1024 * 1024);

  assert.equal(received.size, payload.length);
  assert.equal(received.sha256, crypto.createHash('sha256').update(payload).digest('hex'));
  assert.deepEqual(fs.readFileSync(received.tmp_path), payload);

  fs.rmSync(dir, { recursive: true, force: true });
});

test('multi-chunk upload hashes the concatenation', async () => {
  const dir = tempDir();
  const chunks = [Buffer.from('Ravi '), Buffer.from('Kumar '), Buffer.from('2211001234567')];
  const received = await receiveUpload(Readable.from(chunks), dir, 1024 * 1024);

  assert.equal(received.size, 24);
  assert.equal(
    received.sha256,
    crypto.createHash('sha256').update(Buffer.concat(chunks)).digest('hex')
  );

  fs.rmSync(dir, { recursive: true, force: true });
});

test('UploadTooLarge removes the temp file', async () => {
  const dir = tempDir();

  await assert.rejects(
    receiveUpload(Readable.from([Buffer.alloc(2048)]), dir, 1024),
    UploadTooLargeError
  );

  assert.deepEqual(fs.readdirSync(dir), []);
  fs.rmSync(dir, { recursive: true, force: true });
});

test('an aborted stream removes the temp file', async () => {
  const dir = tempDir();
  let reads = 0;
  const stream = new Readable({
    read() {
      if (reads++ === 0) {
        this.push(Buffer.alloc(512));
        return;
      }
      this.destroy(new Error('client aborted'));
    }
  });

  await assert.rejects(receiveUpload(stream, dir, 1024 * 1024), /client aborted/);
  assert.deepEqual(fs.readdirSync(dir), []);

  fs.rmSync(dir, { recursive: true, force: true });
});

test('stale .part files are pruned on startup, other files are kept', () => {
  const dir = tempDir();
  fs.writeFileSync(path.join(dir, 'dead.part'), 'x');
  fs.writeFileSync(path.join(dir, 'keep.txt'), 'x');

  assert.equal(clearStaleTempFiles(dir), 1);
  assert.deepEqual(fs.readdirSync(dir), ['keep.txt']);

  fs.rmSync(dir, { recursive: true, force: true });
});

test('fileTypeFromName maps the supported extensions', () => {
  assert.equal(fileTypeFromName('id.pdf'), 'pdf');
  assert.equal(fileTypeFromName('scan.PDF'), 'pdf');
  assert.equal(fileTypeFromName('photo.jpeg'), 'jpg');
  assert.equal(fileTypeFromName('photo.JPG'), 'jpg');
  assert.equal(fileTypeFromName('screen.png'), 'png');
  assert.equal(fileTypeFromName('notes.txt'), 'other');
  assert.equal(fileTypeFromName('no-extension'), 'other');
});

test('MAX_UPLOAD_MB overrides the 50 MB default', () => {
  const previous = process.env.MAX_UPLOAD_MB;
  try {
    process.env.MAX_UPLOAD_MB = '8';
    assert.equal(maxUploadBytes(), 8 * 1024 * 1024);

    delete process.env.MAX_UPLOAD_MB;
    assert.equal(maxUploadBytes(), 50 * 1024 * 1024);
  } finally {
    if (previous === undefined) delete process.env.MAX_UPLOAD_MB;
    else process.env.MAX_UPLOAD_MB = previous;
  }
});
