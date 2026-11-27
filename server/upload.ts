/**
 * Raw upload receiver
 * -------------------
 * The browser POSTs the File as an octet stream, so no base64 copy exists in
 * the browser, on the wire, or on the server. Bytes go straight to
 * data/tmp/<uuid>.part while SHA-256 is computed (constant memory), and the
 * temp file is removed on any error, size breach or aborted request.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { once } from 'node:events';
import { MAX_FILE_BYTES } from './fileStore';

export class UploadTooLargeError extends Error {
  constructor(maxBytes: number) {
    super(`File exceeds the ${Math.round(maxBytes / (1024 * 1024))} MB limit.`);
    this.name = 'UploadTooLargeError';
  }
}

/** MAX_UPLOAD_MB overrides the shared 50 MB default (used by tests and the verification script). */
export function maxUploadBytes(): number {
  const mb = Number(process.env.MAX_UPLOAD_MB);
  if (Number.isFinite(mb) && mb > 0) return Math.round(mb * 1024 * 1024);
  return MAX_FILE_BYTES;
}

export function fileTypeFromName(fileName: string): 'pdf' | 'jpg' | 'png' | 'other' {
  const extension = fileName.split('.').pop()?.toLowerCase() || '';
  if (extension === 'pdf') return 'pdf';
  if (extension === 'jpg' || extension === 'jpeg') return 'jpg';
  if (extension === 'png') return 'png';
  return 'other';
}

export interface ReceivedUpload {
  tmp_path: string;
  size: number;
  sha256: string;
}

export function removeTempFile(tmpPath: string): void {
  try {
    fs.rmSync(tmpPath, { force: true });
  } catch {
    // best effort: a locked temp file is still pruned on next startup
  }
}

/** Startup hygiene: a crash mid-upload must not leave .part files behind. */
export function clearStaleTempFiles(tmpDir: string): number {
  let removed = 0;
  try {
    for (const entry of fs.readdirSync(tmpDir)) {
      if (!entry.endsWith('.part')) continue;
      try {
        fs.rmSync(path.join(tmpDir, entry), { force: true });
        removed += 1;
      } catch {
        // ignore a file another process still holds
      }
    }
  } catch {
    // directory does not exist yet
  }
  return removed;
}

export async function receiveUpload(
  stream: NodeJS.ReadableStream,
  tmpDir: string,
  maxBytes: number
): Promise<ReceivedUpload> {
  fs.mkdirSync(tmpDir, { recursive: true });
  const tmpPath = path.join(tmpDir, `${crypto.randomUUID()}.part`);
  const out = fs.createWriteStream(tmpPath);
  const hash = crypto.createHash('sha256');
  let size = 0;

  try {
    for await (const chunk of stream as AsyncIterable<Buffer | string>) {
      const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      size += buffer.length;
      if (size > maxBytes) throw new UploadTooLargeError(maxBytes);
      hash.update(buffer);
      if (!out.write(buffer)) await once(out, 'drain');
    }
    await new Promise<void>((resolve, reject) => {
      out.end((error?: Error | null) => (error ? reject(error) : resolve()));
    });
    return { tmp_path: tmpPath, size, sha256: hash.digest('hex') };
  } catch (error) {
    // Close the descriptor before unlinking: on Windows the pending write would
    // otherwise fail later with ENOENT on the removed path.
    await new Promise<void>(resolve => {
      if (out.destroyed || out.closed) {
        resolve();
        return;
      }
      out.once('close', () => resolve());
      out.destroy();
    });
    removeTempFile(tmpPath);
    throw error;
  }
}
