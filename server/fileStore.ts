/**
 * SafeDocAI Managed File Store
 * -----------------------------
 * Implements Backend Schema §04 "managed-file-store design" + §12 path-safety:
 *  - originals:   data/documents/<artifact_stem>.<ext>
 *  - stage-2:     data/output/<artifact_stem>/...
 *  - understood:  data/understood/<artifact_stem>.json
 *  - every read/unlink is validated against the managed root before use (§12)
 *  - PRD M2 size cap enforced here so every entry point shares one number
 */
import fs from 'node:fs';
import path from 'node:path';
import { createHash, randomUUID } from 'node:crypto';

/** PRD M2: 50 MB per file cap — single source of truth (docs: shared owned fix). */
export const MAX_FILE_BYTES = 50 * 1024 * 1024;

export interface StoreDirs {
  dataRoot: string;
  documentsDir: string;
  outputDir: string;
  understoodDir: string;
  tmpDir: string;
  trashDir: string;
}

export function getStoreDirs(dataRoot: string): StoreDirs {
  return {
    dataRoot,
    documentsDir: path.join(dataRoot, 'documents'),
    outputDir: path.join(dataRoot, 'output'),
    understoodDir: path.join(dataRoot, 'understood'),
    tmpDir: path.join(dataRoot, 'tmp'),
    trashDir: path.join(dataRoot, 'trash')
  };
}

export function ensureStoreDirs(dataRoot: string): StoreDirs {
  const dirs = getStoreDirs(dataRoot);
  fs.mkdirSync(dirs.documentsDir, { recursive: true });
  fs.mkdirSync(dirs.outputDir, { recursive: true });
  fs.mkdirSync(dirs.understoodDir, { recursive: true });
  fs.mkdirSync(dirs.tmpDir, { recursive: true });
  fs.mkdirSync(dirs.trashDir, { recursive: true });
  return dirs;
}

const SAFE_STEM = /^[a-zA-Z0-9_-]+$/;

/** §12: reject any artifact stem that could escape the managed root. */
function assertSafeStem(artifactStem: string): void {
  if (!SAFE_STEM.test(artifactStem)) {
    throw new Error(`Unsafe artifact stem rejected: "${artifactStem}"`);
  }
}

/**
 * §12: managed paths are stored as "data/documents/<stem>.<ext>" — relative to
 * the store's parent folder. Resolve them against the CONFIGURED store root, not
 * process.cwd(), so a relocated store (SAFEDOC_DATA_DIR) still works; then prove
 * the result stays inside the store.
 */
export function assertManagedPath(dataRoot: string, relativePath: string): string {
  const resolvedRoot = path.resolve(dataRoot);
  const parts = relativePath.split(/[\\/]+/).filter(Boolean);
  // Legacy rows are store-prefixed ("data/documents/..."); new rows are root-relative.
  if (parts[0] === 'data' || parts[0] === path.basename(resolvedRoot)) parts.shift();

  const resolved = path.resolve(resolvedRoot, ...parts);
  if (resolved !== resolvedRoot && !resolved.startsWith(resolvedRoot + path.sep)) {
    throw new Error(`Path escapes managed store root: "${relativePath}"`);
  }
  return resolved;
}

export function saveOriginal(dataRoot: string, buffer: Buffer, artifactStem: string, ext: string): string {
  assertSafeStem(artifactStem);
  const relativePath = path.posix.join('documents', `${artifactStem}.${ext}`);
  const absolutePath = assertManagedPath(dataRoot, relativePath);
  fs.writeFileSync(absolutePath, buffer);
  return relativePath;
}

/** Move a received temp file into the managed store (no second copy of the bytes). */
export function storeOriginalFromFile(dataRoot: string, tmpPath: string, artifactStem: string, ext: string): string {
  assertSafeStem(artifactStem);
  const relativePath = path.posix.join('documents', `${artifactStem}.${ext}`);
  const absolutePath = assertManagedPath(dataRoot, relativePath);
  fs.rmSync(absolutePath, { force: true });
  try {
    fs.renameSync(tmpPath, absolutePath);
  } catch {
    // Different volume or a Windows lock: fall back to a copy, still atomic enough.
    fs.copyFileSync(tmpPath, absolutePath);
    fs.rmSync(tmpPath, { force: true });
  }
  return relativePath;
}

export function originalAbsolutePath(dataRoot: string, relativePath: string): string {
  return assertManagedPath(dataRoot, relativePath);
}

export function readOriginal(dataRoot: string, relativePath: string): Buffer {
  const absolutePath = originalAbsolutePath(dataRoot, relativePath);
  return fs.readFileSync(absolutePath);
}

export function originalExists(dataRoot: string, relativePath: string): boolean {
  try {
    // A directory at the managed path is not a usable original.
    return fs.statSync(originalAbsolutePath(dataRoot, relativePath)).isFile();
  } catch {
    return false;
  }
}

export interface QuarantineEntry {
  path: string;
  name: string;
  documentId: number | null;
  partial: boolean;
}

/** Entries under data/trash. `.part` files are never valid recovery copies. */
export function listQuarantineEntries(dataRoot: string): QuarantineEntry[] {
  const dirs = getStoreDirs(dataRoot);
  let entries: fs.Dirent[] = [];
  try {
    entries = fs.readdirSync(dirs.trashDir, { withFileTypes: true });
  } catch {
    return [];
  }
  return entries
    .filter(entry => entry.isFile())
    .map(entry => {
      const match = /^(\d+)_/.exec(entry.name);
      return {
        path: path.join(dirs.trashDir, entry.name),
        name: entry.name,
        documentId: match ? Number(match[1]) : null,
        partial: entry.name.endsWith('.part')
      };
    });
}

function hashFile(filePath: string): string {
  return createHash('sha256').update(fs.readFileSync(filePath)).digest('hex');
}

/**
 * Moves the original into data/trash before the row is deleted. A rename is
 * atomic; the copy fallback is verified before the source is unlinked.
 */
export function quarantineOriginal(
  dataRoot: string,
  documentId: number,
  relativePath: string,
  expectedHash?: string
): string {
  const dirs = getStoreDirs(dataRoot);
  const source = originalAbsolutePath(dataRoot, relativePath);
  const target = path.join(dirs.trashDir, `${documentId}_${randomUUID()}.bin`);
  fs.mkdirSync(dirs.trashDir, { recursive: true });

  try {
    fs.renameSync(source, target);
    return target;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EXDEV') throw error;
  }

  const partPath = `${target}.part`;
  try {
    fs.copyFileSync(source, partPath);
    const sourceSize = fs.statSync(source).size;
    const copySize = fs.statSync(partPath).size;
    if (sourceSize !== copySize) {
      throw new Error(`Quarantine copy size mismatch (${copySize} != ${sourceSize})`);
    }
    if (expectedHash && hashFile(partPath) !== expectedHash) {
      throw new Error('Quarantine copy hash mismatch');
    }
    fs.renameSync(partPath, target);
  } catch (error) {
    fs.rmSync(partPath, { force: true });
    throw error;
  }

  try {
    fs.rmSync(source, { force: true });
  } catch (error) {
    // The verified copy remains; the live row and startup reconciliation handle it.
    throw error;
  }
  return target;
}

/** Moves a quarantine copy back. Refuses to overwrite an existing original. */
export function restoreQuarantinedOriginal(
  dataRoot: string,
  relativePath: string,
  trashPath: string
): void {
  const target = originalAbsolutePath(dataRoot, relativePath);
  if (fs.existsSync(target)) {
    throw new Error('Original already exists; refusing to overwrite it');
  }
  fs.mkdirSync(path.dirname(target), { recursive: true });
  try {
    fs.renameSync(trashPath, target);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EXDEV') throw error;
    const partPath = `${target}.restore.part`;
    try {
      fs.copyFileSync(trashPath, partPath);
      if (fs.statSync(partPath).size !== fs.statSync(trashPath).size) {
        throw new Error('Restore copy size mismatch');
      }
      fs.renameSync(partPath, target);
    } catch (copyError) {
      fs.rmSync(partPath, { force: true });
      throw copyError;
    }
    fs.rmSync(trashPath, { force: true });
  }
}

export function purgeQuarantined(trashPath: string): void {
  fs.rmSync(trashPath, { force: true });
}

/** Removes understood/output only; the original is intentionally untouched. */
function removeDerivedArtifacts(dataRoot: string, artifactStem: string): string[] {
  const dirs = getStoreDirs(dataRoot);
  const failures: string[] = [];
  if (!SAFE_STEM.test(artifactStem)) {
    failures.push(`unsafe artifact stem: "${artifactStem}"`);
    return failures;
  }
  const attempt = (label: string, action: () => void) => {
    try {
      action();
    } catch (e) {
      failures.push(`${label}: ${(e as Error).message}`);
    }
  };
  attempt('understood', () =>
    fs.rmSync(path.join(dirs.understoodDir, `${artifactStem}.json`), { force: true })
  );
  attempt('output', () =>
    fs.rmSync(path.join(dirs.outputDir, artifactStem), { recursive: true, force: true })
  );
  return failures;
}

export function deleteDerivedArtifacts(
  dataRoot: string,
  artifactStem: string,
  options: { strict?: boolean } = {}
): void {
  const failures = removeDerivedArtifacts(dataRoot, artifactStem);
  if (failures.length > 0) {
    if (options.strict) throw new Error(failures.join('; '));
    console.warn(`[fileStore] could not remove derived artifacts for "${artifactStem}":`, failures.join('; '));
  }
}

/**
 * Removal (FR-13 "Remove from SafeDocAI"): deletes ONLY managed paths —
 * original, stage-2 output dir, understood artifact. Unmanaged user paths are refused.
 */
export function deleteManagedArtifacts(
  dataRoot: string,
  relativePath: string,
  artifactStem: string,
  options: { strict?: boolean } = {}
): void {
  const failures = removeDerivedArtifacts(dataRoot, artifactStem);

  // The original is the user's only copy: never remove it if cleanup already failed.
  if (failures.length === 0) {
    try {
      fs.rmSync(originalAbsolutePath(dataRoot, relativePath), { force: true });
    } catch (e) {
      failures.push(`original: ${(e as Error).message}`);
    }
  }

  if (failures.length > 0) {
    if (options.strict) throw new Error(failures.join('; '));
    console.warn(`[fileStore] could not remove every artifact for "${relativePath}":`, failures.join('; '));
  }
}

export function writeUnderstoodArtifact(dataRoot: string, artifactStem: string, artifact: unknown): string {
  assertSafeStem(artifactStem);
  const dirs = getStoreDirs(dataRoot);
  const target = path.join(dirs.understoodDir, `${artifactStem}.json`);
  fs.writeFileSync(target, JSON.stringify(artifact, null, 2));
  return path.posix.join('data/understood', `${artifactStem}.json`);
}

function dirBytes(dir: string): number {
  let total = 0;
  let entries: fs.Dirent[] = [];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return 0;
  }
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    try {
      if (entry.isDirectory()) total += dirBytes(full);
      else total += fs.statSync(full).size;
    } catch {
      // ignore transient files
    }
  }
  return total;
}

/** Real bytes on disk (documents + understood), used by honest diagnostics. */
export function bytesUsed(dataRoot: string): number {
  const dirs = getStoreDirs(dataRoot);
  return dirBytes(dirs.documentsDir) + dirBytes(dirs.understoodDir);
}

const MIME_BY_TYPE: Record<string, string> = {
  pdf: 'application/pdf',
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg'
};

export function mimeForType(fileType: string): string {
  return MIME_BY_TYPE[fileType] || 'application/octet-stream';
}
