/**
 * Document deletion + store reconciliation.
 * -----------------------------------------
 * The original is quarantined before the row is deleted, so a failed row delete
 * or crash can never leave a live row whose original was destroyed. Derived
 * files are removed first; the original is restored if the row survives.
 */
import fs from 'node:fs';
import path from 'node:path';
import type { DatabaseSync } from 'node:sqlite';
import {
  deleteDocument,
  getDeleteRow,
  listOriginalCandidates,
  markOriginalMissing
} from './db';
import {
  deleteDerivedArtifacts,
  getStoreDirs,
  listQuarantineEntries,
  originalExists,
  purgeQuarantined,
  quarantineOriginal,
  restoreQuarantinedOriginal
} from './fileStore';

export interface DeleteOutcome {
  ok: boolean;
  error?: 'not_found' | 'files' | 'row' | 'restore';
}

export const MISSING_ORIGINAL_MESSAGE =
  'Original file is missing from the managed store. Re-upload the file to restore preview and reprocessing.';

export function deleteDocumentWithArtifacts(
  db: DatabaseSync,
  dataRoot: string,
  id: number
): DeleteOutcome {
  const row = getDeleteRow(db, id);
  if (!row) return { ok: false, error: 'not_found' };

  // Derived files can be regenerated; the original cannot. Do these first.
  try {
    deleteDerivedArtifacts(dataRoot, row.artifact_stem, { strict: true });
  } catch (error) {
    console.warn(`[delete] kept document ${id}; derived files not removed:`, (error as Error).message);
    return { ok: false, error: 'files' };
  }

  let trashPath: string | null = null;
  try {
    trashPath = quarantineOriginal(dataRoot, id, row.file_path, row.content_hash);
  } catch (error) {
    // An already-missing original is not a reason to block deleting the row.
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
      console.warn(`[delete] kept document ${id}; nothing quarantined:`, (error as Error).message);
      return { ok: false, error: 'files' };
    }
  }

  let deleteFailure: unknown;
  try {
    deleteDocument(db, id);
  } catch (error) {
    deleteFailure = error;
  }

  // An exception does not prove the DELETE failed: verify the row explicitly.
  let rowAfter;
  try {
    rowAfter = getDeleteRow(db, id);
  } catch (error) {
    console.error(
      `[delete] could not confirm row ${id}; original preserved in quarantine:`,
      (error as Error).message
    );
    return { ok: false, error: 'restore' };
  }

  if (rowAfter) {
    if (!trashPath) return { ok: false, error: 'row' };
    try {
      restoreQuarantinedOriginal(dataRoot, row.file_path, trashPath);
      return { ok: false, error: 'row' };
    } catch (error) {
      console.error(
        `[delete] row ${id} survived and the original could not be restored; kept in quarantine:`,
        (error as Error).message
      );
      return { ok: false, error: 'restore' };
    }
  }

  if (deleteFailure) {
    console.warn(
      `[delete] row ${id} deletion reported an error after the row was gone:`,
      (deleteFailure as Error).message
    );
  }

  if (trashPath) {
    try {
      purgeQuarantined(trashPath);
    } catch (error) {
      // No row remains; startup reconciliation purges this later.
      console.warn(`[delete] row ${id} gone but quarantine purge failed:`, (error as Error).message);
    }
  }
  return { ok: true };
}

export function deleteAllDocumentsWithArtifacts(
  db: DatabaseSync,
  dataRoot: string
): { removed: number; failed: number } {
  const rows = db.prepare('SELECT id FROM documents').all() as { id: number }[];
  let removed = 0;
  let failed = 0;
  for (const row of rows) {
    if (deleteDocumentWithArtifacts(db, dataRoot, row.id).ok) removed += 1;
    else failed += 1;
  }
  return { removed, failed };
}

export interface TrashReconciliation {
  restored: number;
  purged: number;
  kept: number;
  partials: number;
}

/**
 * Idempotent startup pass over data/trash:
 *  - live row + missing original -> restore
 *  - live row + original already present -> purge the stale copy
 *  - no row -> purge
 *  - `.part` is never a valid copy (the original is intact by construction)
 */
export function reconcileTrash(db: DatabaseSync, dataRoot: string): TrashReconciliation {
  const result: TrashReconciliation = { restored: 0, purged: 0, kept: 0, partials: 0 };

  for (const entry of listQuarantineEntries(dataRoot)) {
    if (entry.partial) {
      try {
        purgeQuarantined(entry.path);
        result.partials += 1;
      } catch (error) {
        result.kept += 1;
        console.warn(`[trash] could not remove abandoned ${entry.name}:`, (error as Error).message);
      }
      continue;
    }

    if (entry.documentId === null) {
      try {
        purgeQuarantined(entry.path);
        result.purged += 1;
      } catch {
        result.kept += 1;
      }
      continue;
    }

    let row;
    try {
      row = getDeleteRow(db, entry.documentId);
    } catch {
      result.kept += 1;
      continue;
    }

    if (!row) {
      try {
        purgeQuarantined(entry.path);
        result.purged += 1;
      } catch {
        result.kept += 1;
      }
      continue;
    }

    if (originalExists(dataRoot, row.file_path)) {
      try {
        purgeQuarantined(entry.path);
        result.purged += 1;
      } catch {
        result.kept += 1;
      }
      continue;
    }

    try {
      restoreQuarantinedOriginal(dataRoot, row.file_path, entry.path);
      result.restored += 1;
    } catch (error) {
      result.kept += 1;
      console.warn(
        `[trash] kept ${entry.name} for document ${row.id}; restore will retry:`,
        (error as Error).message
      );
    }
  }

  return result;
}

/**
 * Marks visible/superseded rows whose managed original disappeared and has no
 * usable quarantine copy. Superseded rows are included because the version
 * policy retains their originals (server/db.ts supersedeOlderVersions); a
 * row that was legitimately purged no longer exists here.
 *
 * Only status/error_message change: raw_text, fields and chunks are preserved.
 * A second pass selects nothing because the row is already failed.
 */
export function reconcileMissingOriginals(
  db: DatabaseSync,
  dataRoot: string
): { marked: number; deferred: number } {
  const deferredIds = new Set(
    listQuarantineEntries(dataRoot)
      .filter(entry => !entry.partial && entry.documentId !== null)
      .map(entry => entry.documentId as number)
  );

  let marked = 0;
  let deferred = 0;
  for (const row of listOriginalCandidates(db)) {
    if (deferredIds.has(row.id)) {
      deferred += 1;
      continue;
    }
    if (!originalExists(dataRoot, row.file_path)) {
      marked += markOriginalMissing(db, row.id, MISSING_ORIGINAL_MESSAGE);
    }
  }
  return { marked, deferred };
}

/**
 * Deletes understood/*.json whose document row no longer exists, but only files
 * older than the guard window, so an in-flight ingest's fresh artifact is safe.
 */
export function reconcileOrphanedArtifacts(
  db: DatabaseSync,
  dataRoot: string,
  minAgeMs = 10 * 60 * 1000
): { removed: number; kept: number } {
  const dirs = getStoreDirs(dataRoot);
  const stems = new Set(
    (db.prepare('SELECT artifact_stem FROM documents').all() as { artifact_stem: string }[]).map(
      row => row.artifact_stem
    )
  );
  let entries: fs.Dirent[] = [];
  try {
    entries = fs.readdirSync(dirs.understoodDir, { withFileTypes: true });
  } catch {
    return { removed: 0, kept: 0 };
  }
  const cutoff = Date.now() - minAgeMs;
  let removed = 0;
  let kept = 0;
  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith('.json')) continue;
    const stem = entry.name.slice(0, -'.json'.length);
    if (stems.has(stem)) continue;
    const full = path.join(dirs.understoodDir, entry.name);
    try {
      if (fs.statSync(full).mtimeMs < cutoff) {
        fs.rmSync(full, { force: true });
        removed += 1;
      } else {
        kept += 1;
      }
    } catch {
      kept += 1;
    }
  }
  return { removed, kept };
}
