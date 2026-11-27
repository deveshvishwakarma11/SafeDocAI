import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import {
  createProcessingDocument,
  deleteDocument,
  finalizeDocument,
  getDocument,
  openDatabase,
  supersedeOlderVersions
} from '../server/db';
import {
  ensureStoreDirs,
  getStoreDirs,
  originalExists,
  quarantineOriginal,
  saveOriginal,
  writeUnderstoodArtifact
} from '../server/fileStore';
import {
  deleteAllDocumentsWithArtifacts,
  deleteDocumentWithArtifacts,
  MISSING_ORIGINAL_MESSAGE,
  reconcileMissingOriginals,
  reconcileOrphanedArtifacts,
  reconcileTrash
} from '../server/maintenance';

interface Fixture {
  root: string;
  db: DatabaseSync;
  dbPath: string;
  dirs: ReturnType<typeof getStoreDirs>;
}

function tempFixture(): Fixture {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-maint-'));
  const dirs = ensureStoreDirs(root);
  const dbPath = path.join(root, 'test.sqlite');
  const db = openDatabase(dbPath);
  return { root, db, dbPath, dirs };
}

function addDocument(fixture: Fixture, name: string, hashChar: string): { id: number; stem: string } {
  const hash = hashChar.repeat(64);
  const stem = `${name.replace(/[^a-zA-Z0-9_-]/g, '_')}_${hash.slice(0, 10)}`;
  const id = createProcessingDocument(fixture.db, {
    file_name: name,
    file_type: 'pdf',
    file_path: `documents/${stem}.pdf`,
    content_hash: hash,
    artifact_stem: stem,
    file_size_bytes: 3
  });
  finalizeDocument(fixture.db, id, {
    raw_text: `text for ${name}`,
    category: 'General Document',
    page_count: 1,
    status: 'success'
  });
  saveOriginal(fixture.root, Buffer.from(`bytes-${name}`), stem, 'pdf');
  writeUnderstoodArtifact(fixture.root, stem, {
    document_id: id,
    file_name: name,
    file_type: 'pdf',
    content_hash: hash,
    artifact_stem: stem,
    category: 'General Document',
    file_path: `documents/${stem}.pdf`,
    created_at: new Date().toISOString(),
    extracted_metadata: [],
    chunks_count: 1
  });
  return { id, stem };
}

function cleanup(fixture: Fixture): void {
  fixture.db.close();
  fs.rmSync(fixture.root, { recursive: true, force: true });
}

test('deletion removes files before the row and leaves nothing behind', () => {
  const fixture = tempFixture();
  try {
    const { id, stem } = addDocument(fixture, 'marksheet.pdf', 'a');
    const outcome = deleteDocumentWithArtifacts(fixture.db, fixture.root, id);

    assert.equal(outcome.ok, true);
    assert.equal(getDocument(fixture.db, id), undefined);
    assert.equal(fs.existsSync(path.join(fixture.dirs.documentsDir, `${stem}.pdf`)), false);
    assert.equal(fs.existsSync(path.join(fixture.dirs.understoodDir, `${stem}.json`)), false);
    assert.deepEqual(fs.readdirSync(fixture.dirs.trashDir), []);
  } finally {
    cleanup(fixture);
  }
});

test('failed file removal keeps the database row and the original', () => {
  const fixture = tempFixture();
  try {
    const { id, stem } = addDocument(fixture, 'aadhaar.pdf', 'b');
    const artifact = path.join(fixture.dirs.understoodDir, `${stem}.json`);
    fs.rmSync(artifact);
    fs.mkdirSync(artifact);
    fs.writeFileSync(path.join(artifact, 'locked'), 'x');

    const outcome = deleteDocumentWithArtifacts(fixture.db, fixture.root, id);

    assert.equal(outcome.ok, false);
    assert.equal(outcome.error, 'files');
    assert.notEqual(getDocument(fixture.db, id), undefined);
    assert.equal(fs.existsSync(path.join(fixture.dirs.documentsDir, `${stem}.pdf`)), true);
    assert.deepEqual(fs.readdirSync(fixture.dirs.trashDir), []);
  } finally {
    cleanup(fixture);
  }
});

test('bulk deletion is per-document all-or-nothing and reports partial failure', () => {
  const fixture = tempFixture();
  try {
    const first = addDocument(fixture, 'one.pdf', 'c');
    const second = addDocument(fixture, 'two.pdf', 'd');
    const blockedArtifact = path.join(fixture.dirs.understoodDir, `${second.stem}.json`);
    fs.rmSync(blockedArtifact);
    fs.mkdirSync(blockedArtifact);

    const result = deleteAllDocumentsWithArtifacts(fixture.db, fixture.root);

    assert.deepEqual(result, { removed: 1, failed: 1 });
    assert.equal(getDocument(fixture.db, first.id), undefined);
    assert.notEqual(getDocument(fixture.db, second.id), undefined);
    assert.equal(fs.existsSync(path.join(fixture.dirs.documentsDir, `${second.stem}.pdf`)), true);
  } finally {
    cleanup(fixture);
  }
});

test('orphan understood artifacts are removed only when old and unlinked', () => {
  const fixture = tempFixture();
  try {
    const linked = addDocument(fixture, 'linked.pdf', 'e');
    const oldPath = path.join(fixture.dirs.understoodDir, 'orphan_old.json');
    const newPath = path.join(fixture.dirs.understoodDir, 'orphan_new.json');
    fs.writeFileSync(oldPath, '{}');
    fs.writeFileSync(newPath, '{}');
    const oldTime = new Date(Date.now() - 11 * 60 * 1000);
    fs.utimesSync(oldPath, oldTime, oldTime);

    const result = reconcileOrphanedArtifacts(fixture.db, fixture.root);

    assert.deepEqual(result, { removed: 1, kept: 1 });
    assert.equal(fs.existsSync(oldPath), false);
    assert.equal(fs.existsSync(newPath), true);
    assert.equal(
      fs.existsSync(path.join(fixture.dirs.understoodDir, `${linked.stem}.json`)),
      true
    );
  } finally {
    cleanup(fixture);
  }
});

test('row deletion failure keeps the row and restores the original', () => {
  const fixture = tempFixture();
  let lock: DatabaseSync | undefined;
  try {
    const { id, stem } = addDocument(fixture, 'busy.pdf', 'g');
    fixture.db.exec('PRAGMA busy_timeout = 0;');
    lock = new DatabaseSync(fixture.dbPath);
    lock.exec('BEGIN IMMEDIATE;');

    const outcome = deleteDocumentWithArtifacts(fixture.db, fixture.root, id);

    assert.equal(outcome.ok, false);
    assert.equal(outcome.error, 'row');
    assert.notEqual(getDocument(fixture.db, id), undefined);
    assert.equal(originalExists(fixture.root, `documents/${stem}.pdf`), true);
    assert.deepEqual(fs.readdirSync(fixture.dirs.trashDir), []);
  } finally {
    if (lock) {
      try {
        lock.exec('ROLLBACK;');
      } catch {
        // transaction may already be gone
      }
      lock.close();
    }
    cleanup(fixture);
  }
});

test('crash after quarantine restores the original on startup', () => {
  const fixture = tempFixture();
  try {
    const { id, stem } = addDocument(fixture, 'quarantined.pdf', 'h');
    const row = getDocument(fixture.db, id)!;
    const trashPath = quarantineOriginal(fixture.root, id, row.file_path, row.content_hash);
    assert.equal(fs.existsSync(trashPath), true);
    assert.equal(originalExists(fixture.root, row.file_path), false);

    fixture.db.close();
    fixture.db = openDatabase(fixture.dbPath);
    const result = reconcileTrash(fixture.db, fixture.root);

    assert.deepEqual(result, { restored: 1, purged: 0, kept: 0, partials: 0 });
    assert.equal(originalExists(fixture.root, `documents/${stem}.pdf`), true);
    assert.equal(getDocument(fixture.db, id)?.status, 'success');
    assert.deepEqual(fs.readdirSync(fixture.dirs.trashDir), []);
  } finally {
    cleanup(fixture);
  }
});

test('crash after row deletion purges the quarantine copy on startup', () => {
  const fixture = tempFixture();
  try {
    const { id, stem } = addDocument(fixture, 'deleted.pdf', 'i');
    const row = getDocument(fixture.db, id)!;
    quarantineOriginal(fixture.root, id, row.file_path, row.content_hash);
    deleteDocument(fixture.db, id);

    fixture.db.close();
    fixture.db = openDatabase(fixture.dbPath);
    const result = reconcileTrash(fixture.db, fixture.root);

    assert.deepEqual(result, { restored: 0, purged: 1, kept: 0, partials: 0 });
    assert.equal(getDocument(fixture.db, id), undefined);
    assert.equal(originalExists(fixture.root, `documents/${stem}.pdf`), false);
    assert.deepEqual(fs.readdirSync(fixture.dirs.trashDir), []);
  } finally {
    cleanup(fixture);
  }
});

test('missing original without quarantine is marked failed once', () => {
  const fixture = tempFixture();
  try {
    const { id, stem } = addDocument(fixture, 'missing.pdf', 'j');
    fs.rmSync(path.join(fixture.dirs.documentsDir, `${stem}.pdf`));

    const first = reconcileMissingOriginals(fixture.db, fixture.root);
    assert.deepEqual(first, { marked: 1, deferred: 0 });

    const doc = getDocument(fixture.db, id)!;
    assert.equal(doc.status, 'failed');
    assert.equal(doc.error_message, MISSING_ORIGINAL_MESSAGE);
    assert.equal(doc.raw_text, 'text for missing.pdf');

    const second = reconcileMissingOriginals(fixture.db, fixture.root);
    assert.deepEqual(second, { marked: 0, deferred: 0 });
  } finally {
    cleanup(fixture);
  }
});

test('missing original with a recoverable quarantine is restored, not marked failed', () => {
  const fixture = tempFixture();
  try {
    const { id, stem } = addDocument(fixture, 'recoverable.pdf', 'k');
    const row = getDocument(fixture.db, id)!;
    quarantineOriginal(fixture.root, id, row.file_path, row.content_hash);

    assert.deepEqual(reconcileMissingOriginals(fixture.db, fixture.root), {
      marked: 0,
      deferred: 1
    });
    assert.deepEqual(reconcileTrash(fixture.db, fixture.root), {
      restored: 1,
      purged: 0,
      kept: 0,
      partials: 0
    });
    assert.equal(getDocument(fixture.db, id)?.status, 'success');
    assert.equal(originalExists(fixture.root, `documents/${stem}.pdf`), true);
    assert.deepEqual(reconcileMissingOriginals(fixture.db, fixture.root), {
      marked: 0,
      deferred: 0
    });
  } finally {
    cleanup(fixture);
  }
});

test('reconciliation is idempotent and removes abandoned .part files', () => {
  const fixture = tempFixture();
  try {
    const { id, stem } = addDocument(fixture, 'repeat.pdf', 'l');
    const row = getDocument(fixture.db, id)!;
    quarantineOriginal(fixture.root, id, row.file_path, row.content_hash);
    const partPath = path.join(fixture.dirs.trashDir, `${id}_abandoned.bin.part`);
    fs.writeFileSync(partPath, 'incomplete');

    assert.deepEqual(reconcileTrash(fixture.db, fixture.root), {
      restored: 1,
      purged: 0,
      kept: 0,
      partials: 1
    });
    assert.equal(fs.existsSync(partPath), false);
    assert.equal(originalExists(fixture.root, `documents/${stem}.pdf`), true);

    assert.deepEqual(reconcileTrash(fixture.db, fixture.root), {
      restored: 0,
      purged: 0,
      kept: 0,
      partials: 0
    });
    assert.deepEqual(reconcileMissingOriginals(fixture.db, fixture.root), {
      marked: 0,
      deferred: 0
    });
  } finally {
    cleanup(fixture);
  }
});

test('superseded originals are retained and only failed when truly missing', () => {
  const fixture = tempFixture();
  try {
    const older = addDocument(fixture, 'versioned.pdf', 'm');
    const newer = addDocument(fixture, 'versioned.pdf', 'n');
    supersedeOlderVersions(fixture.db, 'versioned.pdf', newer.id);
    assert.equal(getDocument(fixture.db, older.id)?.status, 'superseded');

    assert.deepEqual(reconcileMissingOriginals(fixture.db, fixture.root), {
      marked: 0,
      deferred: 0
    });
    assert.equal(getDocument(fixture.db, older.id)?.status, 'superseded');

    fs.rmSync(path.join(fixture.dirs.documentsDir, `${older.stem}.pdf`));
    assert.deepEqual(reconcileMissingOriginals(fixture.db, fixture.root), {
      marked: 1,
      deferred: 0
    });
    assert.equal(getDocument(fixture.db, older.id)?.status, 'failed');
    assert.equal(getDocument(fixture.db, older.id)?.error_message, MISSING_ORIGINAL_MESSAGE);

    // A legitimately purged superseded row is simply not present to scan.
    deleteDocument(fixture.db, older.id);
    assert.deepEqual(reconcileMissingOriginals(fixture.db, fixture.root), {
      marked: 0,
      deferred: 0
    });
  } finally {
    cleanup(fixture);
  }
});
