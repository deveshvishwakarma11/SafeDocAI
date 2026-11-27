/**
 * SQLite WAL measurement (Stage 1D, Phase E) — isolated temp database only.
 *
 * Answers one question: does the default auto-checkpoint keep the -wal file
 * bounded, or does the app need an explicit checkpoint? Prints the pragma, WAL
 * growth samples and the result of a passive checkpoint.
 *
 *   node scripts/measure-wal.mjs
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-wal-'));
const dbPath = path.join(root, 'wal.sqlite');
const db = new DatabaseSync(dbPath);

const walSize = () => {
  try {
    return fs.statSync(`${dbPath}-wal`).size;
  } catch {
    return 0;
  }
};

try {
  db.exec('PRAGMA journal_mode = WAL;');
  db.exec('PRAGMA synchronous = NORMAL;');

  const autoCheckpoint = db.prepare('PRAGMA wal_autocheckpoint').get();
  const pageSize = db.prepare('PRAGMA page_size').get();
  console.log('wal_autocheckpoint:', JSON.stringify(autoCheckpoint));
  console.log('page_size         :', JSON.stringify(pageSize));

  db.exec('CREATE TABLE payload (id INTEGER PRIMARY KEY, body TEXT NOT NULL);');
  const insert = db.prepare('INSERT INTO payload (body) VALUES (?)');
  const body = 'x'.repeat(4096);

  // 6 × 500 committed rows: each commit is a checkpoint opportunity.
  const samples = [];
  for (let batch = 1; batch <= 6; batch++) {
    db.exec('BEGIN;');
    for (let row = 0; row < 500; row++) insert.run(body);
    db.exec('COMMIT;');
    samples.push({ rows: batch * 500, wal_bytes: walSize() });
  }

  // One large transaction: no checkpoint can run mid-transaction, so the file
  // reaches a high-water mark. The test is whether it keeps growing afterwards.
  db.exec('BEGIN;');
  for (let row = 0; row < 4000; row++) insert.run(body);
  const beforeLargeCommit = walSize();
  db.exec('COMMIT;');
  const afterLargeCommit = walSize();

  const afterLargeSamples = [];
  for (let batch = 1; batch <= 2; batch++) {
    db.exec('BEGIN;');
    for (let row = 0; row < 500; row++) insert.run(body);
    db.exec('COMMIT;');
    afterLargeSamples.push({ rows: batch * 500, wal_bytes: walSize() });
  }

  const checkpoint = db.prepare('PRAGMA wal_checkpoint(PASSIVE);').get();
  const afterPassive = walSize();
  const truncate = db.prepare('PRAGMA wal_checkpoint(TRUNCATE);').get();
  const afterTruncate = walSize();

  console.log('\nWAL growth samples (rows -> -wal bytes):');
  for (const sample of samples) console.log(`  ${sample.rows} -> ${sample.wal_bytes}`);
  console.log(`  before large commit -> ${beforeLargeCommit}`);
  console.log(`  after large commit  -> ${afterLargeCommit}`);
  console.log('  after large commit + 500 rows ->', afterLargeSamples[0].wal_bytes);
  console.log('  after large commit + 1000 rows ->', afterLargeSamples[1].wal_bytes);
  console.log('\ncheckpoint(PASSIVE):', JSON.stringify(checkpoint));
  console.log('WAL after PASSIVE :', afterPassive);
  console.log('checkpoint(TRUNCATE):', JSON.stringify(truncate));
  console.log('WAL after TRUNCATE:', afterTruncate);

  const autoPages = Number(autoCheckpoint?.wal_autocheckpoint ?? 0);
  const normalPeak = Math.max(...samples.map(s => s.wal_bytes));
  const steadyStateGrew =
    afterLargeSamples.length > 0 && afterLargeSamples[afterLargeSamples.length - 1].wal_bytes > afterLargeCommit;
  const normalBounded = autoPages > 0 && normalPeak <= autoPages * 4096 * 1.5;
  console.log(
    `\nResult: automatic checkpointing ${autoPages > 0 ? `enabled (${autoPages} pages)` : 'OFF'}; ` +
      `normal-commit peak ${normalPeak} bytes (${normalBounded ? 'bounded' : 'NOT bounded'}); ` +
      `large-transaction high-water ${afterLargeCommit} bytes; ` +
      `steady-state ${steadyStateGrew ? 'still growing' : 'reused, not growing'}.`
  );
  console.log(
    normalBounded && !steadyStateGrew
      ? 'Conclusion: default auto-checkpointing works; no checkpoint code needed. Document backups only.'
      : 'Conclusion: WAL growth is not controlled by the default; review before adding checkpoint code.'
  );
} finally {
  db.close();
  fs.rmSync(root, { recursive: true, force: true });
}
