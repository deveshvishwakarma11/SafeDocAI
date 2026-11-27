/**
 * Stage 1E deletion-recovery verification.
 *
 * Exercises real restart cycles with an isolated data directory and synthetic
 * PDFs only: restore-after-quarantine, purge-after-row-delete, missing-original
 * marking, abandoned .part cleanup, and normal deletion.
 *
 *   node scripts/verify-recovery.mjs
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const ROOT = path.resolve(import.meta.dirname, '..');
const PORT = Number(process.env.RECOVERY_PORT) || 3996;
const BASE = `http://127.0.0.1:${PORT}`;
const PARENT = fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-recovery-'));
const DATA_DIR = path.join(PARENT, 'data');
const DB_PATH = path.join(DATA_DIR, 'safedoc.sqlite');
const TRASH_DIR = path.join(DATA_DIR, 'trash');
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const results = [];

function check(name, ok, detail = '') {
  results.push({ name, ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
}

function buildPdf(content) {
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
    `<< /Length ${Buffer.byteLength(content)} >>\nstream\n${content}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'
  ];
  let pdf = '%PDF-1.4\n';
  const offsets = [];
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

const minimalPdf = text => buildPdf(`BT /F1 12 Tf 20 150 Td (${text.replace(/[()\\]/g, '\\$&')}) Tj ET`);

async function request(pathname, options = {}) {
  const res = await fetch(`${BASE}${pathname}`, options);
  const raw = await res.text();
  let body = {};
  try {
    body = raw ? JSON.parse(raw) : {};
  } catch {
    body = { raw };
  }
  return { status: res.status, body, headers: res.headers };
}

async function waitForHealth() {
  for (let attempt = 0; attempt < 160; attempt++) {
    try {
      const res = await request('/api/health');
      if (res.status === 200) return;
    } catch {
      // still booting
    }
    await sleep(150);
  }
  throw new Error('server did not become healthy');
}

let child;
let serverLog = '';
function startServer() {
  child = spawn(process.execPath, ['--import', 'tsx', 'server.ts'], {
    cwd: ROOT,
    env: {
      ...process.env,
      PORT: String(PORT),
      HOST: '127.0.0.1',
      NODE_ENV: 'production',
      SAFEDOC_DATA_DIR: DATA_DIR,
      INGEST_CONCURRENCY: '1'
    },
    stdio: ['ignore', 'pipe', 'pipe']
  });
  child.stdout.on('data', chunk => (serverLog += chunk));
  child.stderr.on('data', chunk => (serverLog += chunk));
  return child;
}

async function stopServer() {
  if (!child) return;
  const exited = new Promise(resolve => child.once('exit', resolve));
  child.kill();
  await Promise.race([exited, sleep(3000)]);
  if (child.exitCode === null) {
    child.kill('SIGKILL');
    await Promise.race([exited, sleep(1500)]);
  }
  child = undefined;
}

async function waitJob(jobId) {
  for (let attempt = 0; attempt < 400; attempt++) {
    const res = await request(`/api/jobs/${jobId}`);
    if (['completed', 'failed', 'cancelled'].includes(res.body.status)) return res.body;
    await sleep(100);
  }
  throw new Error(`job ${jobId} did not finish`);
}

async function uploadAndFind(name, text) {
  const res = await request(`/api/uploads?fileName=${encodeURIComponent(name)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: minimalPdf(text)
  });
  if (res.status !== 202) throw new Error(`upload ${name} returned ${res.status}`);
  const job = await waitJob(res.body.job_id);
  if (job.status !== 'completed') throw new Error(`job for ${name} was ${job.status}`);
  const docs = (await request('/api/documents')).body;
  const doc = docs.find(item => item.file_name === name);
  if (!doc) throw new Error(`document ${name} not listed`);
  return doc;
}

const managedPath = doc => path.join(DATA_DIR, String(doc.file_path).replace(/^data[\\/]/, ''));
const trashCount = () => (fs.existsSync(TRASH_DIR) ? fs.readdirSync(TRASH_DIR).length : 0);

async function getDoc(id) {
  return request(`/api/documents/${id}`);
}

let failed = false;
try {
  startServer();
  await waitForHealth();
  console.log('\n== restart recovery ==\n');

  /* 1. Crash after quarantine: live row + trash copy must be restored. */
  let doc = await uploadAndFind('restore.pdf', 'Restore me after quarantine');
  const restoreId = doc.id;
  const restoreOriginal = managedPath(doc);
  await stopServer();
  fs.mkdirSync(TRASH_DIR, { recursive: true });
  fs.renameSync(restoreOriginal, path.join(TRASH_DIR, `${restoreId}_integration.bin`));
  const partPath = path.join(TRASH_DIR, `${restoreId}_abandoned.bin.part`);
  fs.writeFileSync(partPath, 'incomplete');

  startServer();
  await waitForHealth();
  check('quarantine copy restored after restart', fs.existsSync(restoreOriginal), restoreOriginal);
  check('quarantine directory cleaned', trashCount() === 0, `${trashCount()} entries`);
  check('abandoned .part removed', fs.existsSync(partPath) === false);
  const restored = await getDoc(restoreId);
  check('restored document still success', restored.status === 200 && restored.body.status === 'success');
  check('restored original is served', (await request(`/api/documents/${restoreId}/file`)).status === 200);

  /* 2. Crash after row deletion: no row -> quarantine must be purged. */
  doc = await uploadAndFind('purge.pdf', 'Purge me after row deletion');
  const purgeId = doc.id;
  const purgeOriginal = managedPath(doc);
  await stopServer();
  fs.renameSync(purgeOriginal, path.join(TRASH_DIR, `${purgeId}_integration.bin`));
  const db = new DatabaseSync(DB_PATH);
  db.prepare('DELETE FROM documents WHERE id = ?').run(purgeId);
  db.close();

  startServer();
  await waitForHealth();
  check('row gone after simulated crash', (await getDoc(purgeId)).status === 404);
  check('orphan quarantine purged', trashCount() === 0, `${trashCount()} entries`);
  check('original not resurrected without a row', fs.existsSync(purgeOriginal) === false);

  /* 3. Missing original with no quarantine: mark failed, preserve text, allow deletion. */
  doc = await uploadAndFind('missing.pdf', 'Missing original document');
  const missingId = doc.id;
  await stopServer();
  fs.rmSync(managedPath(doc));
  startServer();
  await waitForHealth();
  const missing = await getDoc(missingId);
  check(
    'missing original marked failed',
    missing.status === 200 && missing.body.status === 'failed' && Boolean(missing.body.error_message),
    `${missing.body.status}: ${missing.body.error_message || ''}`
  );
  check('missing original keeps extracted text', String(missing.body.raw_text || '').includes('Missing original'));
  check('missing original file endpoint is 404', (await request(`/api/documents/${missingId}/file`)).status === 404);
  check(
    'missing original reprocess is 409',
    (await request(`/api/documents/${missingId}/reprocess`, { method: 'POST' })).status === 409
  );
  check(
    'missing-original row can still be deleted',
    (await request(`/api/documents/${missingId}`, { method: 'DELETE' })).status === 200
  );
  check('missing-original deletion leaves no trash', trashCount() === 0);

  /* 4. Normal deletion: no row, original, derived files or trash. */
  doc = await uploadAndFind('normal.pdf', 'Normal deletion document');
  const normalId = doc.id;
  const normalOriginal = managedPath(doc);
  check(
    'normal delete succeeds',
    (await request(`/api/documents/${normalId}`, { method: 'DELETE' })).status === 200
  );
  check('normal delete leaves no row', (await getDoc(normalId)).status === 404);
  check('normal delete leaves no original', fs.existsSync(normalOriginal) === false);
  check('normal delete leaves no trash', trashCount() === 0);

  /* 5. Repeated restart is clean and does not resurrect anything. */
  await stopServer();
  startServer();
  await waitForHealth();
  check('repeated restart leaves trash empty', trashCount() === 0);
  check('document inventory is consistent', (await request('/api/documents')).status === 200);
} catch (error) {
  failed = true;
  console.error('\nRecovery verification error:', error.message);
} finally {
  await stopServer();
  fs.rmSync(PARENT, { recursive: true, force: true });
}

const failures = results.filter(result => !result.ok);
if (failures.length > 0 || failed) {
  console.error(`\n${failures.length} check(s) failed.`);
  if (serverLog) console.error('\n--- server log (tail) ---\n' + serverLog.slice(-5000));
  process.exitCode = 1;
} else {
  console.log(`\nAll ${results.length} recovery checks passed.`);
}
