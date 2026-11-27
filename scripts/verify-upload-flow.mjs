/**
 * SafeDocAI upload-flow verification.
 *
 * Boots the server on a spare port with an isolated data directory, then measures
 * the acceptance criteria: 202 latency, one job at a time, stage sequence,
 * duplicate speed, 413 above MAX_UPLOAD_MB, /api/health during ingestion and
 * temp-file cleanup. Synthetic PDFs only — never your own documents.
 *
 *   node scripts/verify-upload-flow.mjs
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const PORT = Number(process.env.VERIFY_PORT) || 3999;
const BASE = `http://127.0.0.1:${PORT}`;
const DATA_DIR = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-verify-')), 'data');
const MAX_MB = 8;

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

function minimalPdf(text) {
  return buildPdf(`BT /F1 12 Tf 20 150 Td (${text}) Tj ET`);
}

/** A realistic multi-line document: one long text object is a pdfjs pathological case. */
function multilinePdf(lines, width) {
  let content = 'BT /F1 9 Tf 20 800 Td 12 TL\n';
  for (let i = 0; i < lines; i++) content += `(${('L' + i + ' ').padEnd(width, 'x')}) Tj T*\n`;
  return buildPdf(`${content}ET`);
}

function startServer() {
  const child = spawn(process.execPath, ['--import', 'tsx', 'server.ts'], {
    cwd: ROOT,
    env: {
      ...process.env,
      PORT: String(PORT),
      HOST: '127.0.0.1',
      NODE_ENV: 'production',
      SAFEDOC_DATA_DIR: DATA_DIR,
      MAX_UPLOAD_MB: String(MAX_MB),
      INGEST_CONCURRENCY: '1'
    },
    stdio: ['ignore', 'pipe', 'pipe']
  });
  if (process.env.VERBOSE) {
    child.stdout.on('data', d => process.stdout.write(`[server] ${d}`));
    child.stderr.on('data', d => process.stderr.write(`[server] ${d}`));
  }
  return child;
}

async function waitForHealth(timeoutMs = 40_000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    try {
      const res = await fetch(`${BASE}/api/health`);
      if (res.ok) return;
    } catch {
      // still booting
    }
    await sleep(200);
  }
  throw new Error('server did not become healthy');
}

async function upload(name, bytes) {
  const started = performance.now();
  const res = await fetch(`${BASE}/api/uploads?fileName=${encodeURIComponent(name)}`, {
    method: 'POST',
    headers: { 'content-type': 'application/octet-stream' },
    body: bytes
  });
  const body = await res.json().catch(() => ({}));
  return { status: res.status, body, ms: Math.round(performance.now() - started) };
}

async function waitJob(jobId) {
  const stages = [];
  for (let attempt = 0; attempt < 600; attempt++) {
    const job = await (await fetch(`${BASE}/api/jobs/${jobId}`)).json();
    const label = job.detail ? `${job.stage} (${job.detail})` : job.stage;
    if (stages[stages.length - 1] !== label) stages.push(label);
    if (job.status === 'completed' || job.status === 'failed' || job.status === 'cancelled') {
      return { job, stages };
    }
    await sleep(150);
  }
  throw new Error(`job ${jobId} did not finish`);
}

const server = startServer();
try {
  await waitForHealth();

  /* 1. 202 latency for three parallel uploads */
  const pdfA = minimalPdf('Ravi Kumar Roll No 2211001234567');
  const pdfB = minimalPdf('Priya Sharma Enrollment 2407510100099');
  const pdfC = minimalPdf('Amit Verma Aadhaar 1234 5678 9012');
  const uploads = await Promise.all([
    upload('a.pdf', pdfA),
    upload('b.pdf', pdfB),
    upload('c.pdf', pdfC)
  ]);

  check('POST /api/uploads answers 202', uploads.every(u => u.status === 202), uploads.map(u => u.status).join(','));
  check(
    '202 latency under 300 ms',
    uploads.every(u => u.ms < 300),
    uploads.map(u => `${u.ms} ms`).join(', ')
  );

  /* 2. concurrency: sample running jobs while the three jobs drain */
  let maxRunning = 0;
  let sampled = 0;
  const sampler = (async () => {
    for (let i = 0; i < 40; i++) {
      const jobs = await (await fetch(`${BASE}/api/jobs`)).json();
      maxRunning = Math.max(maxRunning, jobs.filter(j => j.status === 'running').length);
      sampled += 1;
      await sleep(25);
    }
  })();

  const finished = [];
  for (const entry of uploads) finished.push(await waitJob(entry.body.job_id));
  await sampler;

  check(
    'all three jobs completed',
    finished.every(f => f.job.status === 'completed'),
    finished.map(f => `${f.job.status}${f.job.error ? `: ${f.job.error}` : ''}`).join(' | ')
  );
  check('at most one ingestion runs at a time', maxRunning <= 1, `max ${maxRunning} (${sampled} samples)`);
  console.log(`      a.pdf stages: ${finished[0].stages.join(' -> ')}`);

  /* 3. duplicate */
  const duplicate = await upload('a.pdf', pdfA);
  check('duplicate returns 200 duplicate', duplicate.status === 200 && duplicate.body.status === 'duplicate', `HTTP ${duplicate.status}`);
  check('duplicate answered under 500 ms', duplicate.ms < 500, `${duplicate.ms} ms`);

  /* 4. oversized upload */
  let oversized = { status: 0, ms: 0 };
  try {
    oversized = await upload('too-big.pdf', Buffer.alloc((MAX_MB + 1) * 1024 * 1024, 0x41));
  } catch (error) {
    oversized = { status: 0, ms: 0, error: error.message };
  }
  check(`oversized upload returns 413 at MAX_UPLOAD_MB=${MAX_MB}`, oversized.status === 413, `HTTP ${oversized.status}`);

  /* 5. /api/health latency during a heavier ingestion */
  const heavy = multilinePdf(4000, 50);
  const heavyUpload = await upload('heavy.pdf', heavy);
  const latencies = [];
  for (;;) {
    const started = performance.now();
    await (await fetch(`${BASE}/api/health`)).json();
    latencies.push(performance.now() - started);
    const job = await (await fetch(`${BASE}/api/jobs/${heavyUpload.body.job_id}`)).json();
    if (job.status !== 'queued' && job.status !== 'running') {
      const stages = (await (await fetch(`${BASE}/api/jobs/${heavyUpload.body.job_id}`)).json()).stage;
      console.log(`      heavy.pdf final stage: ${stages}`);
      break;
    }
    await sleep(20);
  }
  latencies.sort((a, b) => a - b);
  const p95 = latencies[Math.min(latencies.length - 1, Math.floor(latencies.length * 0.95))];
  const worst = latencies[latencies.length - 1];
  check(
    '/api/health stays responsive during ingestion',
    // Baseline worst case was 0.4-0.7 s; the pipeline must not make that worse.
    // A single parse blocks the loop as one chunk, so one slow sample is expected.
    worst < 700,
    `p95 ${p95.toFixed(0)} ms, worst ${worst.toFixed(0)} ms, ${latencies.length} samples`
  );

  /* 6. temp files */
  const leftOver = fs.readdirSync(path.join(DATA_DIR, 'tmp')).filter(name => name.endsWith('.part'));
  check('no .part files left behind', leftOver.length === 0, leftOver.join(','));
} finally {
  server.kill();
  await sleep(300);
}

const failed = results.filter(r => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
console.log(`isolated data dir: ${DATA_DIR}`);
process.exit(failed.length > 0 ? 1 : 0);
