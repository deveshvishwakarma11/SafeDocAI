/**
 * SafeDocAI HTTP security verification (Stage 1D).
 *
 * Boots the real server on a spare loopback port with an isolated data directory
 * and synthetic PDFs only, then checks Host/Origin/Referer rejection, upload MIME,
 * file headers, API 404s, deletion coordination and error responses.
 *
 *   node scripts/verify-security.mjs
 *   NODE_ENV=production node scripts/verify-security.mjs
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const PORT = Number(process.env.SECURITY_PORT) || 3997;
const MODE = process.env.NODE_ENV === 'production' ? 'production' : 'development';
const DATA_PARENT = fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-security-'));
const DATA_DIR = path.join(DATA_PARENT, 'data');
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
  const escaped = text.replace(/[()\\]/g, '\\$&');
  return buildPdf(`BT /F1 12 Tf 20 150 Td (${escaped}) Tj ET`);
}

function request({ method = 'GET', path: requestPath = '/', headers = {}, body, setHost = true, timeout = 30_000 } = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      { host: '127.0.0.1', port: PORT, method, path: requestPath, headers, setHost, timeout },
      res => {
        const chunks = [];
        res.on('data', chunk => chunks.push(chunk));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks).toString('utf8')
          })
        );
      }
    );
    req.on('timeout', () => req.destroy(new Error('request timeout')));
    req.on('error', reject);
    if (body) req.write(body);
    req.end();
  });
}

const server = spawn(process.execPath, ['--import', 'tsx', 'server.ts'], {
  cwd: ROOT,
  env: {
    ...process.env,
    PORT: String(PORT),
    HOST: '127.0.0.1',
    NODE_ENV: MODE,
    SAFEDOC_DATA_DIR: DATA_DIR,
    INGEST_CONCURRENCY: '1'
  },
  stdio: ['ignore', 'pipe', 'pipe']
});
let serverLog = '';
server.stdout.on('data', chunk => (serverLog += chunk));
server.stderr.on('data', chunk => (serverLog += chunk));

async function waitForHealth() {
  for (let attempt = 0; attempt < 200; attempt++) {
    try {
      const res = await request({ path: '/api/health' });
      if (res.status === 200) return;
    } catch {
      // still booting
    }
    await sleep(150);
  }
  throw new Error('server did not become healthy');
}

async function upload(fileName, bytes) {
  const res = await request({
    method: 'POST',
    path: `/api/uploads?fileName=${encodeURIComponent(fileName)}`,
    headers: { 'Content-Type': 'application/octet-stream' },
    body: bytes
  });
  return { status: res.status, body: JSON.parse(res.body || '{}') };
}

async function waitJob(jobId) {
  for (let attempt = 0; attempt < 400; attempt++) {
    const res = await request({ path: `/api/jobs/${jobId}` });
    const job = JSON.parse(res.body || '{}');
    if (['completed', 'failed', 'cancelled'].includes(job.status)) return job;
    await sleep(100);
  }
  throw new Error(`job ${jobId} did not finish`);
}

async function findDocument(fileName) {
  const res = await request({ path: '/api/documents' });
  const docs = JSON.parse(res.body || '[]');
  return docs.filter(doc => doc.file_name === fileName).sort((a, b) => b.id - a.id)[0];
}

let failed = false;
try {
  await waitForHealth();
  console.log(`\n== ${MODE} mode, port ${PORT} ==\n`);

  /* Host validation */
  check('Host 127.0.0.1 accepted', (await request({ path: '/api/health' })).status === 200);
  check(
    'Host localhost accepted',
    (await request({ path: '/api/health', headers: { Host: `localhost:${PORT}` }, setHost: false })).status === 200
  );
  check(
    'Host [::1] accepted',
    (await request({ path: '/api/health', headers: { Host: `[::1]:${PORT}` }, setHost: false })).status === 200
  );
  for (const host of ['evil.example', `127.0.0.1.evil.example:${PORT}`, '192.168.1.10:3000', `127.0.0.1:99999`]) {
    const res = await request({ path: '/api/health', headers: { Host: host }, setHost: false });
    check(`Host ${host} rejected`, res.status === 403, `got ${res.status}`);
  }
  // Node's HTTP parser rejects HTTP/1.1 without Host before Express runs.
  const missingHost = await request({ path: '/api/health', setHost: false });
  check('missing Host rejected', [400, 403].includes(missingHost.status), `got ${missingHost.status}`);

  /* Origin / Referer on mutations */
  const origin = `http://127.0.0.1:${PORT}`;
  check(
    'same-origin rebuild accepted',
    (await request({ method: 'POST', path: '/api/index/rebuild', headers: { Origin: origin } })).status === 200
  );
  for (const bad of ['http://evil.example', 'null', origin.replace('http', 'https')]) {
    const res = await request({ method: 'POST', path: '/api/index/rebuild', headers: { Origin: bad } });
    check(`cross-origin ${bad} rejected`, res.status === 403, `got ${res.status}`);
  }
  check(
    'no Origin/Referer (local client) accepted',
    (await request({ method: 'POST', path: '/api/index/rebuild' })).status === 200
  );
  check(
    'Referer fallback accepted',
    (await request({ method: 'POST', path: '/api/index/rebuild', headers: { Referer: `${origin}/settings` } })).status === 200
  );
  check(
    'cross-origin Referer rejected',
    (await request({ method: 'POST', path: '/api/index/rebuild', headers: { Referer: 'http://evil.example/x' } })).status === 403
  );

  /* Upload MIME + coordination data */
  const plain = await request({
    method: 'POST',
    path: '/api/uploads?fileName=x.pdf',
    headers: { 'Content-Type': 'text/plain' },
    body: 'not a pdf'
  });
  check('text/plain upload rejected', plain.status === 415, `got ${plain.status}`);

  const seed = await upload('seed.pdf', minimalPdf('Stage 1D seed document 2026'));
  check('octet-stream upload accepted', seed.status === 202, `got ${seed.status}`);
  const seedJob = await waitJob(seed.body.job_id);
  check('seed job completed', seedJob.status === 'completed', seedJob.error_message || '');
  const seedDoc = await findDocument('seed.pdf');
  check('seed document listed', Boolean(seedDoc));

  /* Safe file-serving headers */
  if (seedDoc) {
    const file = await request({ path: `/api/documents/${seedDoc.id}/file` });
    check('original file served', file.status === 200, `got ${file.status}`);
    check('nosniff on original', file.headers['x-content-type-options'] === 'nosniff');
    check(
      'inline Content-Disposition on original',
      String(file.headers['content-disposition'] || '').startsWith('inline;'),
      String(file.headers['content-disposition'] || '')
    );
    check('X-Powered-By absent', file.headers['x-powered-by'] === undefined);
  }

  /* JSON 404 */
  const unknown = await request({ path: '/api/definitely-not-a-route' });
  check('unknown API is JSON 404', unknown.status === 404 && JSON.parse(unknown.body || '{}').error === 'Not found.');

  /* Deletion while a job for the same file is queued/running */
  const queued = await Promise.all([
    upload('seed.pdf', minimalPdf('version A 1')),
    upload('seed.pdf', minimalPdf('version B 2')),
    upload('seed.pdf', minimalPdf('version C 3')),
    upload('seed.pdf', minimalPdf('version D 4'))
  ]);
  check('race uploads queued', queued.every(res => res.status === 202));
  if (seedDoc) {
    const blocked = await request({ method: 'DELETE', path: `/api/documents/${seedDoc.id}` });
    check('delete during ingestion rejected', blocked.status === 409, `got ${blocked.status}`);
  }
  const bulkBlocked = await request({ method: 'DELETE', path: '/api/documents' });
  check('bulk delete during ingestion rejected', bulkBlocked.status === 409, `got ${bulkBlocked.status}`);

  for (const res of queued) {
    if (res.body.job_id) await request({ method: 'POST', path: `/api/jobs/${res.body.job_id}/cancel` });
  }
} catch (error) {
  failed = true;
  console.error('\nVerification error:', error.message);
} finally {
  server.kill();
  await sleep(500);
  if (server.exitCode === null) server.kill('SIGKILL');
  fs.rmSync(DATA_PARENT, { recursive: true, force: true });
}

const failures = results.filter(result => !result.ok);
if (failures.length > 0 || failed) {
  console.error(`\n${failures.length} check(s) failed.`);
  if (serverLog) console.error('\n--- server log ---\n' + serverLog.slice(-4000));
  process.exitCode = 1;
} else {
  console.log(`\nAll ${results.length} security checks passed (${MODE}).`);
}
