/**
 * SafeDocAI offline proof (Roadmap M1).
 *
 *   npm run verify:offline
 *
 * Boots the real server on a spare loopback port with an isolated data directory,
 * the network guard preloaded, and synthetic documents only, then walks the whole
 * product workflow. Every non-loopback attempt is blocked by the guard, recorded,
 * and fails this run.
 *
 * Two runs: OLLAMA_SYNTHESIS=0 (no model), and a fake Ollama answering /api/tags
 * and /api/generate on loopback (loopback is allowed by design).
 *
 * What this does NOT prove: it runs inside Node under Windows/macOS/Linux — it says
 * nothing about Ollama's own daemon, the browser, `npm install`, or model downloads.
 * See docs/OFFLINE_PROOF.md.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const ROOT = path.resolve(import.meta.dirname, '..');
const GUARD_URL = pathToFileURL(path.join(ROOT, 'scripts', 'lib', 'net-guard.mjs')).href;
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/* ------------------------------------------------------------------ */
/* Synthetic documents                                                 */
/* ------------------------------------------------------------------ */

function buildPdf(objects) {
  const parts = [Buffer.from('%PDF-1.4\n', 'latin1')];
  const offsets = [];
  let size = parts[0].length;
  objects.forEach((body, index) => {
    const chunk = Buffer.concat([
      Buffer.from(`${index + 1} 0 obj\n`, 'latin1'),
      Buffer.isBuffer(body) ? body : Buffer.from(body, 'latin1'),
      Buffer.from('\nendobj\n', 'latin1')
    ]);
    offsets.push(size);
    parts.push(chunk);
    size += chunk.length;
  });
  const xrefStart = size;
  let xref = `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const offset of offsets) xref += `${String(offset).padStart(10, '0')} 00000 n \n`;
  xref += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`;
  parts.push(Buffer.from(xref, 'latin1'));
  return Buffer.concat(parts);
}

/** Text-layer PDF (what a digital statement/result sheet looks like). */
function textPdf(lines) {
  const escape = text => text.replace(/[()\\]/g, '\\$&');
  const body = lines.map((line, index) => `${index === 0 ? '' : 'T* '}(${escape(line)}) Tj`).join(' ');
  const content = `BT /F1 12 Tf 14 TL 40 780 Td ${body} ET`;
  return buildPdf([
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
    `<< /Length ${Buffer.byteLength(content)} >>\nstream\n${content}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'
  ]);
}

/** Scanned-style PDF: no text layer, one JPEG per page (forces the OCR path). */
function scannedPdf(pages) {
  const kids = pages.map((_, index) => `${3 + index} 0 R`).join(' ');
  const objects = ['<< /Type /Catalog /Pages 2 0 R >>', `<< /Type /Pages /Kids [${kids}] /Count ${pages.length} >>`];
  const imageStart = 3 + pages.length;
  const contentStart = imageStart + pages.length;
  pages.forEach((page, index) => {
    objects.push(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] ` +
        `/Resources << /XObject << /Im0 ${imageStart + index} 0 R >> >> /Contents ${contentStart + index} 0 R >>`
    );
  });
  pages.forEach((page, index) => {
    objects.push(
      Buffer.concat([
        Buffer.from(
          `<< /Type /XObject /Subtype /Image /Width ${page.width} /Height ${page.height} ` +
            `/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${page.jpg.length} >>\nstream\n`,
          'latin1'
        ),
        page.jpg,
        Buffer.from('\nendstream', 'latin1')
      ])
    );
    const content = 'q 612 0 0 792 0 0 cm /Im0 Do Q';
    objects.push(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`);
  });
  return buildPdf(objects);
}

const RESULT_SHEET = (roll, name, sgpa) =>
  textPdf([
    'DEMO INSTITUTE OF TECHNOLOGY, CITYVILLE',
    `RollNo : ${roll}`,
    `Name : ${name}`,
    "Father's Name : RAMESH KUMAR",
    'Session : 2025-26(REGULAR) Semesters : 3',
    'Semester : 3\tEven/Odd : Odd',
    'Total Subjects : 2\tTheory Subjects : 1',
    'Result Status : PCP\tSGPA : ' + sgpa,
    'Code\tName\tType\tInternal External Back Paper Grade',
    'BCS301 Data Structure\tTheory\t20\t41\t--\tB',
    'BCS351 Data Structure Lab\tPractical\t32\t45\t--\tB+'
  ]);

const BILL = textPdf([
  'SAFEDOC OFFLINE PROOF UTILITY BILL',
  'Consumer Name: Asha Verma',
  'Consumer Number: 100200300400',
  'Billing Period: March 2026',
  'Total Amount: Rs 1,250.00',
  'Due Date: 15/04/2026'
]);

/** Text rendered to PNG/JPEG so the OCR path has real pixels to read. */
async function makeTextImage(text, { width = 1100, height = 320 } = {}) {
  const sharp = (await import('sharp')).default;
  const svg = Buffer.from(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">` +
      `<rect width="100%" height="100%" fill="white"/>` +
      `<text x="40" y="90" font-family="Arial, Helvetica, sans-serif" font-size="54" fill="black">${text[0]}</text>` +
      (text[1] ? `<text x="40" y="180" font-family="Arial, Helvetica, sans-serif" font-size="54" fill="black">${text[1]}</text>` : '') +
      (text[2] ? `<text x="40" y="270" font-family="Arial, Helvetica, sans-serif" font-size="54" fill="black">${text[2]}</text>` : '') +
      `</svg>`
  );
  return sharp(svg).png().toBuffer();
}

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

async function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      server.close(() => resolve(port));
    });
  });
}

function request({ port, method = 'GET', path: requestPath = '/', headers = {}, body } = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request(
      { host: '127.0.0.1', port, method, path: requestPath, headers, timeout: 120_000 },
      res => {
        const chunks = [];
        res.on('data', chunk => chunks.push(chunk));
        res.on('end', () =>
          resolve({ status: res.statusCode ?? 0, headers: res.headers, body: Buffer.concat(chunks) })
        );
      }
    );
    req.on('timeout', () => req.destroy(new Error('request timeout')));
    req.on('error', reject);
    if (body) req.write(body);
    req.end();
  });
}

function readLog(file) {
  if (!fs.existsSync(file)) return [];
  return fs
    .readFileSync(file, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(line => {
      try {
        return JSON.parse(line);
      } catch {
        return { unparsed: line };
      }
    });
}

/* ------------------------------------------------------------------ */
/* Canary: the guard must catch a real outbound attempt                */
/* ------------------------------------------------------------------ */

function runCanary(logFile) {
  const script = `
import net from 'node:net';
import dns from 'node:dns';
const connect = await new Promise(resolve => {
  const socket = net.connect({ host: '93.184.216.34', port: 80 });
  socket.once('connect', () => { socket.destroy(); resolve('CONNECTED'); });
  socket.once('error', error => { socket.destroy(); resolve(error.code || error.message); });
});
const lookup = await new Promise(resolve => dns.lookup('example.com', error => resolve(error ? error.code || error.message : 'RESOLVED')));
console.log(JSON.stringify({ connect, lookup }));
`;
  return new Promise(resolve => {
    const child = spawn(process.execPath, ['--import', GUARD_URL, '--input-type=module', '-e', script], {
      cwd: ROOT,
      env: { ...process.env, SAFEDOC_NET_LOG: logFile },
      stdio: ['ignore', 'pipe', 'pipe']
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', chunk => (stdout += chunk));
    child.stderr.on('data', chunk => (stderr += chunk));
    child.on('close', status => {
      let outcome = {};
      try {
        outcome = JSON.parse(stdout.trim().split('\n').pop() || '{}');
      } catch {
        outcome = { parse_error: stdout.trim() };
      }
      resolve({ status, outcome, stderr: stderr.trim().slice(0, 500) });
    });
  });
}

/* ------------------------------------------------------------------ */
/* Fake Ollama on loopback                                             */
/* ------------------------------------------------------------------ */

function startFakeOllama() {
  return new Promise(resolve => {
    const server = http.createServer((req, res) => {
      const chunks = [];
      req.on('data', chunk => chunks.push(chunk));
      req.on('end', () => {
        if (req.url === '/api/tags') {
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ models: [{ name: 'qwen2.5:3b' }] }));
          return;
        }
        if (req.url === '/api/generate') {
          // A model that answers from the supplied context: the server's grounding
          // check only shows an answer whose identifiers/amounts appear in the text.
          Buffer.concat(chunks);
          res.setHeader('Content-Type', 'application/json');
          res.end(
            JSON.stringify({
              model: 'qwen2.5:3b',
              response: 'The total amount payable is Rs 1,250.00.',
              done: true
            })
          );
          return;
        }
        res.statusCode = 404;
        res.end('{}');
      });
    });
    server.listen(0, '127.0.0.1', () => resolve({ server, url: `http://127.0.0.1:${server.address().port}` }));
  });
}

/* ------------------------------------------------------------------ */
/* The workflow walked against one running server                      */
/* ------------------------------------------------------------------ */

async function walkWorkflow(port, steps, assets) {
  const check = (name, ok, detail = '') => {
    steps.push({ name, ok: Boolean(ok), detail });
    console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
    return Boolean(ok);
  };

  const upload = async (fileName, bytes) => {
    const res = await request({
      port,
      method: 'POST',
      path: `/api/uploads?fileName=${encodeURIComponent(fileName)}`,
      headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': bytes.length },
      body: bytes
    });
    const body = JSON.parse(res.body.toString('utf8') || '{}');
    return { status: res.status, body };
  };

  async function waitJob(jobId) {
    const stages = new Set();
    for (let attempt = 0; attempt < 1200; attempt++) {
      const res = await request({ port, path: `/api/jobs/${jobId}` });
      const job = JSON.parse(res.body.toString('utf8') || '{}');
      if (job.stage) stages.add(job.stage);
      if (['completed', 'failed', 'cancelled'].includes(job.status)) {
        stages.add(job.status);
        return { ...job, stages: [...stages] };
      }
      await sleep(100);
    }
    throw new Error(`job ${jobId} did not finish`);
  }

  const listDocs = async () => JSON.parse((await request({ port, path: '/api/documents' })).body.toString('utf8') || '[]');
  const findDoc = async name => (await listDocs()).filter(doc => doc.file_name === name).sort((a, b) => b.id - a.id)[0];
  const ask = async query => {
    const res = await request({
      port,
      method: 'POST',
      path: '/api/ask-query',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query })
    });
    return { status: res.status, body: JSON.parse(res.body.toString('utf8') || '{}') };
  };

  /* health */
  const health = JSON.parse((await request({ port, path: '/api/health' })).body.toString('utf8'));
  check('health responds with a schema version', health.status === 'ok' && Number(health.db_schema_version) > 0, `schema ${health.db_schema_version}`);

  /* app shell + every referenced asset is local */
  const shell = await request({ port, path: '/' });
  const html = shell.body.toString('utf8');
  check('app shell is served', shell.status === 200 && html.includes('<div id="root"'), `HTTP ${shell.status}`);

  const assetUrls = [...html.matchAll(/(?:src|href)="([^"]+)"/g)]
    .map(match => match[1])
    .filter(url => !url.startsWith('data:') && !url.startsWith('#'));
  const external = assetUrls.filter(url => /^(?:https?:)?\/\//i.test(url) && !/^https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\])[:/]/i.test(url));
  check('no external asset URL in the app shell', external.length === 0, external.join(', '));
  assets.shell_urls = assetUrls;

  const broken = [];
  for (const url of assetUrls) {
    if (/^(?:https?:)?\/\//i.test(url)) continue;
    const res = await request({ port, path: url.startsWith('/') ? url : `/${url}` });
    if (res.status >= 400) broken.push(`${url} (HTTP ${res.status})`);
  }
  check('every locally referenced asset loads', broken.length === 0, broken.join(', '));

  /* uploads */
  const bill = await upload('offline-proof-bill.pdf', BILL);
  check('text PDF upload accepted', bill.status === 202, `HTTP ${bill.status}`);
  const billJob = await waitJob(bill.body.job_id);
  check('text PDF ingested', billJob.status === 'completed', billJob.error_message || '');
  // Fast jobs can finish between polls, so any real pipeline stage proves it ran there.
  check(
    'text PDF went through the extraction pipeline',
    billJob.stages.some(stage => ['extracting', 'understanding', 'indexing'].includes(stage)),
    billJob.stages.join(' -> ')
  );

  const sheetA = await upload('offline-proof-result-a.pdf', RESULT_SHEET('2501234500011', 'ASHA RANI', '7.12'));
  const sheetAJob = await waitJob(sheetA.body.job_id);
  check('result sheet A ingested', sheetAJob.status === 'completed', sheetAJob.error_message || '');

  const sheetB = await upload('offline-proof-result-b.pdf', RESULT_SHEET('2501234500022', 'BINA KUMAR', '8.11'));
  const sheetBJob = await waitJob(sheetB.body.job_id);
  check('result sheet B ingested', sheetBJob.status === 'completed', sheetBJob.error_message || '');

  /* OCR: a PNG with text, then a two-page scanned-style PDF (no text layer) */
  let ocrPngDone = false;
  let scannedDone = false;
  let sharpError = '';
  try {
    const png = await makeTextImage(['SAFEDOC OFFLINE PROOF', 'POLICY NUMBER 998877665544', 'HOLDER ASHA VERMA']);
    const pngUpload = await upload('offline-proof-scan.png', png);
    const pngJob = await waitJob(pngUpload.body.job_id);
    ocrPngDone = pngJob.status === 'completed';
    check('PNG text image ingested through OCR', ocrPngDone, pngJob.error_message || pngJob.stages.join(' -> '));
    check('PNG job reported the ocr stage', pngJob.stages.includes('ocr'), pngJob.stages.join(' -> '));

    const pages = [await makeTextImage(['SAFEDOC OFFLINE PROOF', 'SCANNED PAGE ONE']), await makeTextImage(['SCANNED PAGE TWO', 'REFERENCE LINE 7788'])];
    const sharp = (await import('sharp')).default;
    const jpegs = [];
    for (const page of pages) {
      const meta = await sharp(page).metadata();
      jpegs.push({ jpg: await sharp(page).jpeg({ quality: 92 }).toBuffer(), width: meta.width, height: meta.height });
    }
    const scanned = await upload('offline-proof-scanned.pdf', scannedPdf(jpegs));
    const scannedJob = await waitJob(scanned.body.job_id);
    scannedDone = scannedJob.status === 'completed';
    check('multi-page scanned PDF ingested through OCR', scannedDone, scannedJob.error_message || scannedJob.stages.join(' -> '));
    check('scanned PDF reported the ocr stage', scannedJob.stages.includes('ocr'), scannedJob.stages.join(' -> '));
  } catch (error) {
    sharpError = error.message;
    check('image generation for the OCR path is available', false, sharpError);
  }

  /* questions */
  const amount = await ask('how much is the total amount payable');
  check(
    'exact question is answered from the document',
    amount.status === 200 && /1[,.]?250/.test(amount.body.answer || ''),
    (amount.body.answer || '').replace(/\s+/g, ' ').slice(0, 120)
  );

  const consumer = await ask('what is the consumer number');
  check(
    'identifier question returns the stored identifier',
    consumer.status === 200 && /100200300400/.test(consumer.body.answer || ''),
    (consumer.body.answer || '').replace(/\s+/g, ' ').slice(0, 120)
  );

  const sgpa = await ask('Semester 3 ka SGPA?');
  check(
    'structured question reads the semester section',
    sgpa.status === 200 && /7\.12/.test(sgpa.body.answer || ''),
    (sgpa.body.answer || '').replace(/\s+/g, ' ').slice(0, 120)
  );

  const cross = await ask('what is the roll number');
  const crossAnswer = (cross.body.answer || '').replace(/\s+/g, ' ');
  const crossHits = ['2501234500011', '2501234500022'].filter(value => crossAnswer.includes(value));
  check(
    'cross-document question returns a stored roll number with its source',
    cross.status === 200 && crossHits.length >= 1 && /offline-proof-result/i.test(crossAnswer),
    `${crossHits.length} value(s): ${crossAnswer.slice(0, 140)}`
  );

  const unrelated = await ask('who is the prime minister of india');
  const unrelatedAnswer = (unrelated.body.answer || '').replace(/\s+/g, ' ');
  check(
    'unrelated question gets an honest no-answer, not a guess',
    unrelated.status === 200 &&
      (unrelated.body.is_insufficient_evidence === true ||
        /out_of_scope|not_found|no_evidence/.test(unrelated.body.intent || '') ||
        /not|no |unable|couldn/i.test(unrelatedAnswer)),
    `intent=${unrelated.body.intent || '?'} answer=${unrelatedAnswer.slice(0, 100)}`
  );

  /* stored original */
  const scannedDoc = await findDoc('offline-proof-scanned.pdf');
  if (scannedDoc) {
    const file = await request({ port, path: `/api/documents/${scannedDoc.id}/file` });
    check('the stored original can be opened', file.status === 200 && file.body.length > 0, `${file.body.length} bytes`);
  } else {
    check('the stored original can be opened', false, 'scanned document missing from the list');
  }

  /* reprocess */
  const billDoc = await findDoc('offline-proof-bill.pdf');
  if (billDoc) {
    const reprocess = await request({ port, method: 'POST', path: `/api/documents/${billDoc.id}/reprocess` });
    const body = JSON.parse(reprocess.body.toString('utf8') || '{}');
    const job = await waitJob(body.job_id);
    check('reprocessing a stored document succeeds', reprocess.status === 200 && job.status === 'completed', job.error_message || '');
  } else {
    check('reprocessing a stored document succeeds', false, 'bill missing from the list');
  }

  /* delete */
  const target = await findDoc('offline-proof-result-b.pdf');
  if (target) {
    const removed = await request({ port, method: 'DELETE', path: `/api/documents/${target.id}` });
    const body = JSON.parse(removed.body.toString('utf8') || '{}');
    const after = await request({ port, path: `/api/documents/${target.id}` });
    check('deleting a document removes it', removed.status === 200 && body.success === true && after.status === 404, `HTTP ${removed.status}, then ${after.status}`);
  } else {
    check('deleting a document removes it', false, 'result sheet B missing from the list');
  }

  const remaining = await listDocs();
  check('the library reflects uploads and the delete', remaining.filter(doc => doc.status === 'success').length >= 3, `${remaining.length} row(s)`);

  return { sharpError };
}

/* ------------------------------------------------------------------ */
/* One full run: fresh data dir, guarded server, workflow, log audit    */
/* ------------------------------------------------------------------ */

async function runScenario({ label, synthesis, ollama, guardLog }) {
  const dataParent = fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-offline-'));
  const dataDir = path.join(dataParent, 'data');
  const port = await freePort();
  const production = fs.existsSync(path.join(ROOT, 'dist', 'index.html'));

  const env = {
    ...process.env,
    PORT: String(port),
    HOST: '127.0.0.1',
    SAFEDOC_DATA_DIR: dataDir,
    SAFEDOC_NET_LOG: guardLog,
    NODE_ENV: production ? 'production' : 'development',
    OLLAMA_SYNTHESIS: synthesis ? '1' : '0',
    OLLAMA_URL: ollama ? ollama.url : 'http://127.0.0.1:1',
    INGEST_CONCURRENCY: '1'
  };

  const server = spawn(
    process.execPath,
    ['--import', GUARD_URL, '--import', 'tsx', 'server.ts'],
    { cwd: ROOT, env, stdio: ['ignore', 'pipe', 'pipe'] }
  );
  let serverLog = '';
  server.stdout.on('data', chunk => (serverLog += chunk));
  server.stderr.on('data', chunk => (serverLog += chunk));

  const steps = [];
  const assets = {};
  try {
    let ready = false;
    for (let attempt = 0; attempt < 300; attempt++) {
      try {
        const res = await request({ port, path: '/api/health' });
        if (res.status === 200) {
          ready = true;
          break;
        }
      } catch {
        // still booting
      }
      await sleep(200);
    }
    if (!ready) {
      steps.push({ name: 'server boots on an isolated loopback port', ok: false, detail: serverLog.slice(-600) });
      console.log(`  FAIL  server boots — ${serverLog.slice(-400)}`);
      return { label, mode: production ? 'production' : 'development', synthesis, ollama: ollama ? 'fake-loopback' : 'absent', steps, blocked_attempts: [], assets };
    }
    steps.push({ name: 'server boots on an isolated loopback port', ok: true, detail: `port ${port}, ${dataDir}` });

    const health = JSON.parse((await request({ port, path: '/api/health' })).body.toString('utf8'));
    if (synthesis && ollama) {
      steps.push({ name: 'the fake loopback Ollama is reachable', ok: health.ollama_ready === true, detail: `model ${health.ollama_model}` });
    }

    const workflow = await walkWorkflow(port, steps, assets);
    if (workflow.sharpError) assets.sharp_error = workflow.sharpError;
    assets.data_dir = dataDir;
  } catch (error) {
    steps.push({ name: 'workflow completed without an exception', ok: false, detail: error.message });
    console.log(`  FAIL  workflow threw — ${error.message}`);
  } finally {
    server.kill();
    await sleep(300);
    try {
      fs.rmSync(dataParent, { recursive: true, force: true });
    } catch {
      // Windows can keep a handle briefly; the temp dir is disposable.
    }
  }

  const blocked = readLog(guardLog).filter(entry => entry && entry.api);
  return {
    label,
    mode: production ? 'production' : 'development',
    synthesis,
    ollama: ollama ? 'fake-loopback' : 'absent',
    steps,
    blocked_attempts: blocked,
    assets
  };
}

/* ------------------------------------------------------------------ */
/* Main                                                               */
/* ------------------------------------------------------------------ */

const workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-offline-proof-'));
const canaryLog = path.join(workDir, 'canary-net.log');
const guardLog = path.join(workDir, 'server-net.log');

console.log('SafeDocAI offline proof\n');

const canary = await runCanary(canaryLog);
const canaryEntries = readLog(canaryLog);
const canaryCaught =
  canary.status === 0 &&
  canary.outcome.connect === 'ENETUNREACH' &&
  canary.outcome.lookup === 'ENETUNREACH' &&
  canaryEntries.some(entry => entry.api === 'net.Socket.connect') &&
  canaryEntries.some(entry => entry.api === 'dns.lookup');

console.log(`canary: connect=${canary.outcome.connect} dns=${canary.outcome.lookup} records=${canaryEntries.length}`);
if (!canaryCaught) {
  console.error('\nABORT: the network guard did not catch the canary, so this run proves nothing.');
  if (canary.stderr) console.error(canary.stderr);
  process.exit(1);
}
console.log('canary blocked and recorded: guard is live\n');

const fakeOllama = await startFakeOllama();
const runs = [];
try {
  console.log('== run 1: no local model (OLLAMA_SYNTHESIS=0) ==');
  runs.push(await runScenario({ label: 'no-model', synthesis: false, ollama: null, guardLog }));
  console.log('\n== run 2: fake Ollama on loopback (OLLAMA_SYNTHESIS=1) ==');
  runs.push(await runScenario({ label: 'loopback-model', synthesis: true, ollama: fakeOllama, guardLog }));
} finally {
  fakeOllama.server.close();
}

const blockedAttempts = readLog(guardLog).filter(entry => entry && entry.api);
const failedSteps = runs.flatMap(run => run.steps.filter(step => !step.ok).map(step => `${run.label}: ${step.name}`));

const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
const report = {
  generated_at: new Date().toISOString(),
  environment: {
    platform: process.platform,
    release: os.release(),
    arch: process.arch,
    node: process.version,
    npm: process.env.npm_config_user_agent || null,
    packages: { ...pkg.dependencies, ...pkg.devDependencies, ...pkg.optionalDependencies }
  },
  guard: 'scripts/lib/net-guard.mjs (loopback only, ENETUNREACH otherwise)',
  canary: { passed: canaryCaught, outcome: canary.outcome, attempts: canaryEntries },
  runs,
  blocked_attempts: blockedAttempts,
  failed_steps: failedSteps,
  not_proven: [
    'It runs inside Node only: it does not exercise the browser build.',
    "It says nothing about Ollama's own daemon behaviour (the model run here is a fake loopback server).",
    'It does not cover npm install or downloading models/fonts/tessdata.',
    'Windows Firewall / netstat / Wireshark checks are manual; see docs/OFFLINE_PROOF.md.'
  ]
};

const reportsDir = path.join(ROOT, 'reports');
fs.mkdirSync(reportsDir, { recursive: true });
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const reportPath = path.join(reportsDir, `offline-proof-${stamp}.json`);
fs.writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`);

console.log('\n== summary ==');
for (const run of runs) {
  const passed = run.steps.filter(step => step.ok).length;
  console.log(`${run.label} (${run.mode}): ${passed}/${run.steps.length} steps passed`);
}
console.log(`non-loopback attempts: ${blockedAttempts.length}`);
for (const attempt of blockedAttempts) {
  console.log(`  BLOCKED ${attempt.thread}:${attempt.api} -> ${attempt.host}:${attempt.port}`);
}
if (failedSteps.length > 0) {
  console.log('failed steps:');
  for (const step of failedSteps) console.log(`  ${step}`);
}
console.log(`report: ${path.relative(ROOT, reportPath)}`);

try {
  fs.rmSync(workDir, { recursive: true, force: true });
} catch {
  // disposable temp dir
}

const ok = failedSteps.length === 0 && blockedAttempts.length === 0 && canaryCaught;
console.log(ok ? '\nOFFLINE PROOF PASSED' : '\nOFFLINE PROOF FAILED');
process.exit(ok ? 0 : 1);
