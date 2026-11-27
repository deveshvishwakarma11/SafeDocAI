/**
 * The offline guard must actually stop traffic, not just log it — from the main
 * thread AND from a worker thread (tesseract.js runs OCR in workers).
 *
 * A canary that is not caught means the guard is broken: this test then fails.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const ROOT = path.resolve(import.meta.dirname, '..');
const GUARD_URL = pathToFileURL(path.join(ROOT, 'scripts', 'lib', 'net-guard.mjs')).href;

const CANARY = `
import net from 'node:net';
import dns from 'node:dns';
import { Worker, isMainThread } from 'node:worker_threads';

async function tryConnect() {
  return new Promise(resolve => {
    const socket = net.connect({ host: '93.184.216.34', port: 80 });
    const done = outcome => { socket.destroy(); resolve(outcome); };
    socket.once('connect', () => done('CONNECTED'));
    socket.once('error', error => done(error.code || error.message));
  });
}

async function tryDns() {
  return new Promise(resolve => {
    dns.lookup('example.com', error => resolve(error ? error.code || error.message : 'RESOLVED'));
  });
}

const connect = await tryConnect();
const lookup = await tryDns();

if (!isMainThread) {
  console.log(JSON.stringify({ thread: 'worker', connect, lookup }));
} else {
  const workerSource = ${JSON.stringify('WORKER_SOURCE')};
  const worker = new Worker(workerSource, { eval: true });
  let workerOutput = '';
  await new Promise(resolve => {
    worker.on('message', message => { workerOutput = message; });
    worker.on('error', error => { workerOutput = JSON.stringify({ thread: 'worker', error: error.message }); resolve(); });
    worker.on('exit', resolve);
  });
  console.log(JSON.stringify({ thread: 'main', connect, lookup, worker: JSON.parse(workerOutput || '{}') }));
}
`;

const WORKER_SOURCE = `
import net from 'node:net';
import dns from 'node:dns';
import { parentPort } from 'node:worker_threads';

const connect = await new Promise(resolve => {
  const socket = net.connect({ host: '93.184.216.34', port: 80 });
  const done = outcome => { socket.destroy(); resolve(outcome); };
  socket.once('connect', () => done('CONNECTED'));
  socket.once('error', error => done(error.code || error.message));
});
const lookup = await new Promise(resolve => {
  dns.lookup('example.com', error => resolve(error ? error.code || error.message : 'RESOLVED'));
});
parentPort.postMessage(JSON.stringify({ thread: 'worker', connect, lookup }));
`;

function runCanary() {
  const logFile = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-net-guard-')), 'net.log');
  const script = CANARY.replace('"WORKER_SOURCE"', JSON.stringify(WORKER_SOURCE));
  const run = spawnSync(
    process.execPath,
    ['--import', GUARD_URL, '--input-type=module', '-e', script],
    {
      cwd: ROOT,
      env: { ...process.env, SAFEDOC_NET_LOG: logFile },
      encoding: 'utf8',
      timeout: 30_000
    }
  );
  const entries = fs.existsSync(logFile)
    ? fs.readFileSync(logFile, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line))
    : [];
  return { run, entries };
}

test('the guard blocks the canary from the main thread and a worker thread', () => {
  const { run, entries } = runCanary();
  assert.equal(run.status, 0, `canary process failed: ${run.stderr}`);

  const report = JSON.parse(run.stdout.trim().split('\n').pop() ?? '{}');
  assert.equal(report.connect, 'ENETUNREACH', `main-thread connect was not blocked: ${report.connect}`);
  assert.equal(report.lookup, 'ENETUNREACH', `main-thread DNS lookup was not blocked: ${report.lookup}`);
  assert.equal(report.worker.connect, 'ENETUNREACH', `worker connect was not blocked: ${report.worker.connect}`);
  assert.equal(report.worker.lookup, 'ENETUNREACH', `worker DNS lookup was not blocked: ${report.worker.lookup}`);

  const apis = entries.map(entry => `${entry.thread}:${entry.api}`);
  assert.ok(apis.includes('main:net.Socket.connect'), `missing main connect record: ${apis.join(', ')}`);
  assert.ok(apis.includes('main:dns.lookup'), `missing main DNS record: ${apis.join(', ')}`);
  assert.ok(apis.includes('worker:net.Socket.connect'), `missing worker connect record: ${apis.join(', ')}`);
  assert.ok(apis.includes('worker:dns.lookup'), `missing worker DNS record: ${apis.join(', ')}`);

  const connectEntry = entries.find(entry => entry.api === 'net.Socket.connect');
  assert.equal(connectEntry.host, '93.184.216.34');
  assert.equal(connectEntry.port, 80);
  assert.ok(connectEntry.time);
});

test('loopback stays reachable while the guard is loaded', async () => {
  const logFile = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'safedoc-net-guard-ok-')), 'net.log');
  const script = `
import net from 'node:net';
import http from 'node:http';
const server = http.createServer((req, res) => res.end('ok'));
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const { port } = server.address();
const body = await new Promise((resolve, reject) => {
  http.get({ host: '127.0.0.1', port, path: '/' }, res => {
    let data = '';
    res.on('data', chunk => { data += chunk; });
    res.on('end', () => resolve(data));
  }).on('error', reject);
});
server.close();
console.log(JSON.stringify({ body }));
`;
  const run = spawnSync(process.execPath, ['--import', GUARD_URL, '--input-type=module', '-e', script], {
    cwd: ROOT,
    env: { ...process.env, SAFEDOC_NET_LOG: logFile },
    encoding: 'utf8',
    timeout: 30_000
  });
  assert.equal(run.status, 0, run.stderr);
  assert.equal(JSON.parse(run.stdout.trim()).body, 'ok');
  assert.equal(fs.existsSync(logFile) ? fs.readFileSync(logFile, 'utf8').trim() : '', '');
});
