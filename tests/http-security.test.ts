import { test } from 'node:test';
import assert from 'node:assert/strict';
import express from 'express';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import {
  apiNotFound,
  asyncHandler,
  errorHandler,
  hostGuard,
  inlineContentDisposition,
  isLoopbackBindHost,
  isLoopbackHostHeader,
  originGuard,
  parseHostHeader,
  requireOctetStream,
  securityHeaders
} from '../server/http-security';

interface RawResponse {
  status: number;
  headers: http.IncomingHttpHeaders;
  body: string;
}

function rawRequest(
  port: number,
  options: {
    method?: string;
    path?: string;
    headers?: Record<string, string>;
    body?: string;
    setHost?: boolean;
  } = {}
): Promise<RawResponse> {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        method: options.method ?? 'GET',
        path: options.path ?? '/',
        headers: options.headers,
        setHost: options.setHost !== false
      },
      res => {
        const chunks: Buffer[] = [];
        res.on('data', chunk => chunks.push(Buffer.from(chunk)));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks).toString('utf8')
          })
        );
      }
    );
    req.on('error', reject);
    if (options.body) req.write(options.body);
    req.end();
  });
}

function makeApp(): express.Express {
  const app = express();
  app.disable('x-powered-by');
  app.use(securityHeaders);
  app.use(hostGuard);
  app.use(originGuard);
  app.use(express.json());
  app.get('/api/health', (_req, res) => res.json({ ok: true }));
  app.post('/api/mutate', (_req, res) => res.json({ ok: true }));
  app.get('/api/mutate', (_req, res) => res.json({ ok: true }));
  app.post('/api/uploads', requireOctetStream, (_req, res) => res.json({ ok: true }));
  app.get('/api/boom-sync', () => {
    throw new Error('sync secret C:\\private\\path');
  });
  app.get(
    '/api/boom-async',
    asyncHandler(async () => {
      throw new Error('async secret C:\\private\\path');
    })
  );
  app.use('/api', apiNotFound);
  app.use(errorHandler);
  return app;
}

async function listen(): Promise<{ port: number; close: () => Promise<void> }> {
  const app = makeApp();
  const server = app.listen(0, '127.0.0.1');
  await new Promise<void>((resolve, reject) => {
    server.once('listening', resolve);
    server.once('error', reject);
  });
  return {
    port: (server.address() as AddressInfo).port,
    close: () => new Promise<void>((resolve, reject) => server.close(err => (err ? reject(err) : resolve())))
  };
}

test('parseHostHeader accepts loopback hosts with valid optional ports', () => {
  assert.deepEqual(parseHostHeader('localhost:3000'), { hostname: 'localhost', port: 3000 });
  assert.deepEqual(parseHostHeader('127.0.0.1'), { hostname: '127.0.0.1' });
  assert.deepEqual(parseHostHeader('[::1]:8080'), { hostname: '::1', port: 8080 });
  // Bare IPv6 is not a valid Host header; RFC 7230 requires brackets.
  assert.equal(parseHostHeader('::1'), null);
  assert.equal(parseHostHeader('127.0.0.1:0'), null);
  assert.equal(parseHostHeader('127.0.0.1:99999'), null);
  // Syntactically a hostname; the loopback allowlist rejects it in hostGuard.
  assert.deepEqual(parseHostHeader('127.0.0.1.evil.example'), {
    hostname: '127.0.0.1.evil.example'
  });
  assert.equal(parseHostHeader('user@127.0.0.1'), null);
  assert.equal(parseHostHeader(''), null);
  assert.equal(parseHostHeader(undefined), null);
});

test('only loopback hostnames and bind values are allowed', () => {
  assert.equal(isLoopbackHostHeader('localhost'), true);
  assert.equal(isLoopbackHostHeader('127.0.0.1:5173'), true);
  assert.equal(isLoopbackHostHeader('[::1]:3000'), true);
  assert.equal(isLoopbackHostHeader('sub.localhost'), false);
  assert.equal(isLoopbackHostHeader('192.168.1.10'), false);
  assert.equal(isLoopbackHostHeader(undefined), false);

  assert.equal(isLoopbackBindHost('localhost'), true);
  assert.equal(isLoopbackBindHost('127.0.0.1'), true);
  assert.equal(isLoopbackBindHost('::1'), true);
  assert.equal(isLoopbackBindHost('[::1]'), true);
  assert.equal(isLoopbackBindHost('0.0.0.0'), false);
  assert.equal(isLoopbackBindHost('192.168.1.10'), false);
});

test('Host validation runs for every request', async () => {
  const server = await listen();
  try {
    const ok = await rawRequest(server.port, { path: '/api/health' });
    assert.equal(ok.status, 200);

    const localhost = await rawRequest(server.port, {
      path: '/api/health',
      headers: { Host: `localhost:${server.port}` },
      setHost: false
    });
    assert.equal(localhost.status, 200);

    const ipv6 = await rawRequest(server.port, {
      path: '/api/health',
      headers: { Host: `[::1]:${server.port}` },
      setHost: false
    });
    assert.equal(ipv6.status, 200);

    for (const host of [
      'evil.example',
      `127.0.0.1.evil.example:${server.port}`,
      '192.168.1.10:3000',
      '127.0.0.1:0',
      '127.0.0.1:99999',
      'sub.localhost'
    ]) {
      const rejected = await rawRequest(server.port, {
        path: '/api/health',
        headers: { Host: host },
        setHost: false
      });
      assert.equal(rejected.status, 403, `expected 403 for Host ${host}`);
    }

    // Node's HTTP parser rejects an HTTP/1.1 request with no Host before Express.
    const missing = await rawRequest(server.port, { path: '/api/health', setHost: false });
    assert.ok([400, 403].includes(missing.status), `got ${missing.status}`);
  } finally {
    await server.close();
  }
});

test('Origin is authoritative and Referer is only a fallback', async () => {
  const server = await listen();
  const base = `http://127.0.0.1:${server.port}`;
  try {
    const same = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/mutate',
      headers: { Origin: base }
    });
    assert.equal(same.status, 200);

    for (const origin of ['http://evil.example', 'null', `http://localhost:${server.port}`, base.replace('http', 'https')]) {
      const rejected = await rawRequest(server.port, {
        method: 'POST',
        path: '/api/mutate',
        headers: { Origin: origin }
      });
      assert.equal(rejected.status, 403, `expected 403 for Origin ${origin}`);
    }

    const noHeaders = await rawRequest(server.port, { method: 'POST', path: '/api/mutate' });
    assert.equal(noHeaders.status, 200);

    const refererEvil = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/mutate',
      headers: { Referer: 'http://evil.example/page' }
    });
    assert.equal(refererEvil.status, 403);

    const refererSame = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/mutate',
      headers: { Referer: `${base}/settings` }
    });
    assert.equal(refererSame.status, 200);

    const refererMalformed = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/mutate',
      headers: { Referer: 'not a url' }
    });
    assert.equal(refererMalformed.status, 403);

    const originWins = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/mutate',
      headers: { Origin: 'http://evil.example', Referer: `${base}/settings` }
    });
    assert.equal(originWins.status, 403);

    const safeGet = await rawRequest(server.port, {
      path: '/api/mutate',
      headers: { Origin: 'http://evil.example' }
    });
    assert.equal(safeGet.status, 200);
  } finally {
    await server.close();
  }
});

test('upload MIME check is case-insensitive and allows parameters', async () => {
  const server = await listen();
  try {
    const accepted = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/uploads',
      headers: { 'Content-Type': 'Application/Octet-Stream; charset=binary' }
    });
    assert.equal(accepted.status, 200);

    const text = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/uploads',
      headers: { 'Content-Type': 'text/plain' }
    });
    assert.equal(text.status, 415);

    const missing = await rawRequest(server.port, { method: 'POST', path: '/api/uploads' });
    assert.equal(missing.status, 415);
  } finally {
    await server.close();
  }
});

test('security headers, JSON 404 and centralized errors', async () => {
  const server = await listen();
  try {
    const ok = await rawRequest(server.port, { path: '/api/health' });
    assert.equal(ok.headers['x-content-type-options'], 'nosniff');
    assert.equal(ok.headers['x-powered-by'], undefined);

    const notFound = await rawRequest(server.port, { path: '/api/unknown' });
    assert.equal(notFound.status, 404);
    assert.equal(notFound.headers['x-content-type-options'], 'nosniff');
    assert.equal(JSON.parse(notFound.body).error, 'Not found.');

    for (const path of ['/api/boom-sync', '/api/boom-async']) {
      const failed = await rawRequest(server.port, { path });
      assert.equal(failed.status, 500);
      assert.equal(failed.headers['x-content-type-options'], 'nosniff');
      assert.equal(JSON.parse(failed.body).error, 'Internal server error.');
      assert.equal(failed.body.includes('secret'), false);
      assert.equal(failed.body.includes('C:'), false);
      assert.equal(failed.body.includes('at '), false);
    }

    const invalidJson = await rawRequest(server.port, {
      method: 'POST',
      path: '/api/mutate',
      headers: { 'Content-Type': 'application/json' },
      body: '{"broken":'
    });
    assert.equal(invalidJson.status, 400);
    assert.equal(JSON.parse(invalidJson.body).error, 'Invalid request.');
    assert.equal(invalidJson.body.includes('SyntaxError'), false);
  } finally {
    await server.close();
  }
});

test('inline Content-Disposition is safe and keeps the UTF-8 name', () => {
  const plain = inlineContentDisposition('marksheet.pdf');
  assert.match(plain, /^inline; filename="marksheet\.pdf"; filename\*=UTF-8''marksheet\.pdf$/);

  const tricky = inlineContentDisposition('रिपोर्ट "final"\r\nX-Injected: 1.pdf');
  assert.equal(tricky.includes('\r'), false);
  assert.equal(tricky.includes('\n'), false);
  assert.equal(tricky.includes('X-Injected'), true);
  assert.equal((tricky.match(/"/g) || []).length, 2);
});
