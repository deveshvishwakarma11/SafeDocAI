import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

/**
 * The offline claim, enforced: no non-loopback URL may exist in the app shell,
 * the client bundle sources or the server code. A Google Fonts link or a CDN
 * tesseract core would show up here immediately.
 */
const ROOT = path.resolve(import.meta.dirname, '..');
// react.dev/errors/… is React's error-message text in the bundle, never a request.
const ALLOWED_HOSTS = ['127.0.0.1', 'localhost', 'www.w3.org', 'w3.org', 'react.dev'];
const URL_PATTERN = /https?:\/\/[^\s"'`)<>\]]+/g;

function walk(dir: string, files: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'node_modules' || entry.name === 'dist' || entry.name === 'data') continue;
      walk(full, files);
    } else if (/\.(ts|tsx|js|mjs|css|html)$/.test(entry.name)) {
      files.push(full);
    }
  }
  return files;
}

test('index.html, src/ and server code contain no non-local URLs', () => {
  const files = [
    path.join(ROOT, 'index.html'),
    path.join(ROOT, 'server.ts'),
    ...walk(path.join(ROOT, 'src')),
    ...walk(path.join(ROOT, 'server'))
  ];

  const offenders: string[] = [];
  for (const file of files) {
    const text = fs.readFileSync(file, 'utf8');
    for (const match of text.matchAll(URL_PATTERN)) {
      const url = match[0];
      // Template literals build the loopback origin at runtime (http://${HOST}:${PORT}).
      if (url.includes('${')) continue;
      if (ALLOWED_HOSTS.some(host => url.includes(host))) continue;
      offenders.push(`${path.relative(ROOT, file)}: ${url}`);
    }
  }

  assert.deepEqual(offenders, [], `Non-local URLs found:\n${offenders.join('\n')}`);
});

test('the built bundle in dist/ contains no non-local URLs', t => {
  const dist = path.join(ROOT, 'dist');
  if (!fs.existsSync(dist)) {
    t.skip('dist/ is absent — run `npm run build` first to scan the built bundle');
    return;
  }
  const files = fs
    .readdirSync(dist, { recursive: true, withFileTypes: true })
    .filter(entry => entry.isFile() && /\.(js|mjs|css|html)$/.test(entry.name))
    .map(entry => path.join(entry.parentPath, entry.name));
  const offenders: string[] = [];
  for (const file of files) {
    const text = fs.readFileSync(file, 'utf8');
    for (const match of text.matchAll(URL_PATTERN)) {
      const url = match[0];
      if (url.includes('${')) continue;
      if (ALLOWED_HOSTS.some(host => url.includes(host))) continue;
      offenders.push(`${path.relative(ROOT, file)}: ${url}`);
    }
  }
  assert.ok(files.length > 0, 'dist/ exists but holds no built files');
  assert.deepEqual(offenders, [], `Non-local URLs found in the built bundle:\n${offenders.join('\n')}`);
});

test('the app shell has no external font request', () => {
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.equal(/fonts\.(googleapis|gstatic)/i.test(html), false);
});

test('fonts are bundled from node_modules', () => {
  const main = fs.readFileSync(path.join(ROOT, 'src', 'main.tsx'), 'utf8');
  assert.match(main, /@fontsource\/plus-jakarta-sans/);
  assert.match(main, /@fontsource\/jetbrains-mono/);
});

test('no unverified egress or vector claims are presented as diagnostics', () => {
  const files = [
    path.join(ROOT, 'server.ts'),
    ...walk(path.join(ROOT, 'src')),
    ...walk(path.join(ROOT, 'server'))
  ];
  const banned = [/zero_egress_local/, /network_egress_status/, /vector_engine_status/, /VERIFIED: 0 outbound/];
  const offenders = files.filter(file =>
    banned.some(pattern => pattern.test(fs.readFileSync(file, 'utf8')))
  );
  assert.deepEqual(offenders, [], `Unverified claims still present:\n${offenders.join('\n')}`);
});
