import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const rules = fs
  .readFileSync(path.join(ROOT, '.gitignore'), 'utf8')
  .split(/\r?\n/)
  .map(line => line.trim())
  .filter(line => line && !line.startsWith('#'));

const hasRule = (rule: string) => rules.includes(rule);

test('.gitignore excludes dependencies and build output', () => {
  assert.ok(hasRule('node_modules/'));
  assert.ok(hasRule('dist/'));
});

test('.gitignore excludes local environment files but keeps the example', () => {
  assert.ok(hasRule('.env*'));
  assert.ok(hasRule('!.env.example'));
});

test('.gitignore excludes user data but preserves OCR runtime assets', () => {
  assert.ok(hasRule('data/*'));
  assert.ok(hasRule('!data/tessdata/'));
});

test('.gitignore excludes SQLite databases and sidecars', () => {
  assert.ok(hasRule('*.sqlite'));
  assert.ok(hasRule('*.sqlite-wal'));
  assert.ok(hasRule('*.sqlite-shm'));
});
