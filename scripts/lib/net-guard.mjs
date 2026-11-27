/**
 * SafeDocAI offline network guard (Roadmap M1 "Offline proof").
 *
 *   node --import ./scripts/lib/net-guard.mjs server.ts
 *
 * The guard patches the lowest outbound layers Node gives us — `net.Socket.connect`,
 * `tls.connect`, `dns.lookup` and `dns.resolve*` — so everything built on them is
 * covered at the socket level: `fetch`/undici, `http`/`https`, plain `net`/`tls`.
 * Worker threads inherit `execArgv`, so the same preload runs inside the OCR worker.
 *
 * Policy: loopback only (127.0.0.0/8, ::1, "localhost", unix sockets). Anything
 * else is appended to `SAFEDOC_NET_LOG` as one JSON object per line and then FAILS
 * with an ENETUNREACH-style error. A hidden dependency therefore surfaces as a
 * visible failure instead of silently leaving the machine.
 *
 * The guard never allows a bypass: an unset log path only stops the recording,
 * not the blocking.
 */
import fs from 'node:fs';
import net from 'node:net';
import tls from 'node:tls';
import dns from 'node:dns';
import path from 'node:path';
import { isMainThread, threadId } from 'node:worker_threads';

const INSTALLED = Symbol.for('safedoc.net-guard.installed');

/** 127.0.0.0/8, ::1, ::ffff:127.x.x.x and the literal name "localhost". */
export function isLoopbackHost(host) {
  if (host === undefined || host === null || host === '') return true; // Node defaults to localhost
  const value = String(host).trim().replace(/^\[|\]$/g, '').toLowerCase();
  if (value === 'localhost' || value === 'localhost.') return true;
  if (value === '::1' || value === '0:0:0:0:0:0:0:1') return true;
  if (value.startsWith('::ffff:')) {
    const mapped = value.slice('::ffff:'.length);
    if (mapped === '127.0.0.1' || mapped.startsWith('127.')) return true;
    if (/^7f[0-9a-f]{2}:[0-9a-f]{1,4}$/.test(mapped)) return true; // ::ffff:7f00:1
    return false;
  }
  if (net.isIP(value) === 4) return value.startsWith('127.');
  return false;
}

function logFile() {
  const configured = process.env.SAFEDOC_NET_LOG;
  return configured && configured.trim() ? configured.trim() : '';
}

function record(api, host, port, extra) {
  const entry = {
    time: new Date().toISOString(),
    thread: isMainThread ? 'main' : 'worker',
    thread_id: threadId,
    api,
    host: host === undefined ? null : String(host),
    port: port === undefined ? null : Number(port)
  };
  if (extra) Object.assign(entry, extra);
  const file = logFile();
  if (!file) {
    console.error(`[net-guard] blocked ${api} -> ${entry.host}:${entry.port} (no SAFEDOC_NET_LOG set)`);
    return entry;
  }
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.appendFileSync(file, `${JSON.stringify(entry)}\n`);
  } catch (error) {
    console.error(`[net-guard] could not write ${file}: ${error.message}`);
  }
  return entry;
}

function blockedError(api, host, port) {
  const target = `${host ?? '?'}:${port ?? '?'}`;
  const error = new Error(`SafeDocAI offline guard: ${api} to ${target} blocked (non-loopback target)`);
  error.code = 'ENETUNREACH';
  error.errno = -101;
  error.syscall = api.startsWith('dns.') ? 'queryA' : 'connect';
  if (host !== undefined && host !== null) error.hostname = String(host);
  if (port !== undefined && port !== null) error.port = Number(port);
  error.blocked_by = 'safedoc-net-guard';
  return error;
}

/** Normalise net.connect(...) overloads into { host, port, path }. */
function connectTarget(rawArgs) {
  // net.connect normalises its arguments and forwards them as one array.
  const args = rawArgs.length === 1 && Array.isArray(rawArgs[0]) ? rawArgs[0] : rawArgs;
  const first = args[0];
  if (typeof first === 'number' || (typeof first === 'string' && /^\d+$/.test(first))) {
    const options = typeof args[1] === 'object' && args[1] ? args[1] : {};
    return {
      path: undefined,
      port: Number(first),
      host: typeof args[1] === 'string' ? args[1] : options.host
    };
  }
  if (typeof first === 'object' && first) {
    return { path: first.path, port: first.port, host: first.host, recorded: first.__safedocRecorded === true };
  }
  // net.connect('/tmp/socket') or net.connect('\\\\.\\pipe\\name')
  return { path: typeof first === 'string' ? first : '/', port: undefined, host: undefined };
}

function install() {
  /* ---------------------------------------------------------------- */
  /* net.Socket.connect — the floor under fetch, http and https        */
  /* ---------------------------------------------------------------- */
  const originalSocketConnect = net.Socket.prototype.connect;
  net.Socket.prototype.connect = function guardedConnect(...args) {
    const target = connectTarget(args);
    // Unix domain sockets never leave the machine.
    if (target.path && target.path !== '' && target.port === undefined) {
      return originalSocketConnect.apply(this, args);
    }
    if (isLoopbackHost(target.host)) {
      return originalSocketConnect.apply(this, args);
    }
    if (!target.recorded) record('net.Socket.connect', target.host, target.port);
    const error = blockedError('net.Socket.connect', target.host, target.port);
    process.nextTick(() => this.destroy(error));
    return this;
  };

  /* ---------------------------------------------------------------- */
  /* tls.connect — record under its own api, then let net block it     */
  /* ---------------------------------------------------------------- */
  const originalTlsConnect = tls.connect;
  tls.connect = function guardedTlsConnect(...args) {
    let options = null;
    let callback;
    if (typeof args[0] === 'object' && args[0]) {
      options = { ...args[0] };
      if (typeof args[1] === 'function') callback = args[1];
    } else if (typeof args[0] === 'number') {
      const maybeOptions = typeof args[1] === 'object' && args[1] ? args[1] : {};
      options = { ...maybeOptions, port: Number(args[0]), host: typeof args[1] === 'string' ? args[1] : maybeOptions.host };
      if (typeof args[args.length - 1] === 'function') callback = args[args.length - 1];
    }

    if (!options || options.socket || isLoopbackHost(options.host)) {
      return originalTlsConnect.apply(this, args);
    }

    record('tls.connect', options.host, options.port);
    // net.Socket.connect still blocks it; the marker avoids a second log entry.
    return originalTlsConnect.call(this, { ...options, __safedocRecorded: true }, ...(callback ? [callback] : []));
  };

  /* ---------------------------------------------------------------- */
  /* DNS                                                               */
  /* ---------------------------------------------------------------- */
  const originalLookup = dns.lookup;
  dns.lookup = function guardedLookup(hostname, options, callback) {
    let opts = options;
    let cb = callback;
    if (typeof options === 'function') {
      cb = options;
      opts = {};
    }
    if (isLoopbackHost(hostname)) return originalLookup.call(dns, hostname, opts, cb);
    record('dns.lookup', hostname, undefined, { options: opts && typeof opts === 'object' ? opts.family : undefined });
    const error = blockedError('dns.lookup', hostname, undefined);
    process.nextTick(() => cb(error));
    return {};
  };

  const promises = dns.promises;
  const originalPromisesLookup = promises.lookup;
  promises.lookup = async function guardedPromisesLookup(hostname, options) {
    if (isLoopbackHost(hostname)) return originalPromisesLookup.call(promises, hostname, options);
    record('dns.promises.lookup', hostname);
    throw blockedError('dns.promises.lookup', hostname, undefined);
  };

  const resolveNames = ['resolve', 'resolve4', 'resolve6', 'resolveAny', 'resolveCaa', 'resolveCname',
    'resolveMx', 'resolveNaptr', 'resolveNs', 'resolvePtr', 'resolveSoa', 'resolveSrv', 'resolveTxt'];

  for (const name of resolveNames) {
    const original = dns[name];
    if (typeof original !== 'function') continue;
    dns[name] = function guardedResolve(hostname, ...rest) {
      const cb = rest.reverse().find(arg => typeof arg === 'function');
      if (isLoopbackHost(hostname)) return original.call(dns, hostname, ...rest);
      record(`dns.${name}`, hostname);
      const error = blockedError(`dns.${name}`, hostname, undefined);
      if (cb) {
        process.nextTick(() => cb(error));
        return {};
      }
      throw error;
    };
    if (promises && typeof promises[name] === 'function') {
      const originalPromise = promises[name];
      promises[name] = async function guardedPromiseResolve(hostname, ...rest) {
        if (isLoopbackHost(hostname)) return originalPromise.call(promises, hostname, ...rest);
        record(`dns.promises.${name}`, hostname);
        throw blockedError(`dns.promises.${name}`, hostname, undefined);
      };
    }
  }

  const originalReverse = dns.reverse;
  dns.reverse = function guardedReverse(ip, cb) {
    if (isLoopbackHost(ip)) return originalReverse.call(dns, ip, cb);
    record('dns.reverse', ip);
    process.nextTick(() => cb(blockedError('dns.reverse', ip, undefined)));
    return {};
  };

  if (typeof promises.reverse === 'function') {
    const originalPromiseReverse = promises.reverse;
    promises.reverse = async function guardedPromiseReverse(ip) {
      if (isLoopbackHost(ip)) return originalPromiseReverse.call(promises, ip);
      record('dns.promises.reverse', ip);
      throw blockedError('dns.promises.reverse', ip, undefined);
    };
  }
}

if (!globalThis[INSTALLED]) {
  globalThis[INSTALLED] = true;
  install();
}
