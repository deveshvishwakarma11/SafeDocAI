/**
 * Loopback-only HTTP boundary.
 * ----------------------------
 * The server is a single-user local app, so the network boundary is enforced here
 * rather than with accounts: accepted Hosts are loopback names only (DNS-rebinding
 * defence) and browser mutations must come from the same loopback origin (CSRF).
 */
import type { ErrorRequestHandler, Request, RequestHandler, Response } from 'express';

const LOOPBACK_HOSTNAMES = new Set(['localhost', '127.0.0.1', '::1']);
const MUTATION_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

export interface ParsedHost {
  hostname: string;
  port?: number;
}

/** Parses `host[:port]`, including bracketed IPv6. Invalid values return null. */
export function parseHostHeader(value: string | undefined): ParsedHost | null {
  if (!value) return null;
  // Hostnames only: no userinfo, spaces, percent-encoding or raw IDN.
  const match = /^(\[[0-9a-fA-F:.]+\]|[A-Za-z0-9._-]+)(?::(\d{1,5}))?$/.exec(value.trim());
  if (!match) return null;
  const hostname = (match[1].startsWith('[') ? match[1].slice(1, -1) : match[1]).toLowerCase();
  if (!hostname) return null;
  if (match[2] === undefined) return { hostname };
  const port = Number(match[2]);
  if (!Number.isInteger(port) || port < 1 || port > 65535) return null;
  return { hostname, port };
}

export function isLoopbackHostHeader(value: string | undefined): boolean {
  const parsed = parseHostHeader(value);
  return parsed !== null && LOOPBACK_HOSTNAMES.has(parsed.hostname);
}

/** HOST env values that may be bound; anything else is refused at startup. */
export function isLoopbackBindHost(value: string | undefined): boolean {
  if (!value) return false;
  const host = value.trim().toLowerCase();
  return host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
}

/** Runs before every route and static/SPA middleware. */
export const hostGuard: RequestHandler = (req, res, next) => {
  if (!isLoopbackHostHeader(req.headers.host)) {
    res.status(403).json({ error: 'Forbidden host.' });
    return;
  }
  next();
};

/**
 * Same-origin check for mutations. Origin wins; Referer is used only when Origin
 * is absent. Clients with neither header (curl, tests, native tools) are allowed.
 */
export const originGuard: RequestHandler = (req, res, next) => {
  if (!MUTATION_METHODS.has(req.method)) {
    next();
    return;
  }
  const expected = `http://${req.headers.host}`;
  const origin = req.headers.origin;
  if (typeof origin === 'string') {
    if (origin === expected) {
      next();
      return;
    }
    res.status(403).json({ error: 'Cross-origin request rejected.' });
    return;
  }
  const referer = req.headers.referer;
  if (typeof referer === 'string') {
    let refererOrigin = '';
    try {
      refererOrigin = new URL(referer).origin;
    } catch {
      refererOrigin = '';
    }
    if (refererOrigin === expected) {
      next();
      return;
    }
    res.status(403).json({ error: 'Cross-origin request rejected.' });
    return;
  }
  next();
};

/** Raw uploads must declare octet-stream (case-insensitive, parameters allowed). */
export const requireOctetStream: RequestHandler = (req, res, next) => {
  const mediaType = String(req.headers['content-type'] || '')
    .split(';')[0]
    .trim()
    .toLowerCase();
  if (mediaType !== 'application/octet-stream') {
    res.status(415).json({ error: 'Uploads must use Content-Type: application/octet-stream.' });
    return;
  }
  next();
};

export const securityHeaders: RequestHandler = (_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  next();
};

/** RFC 6266/5987 inline disposition; quotes/controls stripped so the header is safe. */
export function inlineContentDisposition(fileName: string): string {
  const base = (fileName || 'document').slice(0, 180);
  const ascii = base.replace(/[^\x20-\x7E]/g, '_').replace(/["\\]/g, '_');
  const encoded = encodeURIComponent(base).replace(
    /['()*]/g,
    ch => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`
  );
  return `inline; filename="${ascii}"; filename*=UTF-8''${encoded}`;
}

export const apiNotFound: RequestHandler = (_req, res) => {
  res.status(404).json({ error: 'Not found.' });
};

/** Express 4 does not catch rejected promises; this forwards them to errorHandler. */
export function asyncHandler(handler: RequestHandler): RequestHandler {
  return (req, res, next) => {
    Promise.resolve(handler(req, res, next)).catch(next);
  };
}

/** Last-resort handler: generic JSON only — no stacks, messages or absolute paths. */
export const errorHandler: ErrorRequestHandler = (
  err: unknown,
  req: Request,
  res: Response,
  next
) => {
  const candidate = err as { status?: number; statusCode?: number } | undefined;
  const status = Number(candidate?.status ?? candidate?.statusCode);
  const safeStatus = Number.isInteger(status) && status >= 400 && status < 600 ? status : 500;
  console.error(`[http] ${req.method} ${req.path} failed (${safeStatus}):`, (err as Error)?.message);
  if (res.headersSent) {
    next(err);
    return;
  }
  const message =
    safeStatus === 400
      ? 'Invalid request.'
      : safeStatus === 500
        ? 'Internal server error.'
        : 'Request failed.';
  res.status(safeStatus).json({ error: message });
};
