/**
 * SafeDocAI ingestion job queue
 * -----------------------------
 * One worker by default (INGEST_CONCURRENCY), FIFO order, in-memory metadata
 * only (the document row is the durable record). A job never rejects anyone
 * else's promise: `done` is always handled internally, so a fire-and-forget
 * enqueue can never produce an unhandledRejection.
 *
 * Cancellation is cooperative: a queued job is removed at once, a running job
 * is stopped at the next `ctx.throwIfCancelled()` (the task is responsible for
 * leaving no partial state behind).
 */
import { randomUUID } from 'node:crypto';
import type { StoredDocument } from '../src/types/index';

export type JobStage =
  | 'queued'
  | 'saving'
  | 'extracting'
  | 'ocr'
  | 'understanding'
  | 'indexing'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type JobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export class JobCancelledError extends Error {
  constructor(message = 'Job cancelled') {
    super(message);
    this.name = 'JobCancelledError';
  }
}

/** A document deletion holds the queue briefly; new work is refused, not lost. */
export class JobQueueBusyError extends Error {
  constructor(message = 'The local index is being updated. Retry in a moment.') {
    super(message);
    this.name = 'JobQueueBusyError';
  }
}

export interface JobContext {
  readonly jobId: string;
  readonly signal: AbortSignal;
  readonly isCancelled: boolean;
  /** Once the document row exists, deletion can tell whether this job is relevant. */
  setDocumentId?(documentId: number): void;
  stage(stage: JobStage, detail?: string): void;
  progress(percent: number, detail?: string): void;
  throwIfCancelled(): void;
  /** Let timers/HTTP handlers run between heavy synchronous steps. */
  yieldToLoop(): Promise<void>;
}

export interface JobMeta {
  job_id: string;
  file_name: string;
  file_size: number;
  stage: JobStage;
  status: JobStatus;
  progress: number;
  detail?: string;
  error?: string;
  document_id?: number;
  created_at: string;
  updated_at: string;
  finished_at?: string;
}

export interface JobSnapshot extends JobMeta {
  document?: StoredDocument;
}

/** Progress floor per stage; `progress()` can only move forward from it. */
const STAGE_PROGRESS: Record<JobStage, number> = {
  queued: 0,
  saving: 15,
  extracting: 30,
  ocr: 55,
  understanding: 75,
  indexing: 90,
  completed: 100,
  failed: 0,
  cancelled: 0
};

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (error: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  // Enqueue is fire-and-forget from the HTTP handlers; an unobserved failure
  // must never surface as an unhandledRejection.
  promise.catch(() => {});
  return { promise, resolve, reject };
}

interface JobRecord {
  meta: JobMeta;
  task: (ctx: JobContext) => Promise<unknown>;
  result?: unknown;
  cancelled: boolean;
  controller: AbortController;
  done: Promise<unknown>;
  resolve: (value: unknown) => void;
  reject: (error: unknown) => void;
}

export class JobQueue {
  private readonly jobs = new Map<string, JobRecord>();
  private readonly pending: JobRecord[] = [];
  private readonly concurrency: number;
  private readonly retain: number;
  private running = 0;
  private maintenance = false;

  constructor(options: { concurrency?: number; retain?: number } = {}) {
    const raw = Number(options.concurrency ?? process.env.INGEST_CONCURRENCY ?? 1);
    this.concurrency = Number.isFinite(raw) && raw >= 1 ? Math.floor(raw) : 1;
    this.retain = Math.max(1, options.retain ?? 50);
  }

  enqueue<T>(
    meta: { file_name: string; file_size?: number; documentId?: number },
    task: (ctx: JobContext) => Promise<T>
  ): { job_id: string; done: Promise<T> } {
    if (this.maintenance) throw new JobQueueBusyError();
    const job_id = randomUUID();
    const now = new Date().toISOString();
    const deferredDone = deferred<T>();
    const record: JobRecord = {
      meta: {
        job_id,
        file_name: meta.file_name,
        file_size: meta.file_size ?? 0,
        document_id: meta.documentId,
        stage: 'queued',
        status: 'queued',
        progress: 0,
        detail: 'Waiting for the local engine',
        created_at: now,
        updated_at: now
      },
      task,
      cancelled: false,
      controller: new AbortController(),
      done: deferredDone.promise,
      resolve: deferredDone.resolve as (value: unknown) => void,
      reject: deferredDone.reject
    };

    this.jobs.set(job_id, record);
    this.pending.push(record);
    this.pump();
    return { job_id, done: deferredDone.promise };
  }

  get(jobId: string): JobSnapshot | undefined {
    const record = this.jobs.get(jobId);
    return record ? this.snapshot(record) : undefined;
  }

  list(): JobSnapshot[] {
    return Array.from(this.jobs.values())
      .map(record => this.snapshot(record))
      .reverse();
  }

  cancel(jobId: string): 'cancelled' | 'cancelling' | 'finished' | 'not_found' {
    const record = this.jobs.get(jobId);
    if (!record) return 'not_found';
    if (isTerminal(record.meta.status)) return 'finished';

    record.cancelled = true;
    record.controller.abort();

    if (record.meta.status === 'queued') {
      const index = this.pending.indexOf(record);
      if (index >= 0) this.pending.splice(index, 1);
      this.finish(record, 'cancelled');
      this.prune();
      return 'cancelled';
    }
    return 'cancelling';
  }

  activeCount(): number {
    return this.running + this.pending.length;
  }

  /** True when a queued/running job is processing this document. */
  activeForDocument(documentId: number): boolean {
    for (const record of this.jobs.values()) {
      if (!isTerminal(record.meta.status) && record.meta.document_id === documentId) return true;
    }
    return false;
  }

  /** True when an upload/reprocess for this file name has not finished yet. */
  activeForFileName(fileName: string): boolean {
    const name = fileName.toLowerCase();
    for (const record of this.jobs.values()) {
      if (!isTerminal(record.meta.status) && record.meta.file_name.toLowerCase() === name) return true;
    }
    return false;
  }

  /**
   * Synchronous barrier around a deletion: no new job can be enqueued until
   * endMaintenance(). Returns false if another deletion already holds it.
   */
  beginMaintenance(): boolean {
    if (this.maintenance) return false;
    this.maintenance = true;
    return true;
  }

  endMaintenance(): void {
    this.maintenance = false;
    this.pump();
  }

  private pump(): void {
    while (this.running < this.concurrency && this.pending.length > 0) {
      const record = this.pending.shift()!;
      if (record.cancelled) {
        this.finish(record, 'cancelled');
        continue;
      }
      this.running += 1;
      record.meta.status = 'running';
      record.meta.updated_at = new Date().toISOString();
      void this.run(record);
    }
  }

  private async run(record: JobRecord): Promise<void> {
    try {
      record.result = await record.task(this.contextFor(record));
      this.finish(record, 'completed');
    } catch (error) {
      if (error instanceof JobCancelledError || record.cancelled) this.finish(record, 'cancelled');
      else this.finish(record, 'failed', error);
    } finally {
      this.running -= 1;
      this.prune();
      this.pump();
    }
  }

  private finish(record: JobRecord, outcome: 'completed' | 'failed' | 'cancelled', error?: unknown): void {
    if (isTerminal(record.meta.status)) return;

    const now = new Date().toISOString();
    record.meta.status = outcome;
    record.meta.stage = outcome;
    record.meta.updated_at = now;
    record.meta.finished_at = now;
    record.meta.detail = undefined;

    if (outcome === 'completed') {
      record.meta.progress = 100;
      record.meta.document_id = (record.result as { document?: { id?: number } } | undefined)?.document?.id;
      record.resolve(record.result);
      return;
    }

    const message =
      outcome === 'cancelled'
        ? 'Cancelled by user'
        : error instanceof Error
          ? error.message
          : String(error ?? 'Ingestion failed');
    record.meta.error = message;
    record.reject(outcome === 'cancelled' ? new JobCancelledError(message) : (error ?? new Error(message)));
  }

  private prune(): void {
    if (this.jobs.size <= this.retain) return;
    for (const [id, record] of this.jobs) {
      if (this.jobs.size <= this.retain) break;
      if (isTerminal(record.meta.status)) this.jobs.delete(id);
    }
  }

  private snapshot(record: JobRecord): JobSnapshot {
    const document = (record.result as { document?: StoredDocument } | undefined)?.document;
    const snapshot: JobSnapshot = { ...record.meta };
    if (document && record.meta.status === 'completed') snapshot.document = document;
    return snapshot;
  }

  private contextFor(record: JobRecord): JobContext {
    const queue = this;
    return {
      jobId: record.meta.job_id,
      signal: record.controller.signal,
      setDocumentId(documentId: number) {
        record.meta.document_id = documentId;
      },
      get isCancelled() {
        return record.cancelled;
      },
      stage(stage, detail) {
        queue.applyStage(record, stage, detail);
      },
      progress(percent, detail) {
        queue.applyProgress(record, percent, detail);
      },
      throwIfCancelled() {
        if (record.cancelled) throw new JobCancelledError();
      },
      async yieldToLoop() {
        await new Promise<void>(resolve => setImmediate(resolve));
      }
    };
  }

  private applyStage(record: JobRecord, stage: JobStage, detail?: string): void {
    record.meta.stage = stage;
    if (detail !== undefined) record.meta.detail = detail;
    if (stage !== 'completed') {
      record.meta.progress = Math.min(99, Math.max(record.meta.progress, STAGE_PROGRESS[stage] ?? 0));
    }
    record.meta.updated_at = new Date().toISOString();
  }

  private applyProgress(record: JobRecord, percent: number, detail?: string): void {
    if (!Number.isFinite(percent)) return;
    const clamped = Math.max(0, Math.min(99, Math.round(percent)));
    record.meta.progress = Math.max(record.meta.progress, clamped);
    if (detail !== undefined) record.meta.detail = detail;
    record.meta.updated_at = new Date().toISOString();
  }
}

function isTerminal(status: JobStatus): boolean {
  return status === 'completed' || status === 'failed' || status === 'cancelled';
}
