import { IngestionJob, IngestionStage, StoredDocument } from '../types';
import { db } from './storage';

/**
 * Client-side ingestion coordinator.
 * Validates the file, ships the raw bytes once, then follows the server job.
 * All active jobs share ONE polling timer, stopped as soon as the last job ends.
 */
export interface ProgressUpdate {
  stage: IngestionStage;
  progress: number;
  detail?: string;
  job_id?: string;
}

export interface ProcessOptions {
  onProgress?: (update: ProgressUpdate) => void;
  signal?: AbortSignal;
}

export type ProcessResult = {
  status: 'success' | 'duplicate' | 'failed' | 'cancelled';
  document?: StoredDocument;
  error?: string;
};

type JobListener = (job: IngestionJob) => void;

const POLL_MS = 500;
const MAX_FILE_BYTES = 50 * 1024 * 1024;

const watchers = new Map<string, JobListener>();
let pollTimer: ReturnType<typeof setInterval> | null = null;

function startPolling(): void {
  if (pollTimer || watchers.size === 0) return;
  pollTimer = setInterval(async () => {
    for (const [jobId, listener] of Array.from(watchers.entries())) {
      try {
        listener(await db.getJob(jobId));
      } catch {
        // Transient loopback hiccup: the next tick tries again.
      }
    }
  }, POLL_MS);
}

function stopPollingWhenIdle(): void {
  if (watchers.size === 0 && pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function isTerminal(job: IngestionJob | undefined): boolean {
  return !!job && (job.stage === 'completed' || job.stage === 'failed' || job.stage === 'cancelled');
}

/** Follow one job to a terminal stage with the shared timer. */
function watchJob(jobId: string, onUpdate: JobListener, signal?: AbortSignal): Promise<IngestionJob> {
  return new Promise((resolve, reject) => {
    let settled = false;

    const settle = (job: IngestionJob) => {
      if (settled) return false;
      settled = true;
      watchers.delete(jobId);
      stopPollingWhenIdle();
      resolve(job);
      return true;
    };

    watchers.set(jobId, job => {
      onUpdate(job);
      if (isTerminal(job)) settle(job);
      // A pruned or unknown job must not poll forever.
      else if (!job || !job.stage) settle({ ...(job || {}), stage: 'failed', error: 'Job not found' } as IngestionJob);
    });
    startPolling();

    const onAbort = () => {
      if (settled) return;
      settled = true;
      watchers.delete(jobId);
      stopPollingWhenIdle();
      void db.cancelJob(jobId).catch(() => {});
      reject(new DOMException('Upload cancelled', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    void db
      .getJob(jobId)
      .then(job => watchers.get(jobId)?.(job))
      .catch(() => {});
  });
}

const STEP_FOR_STAGE: Record<IngestionStage, number> = {
  queued: 0,
  uploading: 1,
  extracting: 2,
  ocr: 2,
  understanding: 3,
  indexing: 4,
  completed: 5,
  failed: 0,
  cancelled: 0
};

/** Server stages that the client folds into its own stepper. */
function clientStage(stage: string | undefined): IngestionStage {
  if (stage === 'saving') return 'extracting';
  if (stage === 'extracting' || stage === 'ocr' || stage === 'understanding' || stage === 'indexing') return stage;
  if (stage === 'completed' || stage === 'failed' || stage === 'cancelled') return stage;
  return 'queued';
}

export class DocumentProcessor {
  public static stepForStage(stage: IngestionStage): number {
    return STEP_FOR_STAGE[stage] ?? 0;
  }

  public static async processDocument(
    file: File | { name: string; type: string; size: number; text: string },
    options: ProcessOptions = {}
  ): Promise<ProcessResult> {
    const { onProgress, signal } = options;

    if (signal?.aborted) return { status: 'cancelled', error: 'Upload cancelled by user' };

    const fileName = file.name;
    const extension = fileName.split('.').pop()?.toLowerCase() || '';
    if (!['pdf', 'jpg', 'jpeg', 'png'].includes(extension)) {
      return { status: 'failed', error: `Unsupported format: .${extension}. SafeDocAI accepts PDF, JPG, JPEG, and PNG.` };
    }
    if (file.size > MAX_FILE_BYTES) {
      return {
        status: 'failed',
        error: `File exceeds the 50 MB limit (${(file.size / (1024 * 1024)).toFixed(1)} MB).`
      };
    }

    onProgress?.({ stage: 'uploading', progress: 3 });

    let blob: Blob;
    if (typeof File !== 'undefined' && file instanceof File) {
      blob = file;
    } else if ('text' in file && typeof file.text === 'string') {
      // Synthetic text payload (tests/demos): still uploaded as raw bytes.
      blob = new Blob([file.text], { type: 'text/plain' });
    } else {
      return { status: 'failed', error: 'Unsupported file object' };
    }

    let jobId: string;
    try {
      const response = await db.uploadFile(blob, fileName, {
        signal,
        onUploadProgress: percent =>
          onProgress?.({ stage: 'uploading', progress: 3 + Math.round(percent * 0.32) })
      });
      if (response.status === 'duplicate') {
        return { status: 'duplicate', document: response.document, error: response.error };
      }
      if (!response.job_id) {
        return { status: 'failed', error: response.error || 'The local engine did not queue this file.' };
      }
      jobId = response.job_id;
    } catch (error: any) {
      if (error?.name === 'AbortError') return { status: 'cancelled', error: 'Upload cancelled by user' };
      return { status: 'failed', error: error?.message || 'Upload failed.' };
    }

    onProgress?.({ stage: 'queued', progress: 35, job_id: jobId });

    try {
      const job = await watchJob(
        jobId,
        update => {
          onProgress?.({
            stage: clientStage(update.stage),
            progress: Math.max(36, update.progress || 0),
            detail: update.detail,
            job_id: jobId
          });
        },
        signal
      );

      if (job.stage === 'completed') return { status: 'success', document: job.document };
      if (job.stage === 'cancelled') return { status: 'cancelled', error: job.error || 'Cancelled by user' };
      return { status: 'failed', error: job.error || 'Ingestion failed.' };
    } catch (error: any) {
      if (error?.name === 'AbortError') return { status: 'cancelled', error: 'Upload cancelled by user' };
      return { status: 'failed', error: error?.message || 'Lost contact with the local engine.' };
    }
  }

  /**
   * Honest placeholder for documents whose text could not be recognized.
   * NEVER fabricates fields or sample content.
   */
  public static generateSimulatedOcr(fileName: string, type: string): string {
    const clean = fileName.replace(/\.[^.]+$/, '').replace(/[_\-\.]+/g, ' ');
    return `DOCUMENT: ${fileName.toUpperCase()}
Type: ${type.toUpperCase()}
File: ${clean}

No transcribable text could be recognized in this file by the local OCR engine.
The original file is preserved in the managed store — you can re-run OCR from the document header at any time.`;
  }
}
