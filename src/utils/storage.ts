/**
 * API-backed document repository (Phase 1 backend migration).
 * Replaces the old localStorage database: the Node server now owns SQLite +
 * the managed file store (Backend Schema §03/§04). The UI keeps the same `db`
 * handle, but every method is async and hits the local loopback API.
 */
import { StoredDocument, RuntimeDiagnostics, IngestionJob } from '../types';

interface ApiErrorBody {
  status?: string;
  error?: string;
  document?: StoredDocument;
}

async function request<T>(path: string, init?: RequestInit & { allowStatuses?: number[] }): Promise<T> {
  const res = await fetch(path, init);
  const body = (await res.json().catch(() => ({}))) as T & ApiErrorBody;

  if (!res.ok && !(init?.allowStatuses || []).includes(res.status)) {
    throw new Error(body?.error || `Request to ${path} failed (HTTP ${res.status})`);
  }
  return body;
}

export type CancelJobResult = 'cancelled' | 'cancelling' | 'finished' | 'not_found';

export interface UploadResponse {
  status: 'queued' | 'duplicate';
  job_id?: string;
  document?: StoredDocument;
  error?: string;
}

export class DocumentRepository {
  private static instance: DocumentRepository;

  private constructor() {}

  public static getInstance(): DocumentRepository {
    if (!DocumentRepository.instance) {
      DocumentRepository.instance = new DocumentRepository();
    }
    return DocumentRepository.instance;
  }

  /** All non-superseded documents (fields + chunks included). */
  public async getAllDocuments(): Promise<StoredDocument[]> {
    return request<StoredDocument[]>('/api/documents');
  }

  public async getDocumentById(id: number): Promise<StoredDocument | undefined> {
    return request<StoredDocument | undefined>(`/api/documents/${id}`, { allowStatuses: [404] });
  }

  /**
   * Raw-bytes upload (no base64): the File is the request body, so the browser
   * never builds a second copy of the bytes. The server answers 202 with a job
   * id; progress and OCR stages are read from /api/jobs/:id.
   */
  public uploadFile(
    file: Blob,
    fileName: string,
    options: { onUploadProgress?: (percent: number) => void; signal?: AbortSignal } = {}
  ): Promise<UploadResponse> {
    return new Promise((resolve, reject) => {
      if (options.signal?.aborted) {
        reject(new DOMException('Upload cancelled', 'AbortError'));
        return;
      }

      const xhr = new XMLHttpRequest();
      xhr.open('POST', `/api/uploads?fileName=${encodeURIComponent(fileName)}`);
      xhr.setRequestHeader('Content-Type', 'application/octet-stream');
      xhr.responseType = 'text';

      xhr.upload.onprogress = event => {
        if (event.lengthComputable) {
          options.onUploadProgress?.(Math.round((event.loaded / event.total) * 100));
        }
      };

      xhr.onload = () => {
        let body: UploadResponse = { status: 'queued' };
        try {
          body = JSON.parse(xhr.responseText || '{}') as UploadResponse;
        } catch {
          // Non-JSON error page: fall through to the status-based message.
        }
        if (xhr.status === 202 || xhr.status === 200) resolve(body);
        else reject(new Error(body.error || `Upload failed (HTTP ${xhr.status}).`));
      };
      xhr.onerror = () => reject(new Error('Could not reach the local SafeDocAI server.'));
      xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'));

      options.signal?.addEventListener('abort', () => xhr.abort(), { once: true });
      xhr.send(file);
    });
  }

  public async getJob(id: string): Promise<IngestionJob> {
    return request<IngestionJob>(`/api/jobs/${id}`, { allowStatuses: [404] });
  }

  public async listJobs(): Promise<IngestionJob[]> {
    return request<IngestionJob[]>('/api/jobs');
  }

  public async cancelJob(id: string): Promise<CancelJobResult> {
    const result = await request<{ result: CancelJobResult }>(`/api/jobs/${id}/cancel`, { method: 'POST' });
    return result.result;
  }

  /** Re-run OCR/field extraction server-side from the stored original bytes. */
  public async reprocessDocument(id: number): Promise<{ status: string; document?: StoredDocument; error?: string }> {
    return request<{ status: string; document?: StoredDocument; error?: string }>(
      `/api/documents/${id}/reprocess`,
      { method: 'POST' }
    );
  }

  /**
   * "Remove from SafeDocAI" contract: server removes the registry row AND purges
   * managed artifacts (original, stage-2 output, understood JSON).
   */
  public async removeDocument(id: number): Promise<{ success: boolean; removedId: number; error?: string }> {
    return request<{ success: boolean; removedId: number; error?: string }>(`/api/documents/${id}`, {
      method: 'DELETE',
      allowStatuses: [404]
    });
  }

  /** Permanent wipe: every document row + managed artifacts. Returns count removed. */
  public async clearAllDocuments(): Promise<number> {
    const result = await request<{ success: boolean; removed: number }>('/api/documents', {
      method: 'DELETE'
    });
    return result.removed || 0;
  }

  /** Re-chunk all success documents server-side (Settings → Rebuild search index). */
  public async rebuildIndex(): Promise<number> {
    const result = await request<{ success: boolean; rebuilt: number }>('/api/index/rebuild', {
      method: 'POST'
    });
    return result.rebuilt || 0;
  }

  /** Real diagnostics computed by the server (SQLite counts, bytes on disk, engine states). */
  public async runDiagnostics(): Promise<RuntimeDiagnostics> {
    return request<RuntimeDiagnostics>('/api/diagnostics');
  }
}

export const db = DocumentRepository.getInstance();
