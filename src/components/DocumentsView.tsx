import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Upload,
  FileText,
  Search,
  Trash2,
  Eye,
  CheckCircle2,
  AlertCircle,
  X,
  Plus,
  RefreshCw,
  RotateCcw
} from 'lucide-react';
import { StoredDocument, IngestionStage } from '../types';
import { DocumentProcessor } from '../utils/documentProcessor';
import { db } from '../utils/storage';
import { MascotRobot } from './MascotArt';

interface Props {
  documents: StoredDocument[];
  onRefreshDocs: () => void | Promise<void>;
  onOpenViewer: (doc: StoredDocument) => void;
}

type UploadStatus = 'active' | 'success' | 'duplicate' | 'failed' | 'cancelled';

interface UploadEntry {
  id: string;
  file_name: string;
  file_size: number;
  status: UploadStatus;
  stage: IngestionStage;
  step: number;
  progress: number;
  detail?: string;
  error?: string;
  job_id?: string;
  document?: StoredDocument;
}

const STEPS = ['Queued', 'Uploading', 'Reading text (OCR)', 'Understanding', 'Indexing', 'Done'];

function statusText(entry: UploadEntry): string {
  switch (entry.status) {
    case 'success':
      return 'Indexed';
    case 'duplicate':
      return 'Already in your library';
    case 'cancelled':
      return 'Cancelled — nothing was stored';
    case 'failed':
      return entry.error || 'Ingestion failed';
    default:
      return entry.detail ? `${STEPS[entry.step]} · ${entry.detail}` : `${STEPS[entry.step]}…`;
  }
}

export const DocumentsView: React.FC<Props> = ({
  documents,
  onRefreshDocs,
  onOpenViewer
}) => {
  const [searchFilter, setSearchFilter] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [uploads, setUploads] = useState<UploadEntry[]>([]);
  const [dragActive, setDragActive] = useState(false);

  const controllers = useRef(new Map<string, AbortController>());
  const filesById = useRef(new Map<string, File>());
  const refreshedIds = useRef(new Set<string>());
  const fileInputRef = useRef<HTMLInputElement>(null);

  const filteredDocs = documents.filter(doc => {
    const matchesSearch = doc.file_name.toLowerCase().includes(searchFilter.toLowerCase()) ||
                          doc.category.toLowerCase().includes(searchFilter.toLowerCase());
    const matchesCategory = categoryFilter === 'all' || doc.category === categoryFilter;
    return matchesSearch && matchesCategory;
  });

  const categories = Array.from(new Set(documents.map(d => d.category)));

  const patch = useCallback(
    (id: string, changes: Partial<UploadEntry> | ((prev: UploadEntry) => Partial<UploadEntry>)) => {
      setUploads(prev =>
        prev.map(entry =>
          entry.id !== id ? entry : { ...entry, ...(typeof changes === 'function' ? changes(entry) : changes) }
        )
      );
    },
    []
  );

  const startUpload = useCallback(
    async (id: string, file: File) => {
      const controller = new AbortController();
      controllers.current.set(id, controller);

      const result = await DocumentProcessor.processDocument(file, {
        signal: controller.signal,
        onProgress: update =>
          patch(id, prev => ({
            stage: update.stage,
            step: Math.max(prev.step, DocumentProcessor.stepForStage(update.stage)),
            progress: Math.max(prev.progress, update.progress),
            detail: update.detail ?? prev.detail,
            job_id: update.job_id ?? prev.job_id
          }))
      });

      controllers.current.delete(id);

      if (result.status === 'success') {
        patch(id, {
          status: 'success',
          stage: 'completed',
          step: STEPS.length - 1,
          progress: 100,
          detail: 'Indexed',
          document: result.document
        });
        if (!refreshedIds.current.has(id)) {
          refreshedIds.current.add(id);
          void onRefreshDocs();
        }
      } else if (result.status === 'duplicate') {
        patch(id, { status: 'duplicate', detail: 'Already in your library', document: result.document });
      } else if (result.status === 'cancelled') {
        patch(id, { status: 'cancelled', detail: undefined });
      } else {
        patch(id, { status: 'failed', error: result.error || 'Ingestion failed.' });
      }
    },
    [onRefreshDocs, patch]
  );

  const handleFiles = useCallback(
    (files: FileList | File[] | null) => {
      if (!files) return;
      const list = Array.from(files);
      if (list.length === 0) return;

      for (const file of list) {
        const id = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
        filesById.current.set(id, file);
        refreshedIds.current.delete(id);
        setUploads(prev => [
          ...prev,
          {
            id,
            file_name: file.name,
            file_size: file.size,
            status: 'active',
            stage: 'queued',
            step: 0,
            progress: 0,
            detail: 'Queued'
          }
        ]);
        void startUpload(id, file);
      }
    },
    [startUpload]
  );

  const cancelEntry = useCallback((entry: UploadEntry) => {
    controllers.current.get(entry.id)?.abort();
    if (entry.job_id) void db.cancelJob(entry.job_id).catch(() => {});
  }, []);

  const retryEntry = useCallback(
    (entry: UploadEntry) => {
      const file = filesById.current.get(entry.id);
      if (!file) return;
      patch(entry.id, {
        status: 'active',
        stage: 'queued',
        step: 0,
        progress: 0,
        detail: 'Queued',
        error: undefined,
        document: undefined
      });
      void startUpload(entry.id, file);
    },
    [patch, startUpload]
  );

  const clearFinished = () => setUploads(prev => prev.filter(entry => entry.status === 'active'));

  useEffect(
    () => () => {
      for (const controller of controllers.current.values()) controller.abort();
      controllers.current.clear();
    },
    []
  );

  const handleDeleteDocument = async (id: number) => {
    const res = await db.removeDocument(id);
    if (res.success) {
      onRefreshDocs();
    }
  };

  const countOf = (status: UploadStatus) => uploads.filter(entry => entry.status === status).length;
  const activeCount = countOf('active');
  const finishedCount = uploads.length - activeCount;
  const summaryParts: string[] = [];
  if (countOf('success')) summaryParts.push(`${countOf('success')} indexed`);
  if (countOf('duplicate')) summaryParts.push(`${countOf('duplicate')} duplicate`);
  if (countOf('failed')) summaryParts.push(`${countOf('failed')} failed`);
  if (countOf('cancelled')) summaryParts.push(`${countOf('cancelled')} cancelled`);
  const summary = finishedCount > 0 && activeCount === 0 ? summaryParts.join(', ') : null;

  return (
    <div className="space-y-6 select-none">
      {/* Upload Dropzone */}
      <div
        onDragOver={e => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={e => {
          e.preventDefault();
          setDragActive(false);
        }}
        onDrop={e => {
          e.preventDefault();
          setDragActive(false);
          handleFiles(e.dataTransfer.files);
        }}
        className={`rounded-3xl border-2 border-dashed p-8 text-center transition-all relative overflow-hidden group ${
          dragActive ? 'border-[#7541DA] bg-[#F5EFFF]' : 'border-[#D9CCFF] bg-white hover:border-[#7541DA]'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.jpg,.jpeg,.png"
          onChange={e => {
            handleFiles(e.target.files);
            e.target.value = '';
          }}
          className="hidden"
        />

        <div className="max-w-md mx-auto space-y-3">
          <div className="w-14 h-14 rounded-2xl bg-[#F5EFFF] text-[#7541DA] flex items-center justify-center mx-auto group-hover:scale-110 transition-transform">
            <Upload size={28} />
          </div>

          <h3 className="font-black text-lg text-[#281238]">
            {dragActive ? 'Drop to add to your library' : 'Drag & Drop your documents here or click to browse'}
          </h3>

          <p className="text-xs text-[#2A1E39]/60">
            Supported formats: <strong className="text-[#7541DA]">PDF, JPG, JPEG, PNG</strong> (Max 50 MB each) · multiple files supported
          </p>

          <div className="flex items-center justify-center gap-3 pt-2">
            <button
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-xs font-bold bg-[#7541DA] text-white hover:bg-[#8B42E8] shadow-sm shadow-[#7541DA]/20 transition-all cursor-pointer"
            >
              <Plus size={15} />
              <span>Select Files</span>
            </button>
          </div>
        </div>
      </div>

      {/* Ingestion queue: one row per file, one shared poller */}
      <div aria-live="polite" aria-atomic="false" className="space-y-3">
        {uploads.map(entry => {
          const terminal = entry.status !== 'active';
          return (
            <div
              key={entry.id}
              className={`p-4 rounded-2xl border shadow-xs space-y-2.5 bg-white ${
                terminal && entry.status === 'failed' ? 'border-red-200' : 'border-[#D9CCFF]'
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-2.5 min-w-0">
                  {entry.status === 'active' ? (
                    <RefreshCw size={16} className="text-[#7541DA] animate-spin shrink-0" />
                  ) : entry.status === 'success' ? (
                    <CheckCircle2 size={16} className="text-emerald-600 shrink-0" />
                  ) : entry.status === 'duplicate' ? (
                    <CheckCircle2 size={16} className="text-[#7541DA] shrink-0" />
                  ) : (
                    <AlertCircle size={16} className="text-red-600 shrink-0" />
                  )}
                  <div className="min-w-0">
                    <p className="text-xs font-bold text-[#281238] truncate">{entry.file_name}</p>
                    <p
                      className={`text-[10px] truncate ${
                        entry.status === 'failed' ? 'text-red-700' : 'text-[#2A1E39]/60'
                      }`}
                    >
                      {statusText(entry)}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  {entry.status === 'active' && (
                    <button
                      onClick={() => cancelEntry(entry)}
                      className="px-2.5 py-1 rounded-lg text-xs font-bold bg-red-50 text-red-700 border border-red-200 hover:bg-red-100"
                    >
                      Cancel
                    </button>
                  )}
                  {entry.status === 'failed' && filesById.current.has(entry.id) && (
                    <button
                      onClick={() => retryEntry(entry)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-bold bg-[#F5EFFF] text-[#7541DA] border border-[#D9CCFF] hover:bg-[#EDE3FF]"
                    >
                      <RotateCcw size={12} /> Retry
                    </button>
                  )}
                  {(entry.status === 'success' || entry.status === 'duplicate') && entry.document && (
                    <button
                      onClick={() => onOpenViewer(entry.document!)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-bold bg-[#F5EFFF] text-[#7541DA] border border-[#D9CCFF] hover:bg-[#EDE3FF]"
                    >
                      <Eye size={12} /> View
                    </button>
                  )}
                </div>
              </div>

              <ol className="grid grid-cols-6 gap-1" aria-label={`Ingestion stages for ${entry.file_name}`}>
                {STEPS.map((label, index) => {
                  const done = entry.status === 'success' || entry.step > index;
                  const current = entry.status === 'active' && entry.step === index;
                  return (
                    <li key={label} className="flex flex-col items-center gap-1 text-center">
                      <span
                        aria-hidden
                        className={`h-1.5 w-full max-w-6 rounded-full ${
                          done ? 'bg-emerald-400' : current ? 'bg-[#7541DA] animate-pulse' : 'bg-[#E6DEFF]'
                        }`}
                      />
                      <span
                        className={`text-[9px] leading-tight ${
                          current
                            ? 'text-[#7541DA] font-bold'
                            : done
                              ? 'text-emerald-700'
                              : 'text-[#2A1E39]/40'
                        }`}
                      >
                        {label}
                      </span>
                    </li>
                  );
                })}
              </ol>

              <div
                className="w-full bg-[#F5EFFF] h-2 rounded-full overflow-hidden"
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={entry.progress}
                aria-label={`${entry.file_name} progress`}
              >
                <div
                  className={`h-full transition-all duration-200 ${
                    entry.status === 'failed'
                      ? 'bg-red-400'
                      : 'bg-gradient-to-r from-[#7541DA] to-[#8B42E8]'
                  }`}
                  style={{ width: `${Math.max(2, entry.progress)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* Batch summary */}
      {summary && (
        <div className="p-3.5 rounded-2xl bg-emerald-50 border border-emerald-200 text-xs text-emerald-900 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <CheckCircle2 size={16} className="text-emerald-600 shrink-0" />
            <span>{summary}</span>
          </div>
          <button
            onClick={clearFinished}
            className="text-emerald-700 hover:text-emerald-900 p-1"
            title="Dismiss finished uploads"
            aria-label="Dismiss finished uploads"
          >
            <X size={14} />
          </button>
        </div>
      )}

      {/* Document Library Filter Bar */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-3 bg-white p-4 rounded-2xl border border-[#D9CCFF]/50 shadow-xs">
        <div className="relative w-full sm:w-72">
          <Search size={16} className="absolute left-3 top-2.5 text-[#2A1E39]/40" />
          <input
            type="text"
            value={searchFilter}
            onChange={e => setSearchFilter(e.target.value)}
            placeholder="Search by filename or category..."
            className="w-full pl-9 pr-3 py-1.5 text-xs bg-[#FBF8FF] border border-[#D9CCFF] rounded-xl text-[#281238] outline-hidden focus:border-[#7541DA]"
          />
        </div>

        <div className="flex items-center gap-2 w-full sm:w-auto">
          <span className="text-xs text-[#2A1E39]/60 shrink-0">Category:</span>
          <select
            value={categoryFilter}
            onChange={e => setCategoryFilter(e.target.value)}
            className="text-xs bg-[#FBF8FF] border border-[#D9CCFF] text-[#281238] font-semibold rounded-xl px-3 py-1.5 outline-hidden"
          >
            <option value="all">All Categories ({documents.length})</option>
            {categories.map(c => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Documents Grid */}
      {filteredDocs.length === 0 ? (
        <div className="bg-white rounded-3xl border border-[#D9CCFF]/60 p-12 text-center flex flex-col items-center">
          <MascotRobot size={90} mood="search" className="mb-2" />
          <h4 className="font-extrabold text-base text-[#281238]">
            No matching documents found
          </h4>
          <p className="text-xs text-[#2A1E39]/60 mt-1 mb-4">
            Try adjusting your search filter or upload a new file.
          </p>
          <button
            onClick={() => { setSearchFilter(''); setCategoryFilter('all'); }}
            className="text-xs font-bold text-[#7541DA] hover:underline"
          >
            Clear Filters
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {filteredDocs.map(doc => (
            <div
              key={doc.id}
              onClick={() => onOpenViewer(doc)}
              className="bg-white rounded-2xl border border-[#D9CCFF]/70 hover:border-[#7541DA] p-5 shadow-xs hover:shadow-md transition-all cursor-pointer flex flex-col justify-between group"
            >
              <div>
                <div className="flex items-start justify-between gap-2 mb-3">
                  <div className="w-10 h-10 rounded-xl bg-[#F5EFFF] text-[#7541DA] flex items-center justify-center shrink-0 border border-[#D9CCFF]/50 group-hover:bg-[#7541DA] group-hover:text-white transition-colors">
                    <FileText size={20} />
                  </div>
                  <span className="text-[10px] font-semibold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded-full border border-emerald-200 flex items-center gap-1">
                    <CheckCircle2 size={10} /> Indexed
                  </span>
                </div>

                <h4 className="font-bold text-sm text-[#281238] truncate group-hover:text-[#7541DA] transition-colors mb-1">
                  {doc.file_name}
                </h4>

                <p className="text-xs text-[#2A1E39]/60 mb-3">
                  {doc.category}
                </p>

                {/* Extracted Fields Preview */}
                <div className="space-y-1 mb-3">
                  {doc.fields?.slice(0, 2).map(f => (
                    <div key={f.id} className="text-[11px] flex items-center justify-between bg-[#FBF8FF] px-2 py-1 rounded-lg border border-[#D9CCFF]/40">
                      <span className="text-[#2A1E39]/60">{f.display_label}:</span>
                      <span className="font-bold text-[#281238] truncate max-w-[120px]">{f.field_value}</span>
                    </div>
                  ))}
                  {(doc.fields?.length || 0) > 2 && (
                    <p className="text-[10px] text-[#7541DA] font-semibold text-right">
                      +{(doc.fields?.length || 0) - 2} more fields
                    </p>
                  )}
                </div>
              </div>

              {/* Card Footer */}
              <div className="pt-3 border-t border-[#D9CCFF]/40 flex items-center justify-between text-[11px] text-[#2A1E39]/50">
                <span>{(doc.file_size_bytes / 1024).toFixed(0)} KB · {doc.page_count} pg</span>
                <div className="flex items-center gap-1">
                  <button
                    onClick={e => {
                      e.stopPropagation();
                      onOpenViewer(doc);
                    }}
                    className="p-1.5 rounded-lg text-[#7541DA] hover:bg-[#F5EFFF]"
                    title="Inspect document & evidence"
                  >
                    <Eye size={15} />
                  </button>
                  <button
                    onClick={e => {
                      e.stopPropagation();
                      handleDeleteDocument(doc.id);
                    }}
                    className="p-1.5 rounded-lg text-[#2A1E39]/40 hover:text-red-600 hover:bg-red-50"
                    title="Remove from SafeDocAI"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
