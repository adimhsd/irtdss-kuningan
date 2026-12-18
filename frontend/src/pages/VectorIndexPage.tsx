import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Database,
  Play,
  RefreshCw,
  Search,
  FileText,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Clock,
  Cpu,
  HardDrive,
  ShieldCheck,
  Loader2,
  Lock,
} from "lucide-react";
import { api } from "../api/client";
import type { VectorIndexDocStatus } from "../api/types";
import { PdfViewerModal } from "../components/PdfViewerModal";

const QUICK_SEARCH_PRESETS = [
  "KSK Cibingbin longsor Pasal 32",
  "aplikasi DTW elektronik pariwisata",
  "destinasi pariwisata berkelanjutan indikator lingkungan",
  "RIPPARKAB koridor strategis Kuningan",
];

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatUtcShort(ts: string | null): string {
  if (!ts) return "-";
  return ts.replace("T", " ").replace("Z", " UTC");
}

function renderStatusBadge(doc: VectorIndexDocStatus) {
  if (doc.status === "indexed") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800">
        <CheckCircle2 className="h-3.5 w-3.5" />
        Selesai
      </span>
    );
  }
  if (doc.status === "indexing") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-semibold text-sky-800">
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
        Sedang Diindeks
      </span>
    );
  }
  if (doc.status === "failed") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2.5 py-0.5 text-[11px] font-semibold text-rose-800">
        <XCircle className="h-3.5 w-3.5" />
        Gagal
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-700">
      <Clock className="h-3.5 w-3.5" />
      Belum Diindeks
    </span>
  );
}

interface Props {
  publicDemoMode?: boolean;
}

export function VectorIndexPage({ publicDemoMode = false }: Props) {
  const qc = useQueryClient();
  const [trackedJobId, setTrackedJobId] = useState<string | null>(null);
  const [actionErr, setActionErr] = useState<string | null>(null);

  const [queryText, setQueryText] = useState("KSK Cibingbin longsor Pasal 32");
  const [retrievalMode, setRetrievalMode] = useState<"hybrid" | "dense" | "bm25">("hybrid");
  const [filenameFilter, setFilenameFilter] = useState<string>("");
  const [topK, setTopK] = useState<number>(5);
  const [includeCorpus, setIncludeCorpus] = useState<boolean>(false);

  const [pdfModal, setPdfModal] = useState<{
    filename: string;
    title: string;
    section: string;
    page?: number | null;
  } | null>(null);

  const statusQ = useQuery({
    queryKey: ["vector-index-status"],
    queryFn: api.getVectorIndexStatus,
    refetchInterval: (q) => (q.state.data?.busy ? 1200 : false),
  });

  const activeJobId = trackedJobId || statusQ.data?.active_job?.job_id || null;

  const jobQ = useQuery({
    queryKey: ["vector-index-job", activeJobId],
    queryFn: () => api.getVectorIndexJob(activeJobId!),
    enabled: Boolean(activeJobId),
    refetchInterval: (q) => {
      const st = q.state.data?.status;
      return st === "pending" || st === "running" ? 800 : false;
    },
  });

  useEffect(() => {
    const st = jobQ.data?.status;
    if (st && st !== "pending" && st !== "running") {
      void qc.invalidateQueries({ queryKey: ["vector-index-status"] });
      void qc.invalidateQueries({ queryKey: ["health"] });
    }
  }, [jobQ.data?.status, qc]);

  const buildAllMut = useMutation({
    mutationFn: (force: boolean) => api.startVectorIndexBuild({ filenames: null, force }),
    onSuccess: (job) => {
      setActionErr(null);
      setTrackedJobId(job.job_id);
      void qc.invalidateQueries({ queryKey: ["vector-index-status"] });
    },
    onError: (err) => setActionErr(err instanceof Error ? err.message : String(err)),
  });

  const buildSingleMut = useMutation({
    mutationFn: ({ filename, force }: { filename: string; force: boolean }) =>
      api.startVectorIndexBuildSingle(filename, force),
    onSuccess: (job) => {
      setActionErr(null);
      setTrackedJobId(job.job_id);
      void qc.invalidateQueries({ queryKey: ["vector-index-status"] });
    },
    onError: (err) => setActionErr(err instanceof Error ? err.message : String(err)),
  });

  const searchMut = useMutation({
    mutationFn: api.searchVectorIndex,
    onError: (err) => setActionErr(err instanceof Error ? err.message : String(err)),
  });

  const stats = statusQ.data?.stats;
  const docs = statusQ.data?.documents || [];
  const displayedJob = jobQ.data || statusQ.data?.active_job || statusQ.data?.latest_job || null;
  const isJobRunning =
    Boolean(statusQ.data?.busy) ||
    displayedJob?.status === "pending" ||
    displayedJob?.status === "running" ||
    buildAllMut.isPending ||
    buildSingleMut.isPending;

  const handleSearch = () => {
    if (!queryText.trim()) return;
    setActionErr(null);
    searchMut.mutate({
      query: queryText.trim(),
      top_k: topK,
      filename: filenameFilter || null,
      retrieval_mode: retrievalMode,
      include_policy_corpus: includeCorpus,
    });
  };

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Database className="h-5 w-5 text-teal-700" />
              <h2 className="text-base font-bold text-slate-900">
                Indeks Vektor Dokumen (5 PDF Peraturan Resmi JDIH BPK &amp; Kemenparekraf)
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-600">
              Mengubah seluruh halaman teks 5 berkas PDF peraturan menjadi potongan terstruktur (chunk 500-800 token dengan nomor halaman dan deteksi Pasal), menyematkan vektor di CPU (<code>multilingual-e5-base</code>, 768 dimensi), serta menyimpannya ke FAISS dan SQLite tanpa menyentuh VRAM GPU Ollama.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {publicDemoMode ? (
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
                <Lock className="h-3.5 w-3.5 text-slate-500" />
                Pembaruan Indeks Terkunci (Admin)
              </span>
            ) : (
              <>
                <button
                  onClick={() => buildAllMut.mutate(false)}
                  disabled={isJobRunning}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  Bangun Semua
                </button>
                <button
                  onClick={() => buildAllMut.mutate(true)}
                  disabled={isJobRunning}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-900 hover:bg-amber-100 disabled:opacity-50"
                  title="Paksa ekstraksi dan embedding ulang seluruh 5 PDF walaupun hash berkas tidak berubah"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Bangun Ulang Semua
                </button>
              </>
            )}
            <button
              onClick={() => void statusQ.refetch()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Muat Ulang Status
            </button>
          </div>
        </div>

        {actionErr && (
          <div className="rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-xs text-rose-900">
            <strong>Pemberitahuan Indeks:</strong> {actionErr}
          </div>
        )}

        {displayedJob && (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-bold text-slate-900">Progres Pembangunan ({displayedJob.job_id})</span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                    displayedJob.status === "completed"
                      ? "bg-emerald-100 text-emerald-800"
                      : displayedJob.status === "failed" || displayedJob.status === "completed_with_warnings"
                      ? "bg-amber-100 text-amber-900"
                      : "bg-sky-100 text-sky-800"
                  }`}
                >
                  {displayedJob.status}
                </span>
              </div>
              <span className="font-semibold text-slate-700">
                {displayedJob.completed_files}/{displayedJob.total_files} dokumen ({displayedJob.progress_pct.toFixed(1)}%)
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
              <div
                className={`h-full transition-all duration-300 ${
                  displayedJob.status === "failed" ? "bg-rose-600" : "bg-teal-700"
                }`}
                style={{ width: `${Math.max(2, Math.min(100, displayedJob.progress_pct))}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-700">{displayedJob.message}</div>
            {displayedJob.results.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {displayedJob.results.map((r) => (
                  <span
                    key={r.filename}
                    className={`rounded border px-2 py-0.5 text-[11px] ${
                      r.action === "indexed"
                        ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                        : r.action === "skipped_unchanged"
                        ? "border-slate-200 bg-white text-slate-700"
                        : "border-rose-200 bg-rose-50 text-rose-800"
                    }`}
                  >
                    {r.filename.slice(0, 18)}...: {r.action} ({r.chunk_count} chunk)
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* KPI Index Statistics */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
          <div className="text-[11px] font-medium text-slate-500">Total Vektor Aktif (FAISS)</div>
          <div className="mt-1 text-2xl font-extrabold text-slate-900">{stats?.total_vectors ?? 32}</div>
          <div className="mt-0.5 text-[11px] text-slate-600">
            {stats?.policy_corpus_documents ?? 32} korpus ringkas + {stats?.pdf_chunk_count ?? 0} chunk PDF
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
          <div className="flex items-center gap-1 text-[11px] font-medium text-slate-500">
            <Cpu className="h-3.5 w-3.5 text-teal-700" />
            Model Embedding &amp; Dimensi
          </div>
          <div className="mt-1 truncate text-sm font-bold text-slate-900" title={stats?.embedding_model}>
            multilingual-e5-base
          </div>
          <div className="mt-1 text-[11px] text-slate-600">
            Dimensi: <strong>{stats?.embedding_dim ?? 768}</strong> | Perangkat: <strong>CPU-only</strong>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
          <div className="flex items-center gap-1 text-[11px] font-medium text-slate-500">
            <HardDrive className="h-3.5 w-3.5 text-teal-700" />
            Berkas Indeks Persisten
          </div>
          <div className="mt-1 text-xl font-extrabold text-slate-900">
            {formatBytes(stats?.faiss_file_size_bytes ?? 0)}
          </div>
          <div className="mt-0.5 truncate text-[11px] text-slate-600" title={stats?.faiss_file_path}>
            {stats?.faiss_file_exists ? "data/vector_index/pdf_chunks.faiss" : "Belum ditulis ke disk"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
          <div className="text-[11px] font-medium text-slate-500">Cakupan 5 PDF Resmi</div>
          <div className="mt-1 text-2xl font-extrabold text-teal-800">
            {stats?.indexed_documents_count ?? 0}/{stats?.total_allowed_documents ?? 5}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-600">
            {stats?.total_text_pages_indexed ?? 0}/{stats?.total_pages_indexed ?? 0} halaman berteks
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
          <div className="flex items-center gap-1 text-[11px] font-medium text-slate-500">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-700" />
            Kepatuhan &amp; Proteksi VRAM
          </div>
          <div className="mt-1 text-sm font-bold text-emerald-800">0 Teks Google Maps</div>
          <div className="mt-1 text-[11px] text-slate-600">
            contains_google_text=false | VRAM 8 GB bebas untuk Ollama
          </div>
        </div>
      </div>

      {/* 5 Allowlist PDF Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              Status Vektorisasi per Dokumen (Allowlist 5 PDF)
            </h3>
            <p className="text-[11px] text-slate-600">
              Pembaruan bersifat idempoten berdasarkan hash SHA-256: berkas yang hash-nya tidak berubah akan dilewati otomatis kecuali memakai tombol Bangun Ulang.
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-xs">
            <thead className="bg-slate-50 text-left text-[11px] font-bold text-slate-700">
              <tr>
                <th className="px-3 py-2">Dokumen Peraturan &amp; Prefix</th>
                <th className="px-3 py-2">Status Indeks</th>
                <th className="px-3 py-2 text-right">Halaman</th>
                <th className="px-3 py-2 text-right">Chunk</th>
                <th className="px-3 py-2">Hash SHA-256 &amp; Waktu</th>
                <th className="px-3 py-2 text-right">Aksi</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {docs.map((doc) => (
                <tr key={doc.filename} className="align-top hover:bg-slate-50/70">
                  <td className="px-3 py-2.5 max-w-md space-y-1">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="rounded bg-teal-50 px-1.5 py-0.5 text-[10px] font-bold text-teal-800 border border-teal-200">
                        {doc.doc_prefix}
                      </span>
                      <span className="font-semibold text-slate-900">{doc.short_label}</span>
                    </div>
                    <div className="text-[11px] text-slate-600">{doc.title}</div>
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-slate-500">
                      <code className="rounded bg-slate-100 px-1 py-0.5">{doc.filename}</code>
                      <span className="whitespace-nowrap">({formatBytes(doc.size_bytes)})</span>
                      {doc.exists && (
                        <button
                          onClick={() =>
                            setPdfModal({
                              filename: doc.filename,
                              title: doc.title,
                              section: "Dokumen Lengkap",
                              page: 1,
                            })
                          }
                          className="inline-flex items-center gap-1 whitespace-nowrap font-semibold text-blue-700 hover:underline"
                        >
                          <FileText className="h-3 w-3" /> Lihat PDF
                        </button>
                      )}
                    </div>
                  </td>

                  <td className="px-3 py-2.5 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {renderStatusBadge(doc)}
                      {doc.hash_changed && (
                        <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-900">
                          Hash Berubah
                        </span>
                      )}
                    </div>
                    {(doc.error_message || doc.warning_message) && (
                      <div
                        className={`rounded border px-2 py-1 text-[11px] ${
                          doc.status === "failed"
                            ? "border-rose-200 bg-rose-50 text-rose-900"
                            : "border-amber-200 bg-amber-50 text-amber-900"
                        }`}
                      >
                        <span className="inline-flex items-center gap-1 font-semibold">
                          <AlertTriangle className="h-3 w-3 shrink-0" />
                          {doc.status === "failed" ? "Peringatan Scan / Gagal:" : "Catatan Halaman:"}
                        </span>{" "}
                        {doc.error_message || doc.warning_message}
                      </div>
                    )}
                  </td>

                  <td className="px-3 py-2.5 text-right whitespace-nowrap">
                    {doc.page_count > 0 ? (
                      <div>
                        <div className="font-semibold text-slate-900">
                          {doc.text_page_count} / {doc.page_count}
                        </div>
                        <div className="text-[10px] text-slate-500">teks / total</div>
                      </div>
                    ) : (
                      <span className="text-slate-400">-</span>
                    )}
                  </td>

                  <td className="px-3 py-2.5 text-right whitespace-nowrap">
                    <div className="font-bold text-slate-900">{doc.chunk_count}</div>
                    {doc.total_tokens > 0 && (
                      <div className="text-[10px] text-slate-500">~{doc.total_tokens.toLocaleString("id-ID")} token</div>
                    )}
                  </td>

                  <td className="px-3 py-2.5 whitespace-nowrap">
                    <div
                      className="font-mono text-[11px] text-slate-700"
                      title={doc.current_sha256 || doc.file_sha256 || ""}
                    >
                      {doc.file_sha256 ? `${doc.file_sha256.slice(0, 12)}...` : "-"}
                    </div>
                    <div className="text-[10px] text-slate-500">{formatUtcShort(doc.last_indexed_at_utc)}</div>
                  </td>

                  <td className="px-3 py-2.5 text-right whitespace-nowrap space-x-1.5">
                    {publicDemoMode ? (
                      <span className="inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-medium text-slate-500">
                        <Lock className="h-3 w-3" /> Baca-Saja
                      </span>
                    ) : (
                      <>
                        <button
                          onClick={() => buildSingleMut.mutate({ filename: doc.filename, force: false })}
                          disabled={isJobRunning || !doc.exists}
                          className="rounded-lg bg-teal-700 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-teal-800 disabled:opacity-45"
                        >
                          Bangun Indeks
                        </button>
                        <button
                          onClick={() => buildSingleMut.mutate({ filename: doc.filename, force: true })}
                          disabled={isJobRunning || !doc.exists}
                          className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-45"
                        >
                          Bangun Ulang
                        </button>
                      </>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Quick Vector Search Box */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              Uji Pencarian Cepat Indeks Vektor (Top-K Chunk &amp; Skor)
            </h3>
            <p className="text-[11px] text-slate-600">
              Menguji pencarian semantik FAISS + BM25 langsung ke potongan pasal 5 PDF sebelum dipakai oleh Asisten Kebijakan RAG.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {QUICK_SEARCH_PRESETS.map((q) => (
              <button
                key={q}
                onClick={() => setQueryText(q)}
                className="rounded-full border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-medium text-teal-800 hover:bg-teal-100"
              >
                {q}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-2.5 md:grid-cols-12 text-xs">
          <div className="md:col-span-5">
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") handleSearch();
              }}
              placeholder="Ketik kueri pencarian isi PDF peraturan..."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-teal-600 focus:outline-none"
            />
          </div>
          <div className="md:col-span-3">
            <select
              value={filenameFilter}
              onChange={(e) => setFilenameFilter(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
            >
              <option value="">Semua 5 PDF Resmi</option>
              {docs.map((d) => (
                <option key={d.filename} value={d.filename}>
                  {d.short_label}
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-2">
            <select
              value={retrievalMode}
              onChange={(e) => setRetrievalMode(e.target.value as "hybrid" | "dense" | "bm25")}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
            >
              <option value="hybrid">Hybrid (RRF)</option>
              <option value="dense">Dense FAISS CPU</option>
              <option value="bm25">BM25 Saja</option>
            </select>
          </div>
          <div className="md:col-span-1">
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white px-2 py-2 text-xs"
            >
              <option value={3}>Top 3</option>
              <option value={5}>Top 5</option>
              <option value={10}>Top 10</option>
            </select>
          </div>
          <div className="md:col-span-1">
            <button
              onClick={handleSearch}
              disabled={searchMut.isPending}
              className="inline-flex w-full items-center justify-center gap-1 rounded-lg bg-teal-700 px-3 py-2 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
            >
              <Search className="h-3.5 w-3.5" />
              Cari
            </button>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 text-[11px] text-slate-700">
          <input
            type="checkbox"
            checked={includeCorpus}
            disabled={Boolean(filenameFilter)}
            onChange={(e) => setIncludeCorpus(e.target.checked)}
            className="rounded border-slate-300 text-teal-700"
          />
          Gabungkan hasil dengan 32 entri korpus kebijakan ringkas (berlaku bila filter PDF disetel ke Semua 5 PDF)
        </label>

        {searchMut.data && (
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="flex items-center justify-between text-[11px] text-slate-600">
              <span>
                Ditemukan <strong>{searchMut.data.total_hits}</strong> potongan relevan ({searchMut.data.retrieval_mode}) dalam{" "}
                <strong>{searchMut.data.elapsed_ms} ms</strong>
              </span>
            </div>

            {searchMut.data.hits.length === 0 ? (
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                Belum ada chunk PDF terindeks atau tidak ada hasil cocok. Klik <strong>Bangun Semua</strong> terlebih dahulu untuk mengekstrak dan mengindeks 5 PDF.
              </div>
            ) : (
              <div className="space-y-2 max-h-96 overflow-y-auto">
                {searchMut.data.hits.map((hit, idx) => (
                  <div key={hit.doc_id} className="rounded-lg border border-slate-200 p-3 text-xs space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-bold text-slate-500">#{idx + 1}</span>
                        <span className="rounded bg-teal-50 px-1.5 py-0.5 font-bold text-teal-800 border border-teal-200">
                          [{hit.doc_id}]
                        </span>
                        {hit.page_label && (
                          <span className="rounded bg-blue-50 px-1.5 py-0.5 font-semibold text-blue-800">
                            {hit.page_label}
                          </span>
                        )}
                        {hit.pasal_label && (
                          <span className="rounded bg-slate-100 px-1.5 py-0.5 font-medium text-slate-700">
                            {hit.pasal_label}
                          </span>
                        )}
                        <span className="font-semibold text-slate-800">{hit.document_ref}</span>
                      </div>
                      <span className="text-[11px] text-slate-500">
                        RRF {hit.rrf_score.toFixed(4)} | Dense {hit.dense_score.toFixed(3)} | BM25 {hit.bm25_score.toFixed(2)}
                        {hit.token_count ? ` | ~${hit.token_count} tok` : ""}
                      </span>
                    </div>
                    <p className="text-slate-700 leading-relaxed whitespace-pre-wrap">{hit.text}</p>
                    {hit.pdf_filename && (
                      <button
                        onClick={() =>
                          setPdfModal({
                            filename: hit.pdf_filename!,
                            title: hit.title || hit.document_ref,
                            section: hit.article_section,
                            page: hit.page_start ?? 1,
                          })
                        }
                        className="inline-flex items-center gap-1 rounded bg-blue-50 px-2 py-1 text-[11px] font-semibold text-blue-800 hover:bg-blue-100"
                      >
                        <FileText className="h-3 w-3" />
                        Buka PDF {hit.page_label ? `(${hit.page_label})` : "Pasal Asli"}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      <PdfViewerModal
        filename={pdfModal?.filename ?? null}
        title={pdfModal?.title}
        articleSection={pdfModal?.section}
        page={pdfModal?.page}
        onClose={() => setPdfModal(null)}
      />
    </div>
  );
}
