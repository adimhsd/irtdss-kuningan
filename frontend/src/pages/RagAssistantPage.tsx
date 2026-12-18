import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Send, FileText, CheckCircle2, AlertTriangle, ShieldAlert, Cpu, Lock, Cloud } from "lucide-react";
import { api, streamRagQuery } from "../api/client";
import type {
  CitationStatus,
  KecamatanProfile,
  RagHit,
  RagRoute,
  RelevanceStatus,
  TelemetryResult,
  VerificationResult,
} from "../api/types";
import { PdfViewerModal } from "../components/PdfViewerModal";

interface Props {
  initialDestId: string;
  publicDemoMode?: boolean;
}

const PRESET_QUESTIONS = [
  {
    label: "Potensi Wisata Paling Sedikit",
    destId: "",
    q: "Kecamatan mana yang paling sedikit memiliki potensi wisata?",
  },
  {
    label: "Prioritas Pemerataan Cibingbin",
    destId: "KEC_CIBINGBIN",
    q: "Mengapa Cibingbin perlu menjadi prioritas pemerataan pengembangan wisata?",
  },
  {
    label: "Daya Dukung & TNGC Utara",
    destId: "KEC_JALAKSANA",
    q: "Bagaimana pengendalian daya dukung wisata dan konservasi TNGC di Jalaksana serta risiko penurunan okupansi hotel?",
  },
  {
    label: "Dasar Hukum SIMPARDA & UMKM",
    destId: "",
    q: "Ketentuan peraturan daerah apa yang mewajibkan SIMPARDA dan pencadangan usaha UMKM pariwisata?",
  },
];

const ROUTE_META: Record<RagRoute, { label: string; cls: string }> = {
  analytic_mcdm: { label: "Analitik MCDM", cls: "bg-indigo-100 text-indigo-800" },
  policy_rag: { label: "Kebijakan RAG", cls: "bg-sky-100 text-sky-800" },
  hybrid_analytic_policy: { label: "Hibrida Analitik + Kebijakan", cls: "bg-teal-100 text-teal-800" },
  out_of_scope: { label: "Di Luar Cakupan", cls: "bg-rose-100 text-rose-900" },
};

const CITATION_META: Record<CitationStatus, { label: string; cls: string }> = {
  CITATIONS_VALID: { label: "Sitasi Valid", cls: "bg-emerald-100 text-emerald-800" },
  CITATIONS_PARTIAL: { label: "Sitasi Parsial", cls: "bg-amber-100 text-amber-900" },
  CITATIONS_MISSING: { label: "Sitasi Belum Lengkap", cls: "bg-amber-100 text-amber-900" },
  CITATIONS_HALLUCINATED: { label: "Sitasi Asing", cls: "bg-rose-100 text-rose-900" },
  NOT_APPLICABLE: { label: "Sitasi Tidak Berlaku", cls: "bg-slate-100 text-slate-700" },
};

const RELEVANCE_META: Record<RelevanceStatus, { label: string; cls: string }> = {
  RELEVANT: { label: "Relevan", cls: "bg-emerald-100 text-emerald-800" },
  PARTIALLY_RELEVANT: { label: "Cukup Relevan", cls: "bg-amber-100 text-amber-900" },
  LOW_RELEVANCE: { label: "Relevansi Rendah", cls: "bg-rose-100 text-rose-900" },
  INSUFFICIENT_EVIDENCE: { label: "Bukti Tidak Cukup (Abstain)", cls: "bg-rose-100 text-rose-900" },
};

export function RagAssistantPage({ initialDestId, publicDemoMode = false }: Props) {
  const [destId, setDestId] = useState(initialDestId || "KEC_CIBINGBIN");
  const [mode, setMode] = useState<"strict_retrieval" | "slm_synthesis">("strict_retrieval");
  const [provider, setProvider] = useState<"ollama" | "openai">("ollama");
  const [model, setModel] = useState("llama3.2:3b");
  const [retrievalMode, setRetrievalMode] = useState<"hybrid" | "hybrid_rerank" | "bm25" | "dense">("hybrid_rerank");
  const [topK, setTopK] = useState(5);
  const [question, setQuestion] = useState("Mengapa Cibingbin perlu menjadi prioritas pemerataan pengembangan wisata?");
  const initializedFromServer = useRef(false);

  const [streaming, setStreaming] = useState(false);
  const [answer, setAnswer] = useState("");
  const [hits, setHits] = useState<RagHit[]>([]);
  const [destProfile, setDestProfile] = useState<KecamatanProfile | null>(null);
  const [retrievalMs, setRetrievalMs] = useState<number | null>(null);
  const [routeInfo, setRouteInfo] = useState<{
    route?: RagRoute;
    route_reason?: string;
    abstained?: boolean;
    relevance_status?: RelevanceStatus;
  } | null>(null);
  const [verification, setVerification] = useState<VerificationResult | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [pdfModal, setPdfModal] = useState<{
    filename: string;
    title: string;
    section: string;
    page?: number | null;
  } | null>(null);

  useEffect(() => {
    if (initialDestId) setDestId(initialDestId);
  }, [initialDestId]);

  const overviewQ = useQuery({ queryKey: ["analytics-overview"], queryFn: api.getAnalyticsOverview });
  const modelsQ = useQuery({ queryKey: ["rag-models"], queryFn: api.getRagModels });
  const pdfsQ = useQuery({ queryKey: ["policy-pdfs"], queryFn: api.getPolicyPdfs });

  const openaiConfigured = Boolean(modelsQ.data?.openai_configured);
  const openaiDisabledReason = modelsQ.data?.openai_disabled_reason;
  const llmSynthesisAllowed = modelsQ.data ? Boolean(modelsQ.data.llm_synthesis_enabled) : !publicDemoMode;
  const openaiAllowed = Boolean(modelsQ.data?.openai_enabled ?? !publicDemoMode) && openaiConfigured;
  const ollamaAllowed = Boolean(modelsQ.data?.ollama_enabled ?? !publicDemoMode);
  const allModels = modelsQ.data?.models || [];
  const providerModels = allModels.filter((m) => m.provider === provider);

  useEffect(() => {
    if (!modelsQ.data || initializedFromServer.current) return;
    initializedFromServer.current = true;
    const nextMode =
      modelsQ.data.llm_synthesis_enabled === false
        ? "strict_retrieval"
        : modelsQ.data.default_rag_mode || "strict_retrieval";
    setMode(nextMode);
    const active =
      modelsQ.data.active_provider === "openai" &&
      modelsQ.data.openai_configured &&
      modelsQ.data.openai_enabled !== false
        ? "openai"
        : "ollama";
    setProvider(active);
    setModel(active === "openai" ? modelsQ.data.openai_default_model : modelsQ.data.ollama_default_model);
  }, [modelsQ.data]);

  useEffect(() => {
    if (!llmSynthesisAllowed && mode !== "strict_retrieval") {
      setMode("strict_retrieval");
    }
  }, [llmSynthesisAllowed, mode]);

  const handleProviderChange = (nextProv: "ollama" | "openai") => {
    if (nextProv === "openai" && !openaiAllowed) return;
    if (nextProv === "ollama" && !ollamaAllowed) return;
    setProvider(nextProv);
    if (nextProv === "openai") {
      setModel(modelsQ.data?.openai_default_model || "gpt-4o-mini");
    } else {
      setModel(modelsQ.data?.ollama_default_model || "llama3.2:3b");
    }
  };

  const handleAsk = async () => {
    if (!question.trim() || streaming) return;
    setStreaming(true);
    setAnswer("");
    setHits([]);
    setDestProfile(null);
    setRetrievalMs(null);
    setRouteInfo(null);
    setVerification(null);
    setTelemetry(null);
    setErrorMsg(null);

    try {
      await streamRagQuery(
        {
          question: question.trim(),
          destination_id: destId || null,
          mode,
          provider: mode === "slm_synthesis" ? provider : null,
          model: mode === "slm_synthesis" ? model : null,
          retrieval_mode: retrievalMode,
          top_k: topK,
        },
        {
          onRetrieval: (data) => {
            setDestProfile(data.destination_profile);
            setHits(data.retrieved_hits);
            setRetrievalMs(data.retrieval_ms);
            setRouteInfo({
              route: data.route,
              route_reason: data.route_reason,
              abstained: data.abstained,
              relevance_status: data.relevance_status,
            });
          },
          onToken: (delta) => setAnswer((prev) => prev + delta),
          onVerification: (ver) => {
            setVerification(ver);
            setRouteInfo((prev) => ({
              route: ver.route ?? prev?.route,
              route_reason: ver.route_reason ?? prev?.route_reason,
              abstained: ver.abstained ?? prev?.abstained,
              relevance_status: ver.relevance_status ?? prev?.relevance_status,
            }));
            if (ver.normalized_answer) {
              setAnswer(ver.normalized_answer);
            }
          },
          onDone: (tel) => setTelemetry(tel),
          onError: (err) => {
            setErrorMsg(err.message);
            if (err.fallback_summary && !err.fallback_streamed) {
              setAnswer(err.fallback_summary);
            }
          },
        }
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setStreaming(false);
    }
  };

  const openDocPdf = (hit: RagHit) => {
    if (!hit.pdf_filename) return;
    setPdfModal({
      filename: hit.pdf_filename,
      title: hit.title || hit.document_ref,
      section: hit.article_section,
      page: hit.page_start ?? null,
    });
  };

  const totalTokens = telemetry?.total_tokens ?? ((telemetry?.prompt_eval_count || 0) + (telemetry?.eval_count || 0));

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900">Asisten Kebijakan Pariwisata (Dual-Mode RAG + Penampil PDF)</h2>
            <p className="text-xs text-slate-600">
              Menggabungkan korpus 32 regulasi resmi dan chunk terindeks 5 PDF peraturan (Perbup 90/2020, Perda 26/2011, Perda 2/2013, Perbup 31/2020, Permenparekraf 9/2021) dengan pilihan Ollama Lokal atau OpenAI ChatGPT API.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {PRESET_QUESTIONS.map((p) => (
              <button
                key={p.label}
                onClick={() => {
                  setDestId(p.destId);
                  setQuestion(p.q);
                }}
                className="rounded-full border border-teal-200 bg-teal-50 px-2.5 py-1 text-[11px] font-medium text-teal-800 hover:bg-teal-100"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-6 text-xs">
          <label className="block font-medium text-slate-700">
            Filter Kecamatan:
            <select
              value={destId}
              onChange={(e) => setDestId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2"
            >
              <option value="">Seluruh Kabupaten (Global)</option>
              {(overviewQ.data?.kecamatan_rows || []).map((k) => (
                <option key={k.destination_id} value={k.destination_id}>
                  #{k.marcos_rank} {k.kecamatan} ({k.corridor_id})
                </option>
              ))}
            </select>
          </label>
          <label className="block font-medium text-slate-700">
            Mode Jawaban:
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "strict_retrieval" | "slm_synthesis")}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2"
            >
              <option value="strict_retrieval">Strict Citation (Zero-LLM)</option>
              <option value="slm_synthesis" disabled={!llmSynthesisAllowed}>
                {llmSynthesisAllowed ? "LLM Synthesis (SSE)" : "LLM Synthesis (Dinonaktifkan di Mode Publik)"}
              </option>
            </select>
          </label>
          <label className="block font-medium text-slate-700">
            Penyedia LLM:
            <select
              value={provider}
              disabled={mode === "strict_retrieval" || !llmSynthesisAllowed}
              onChange={(e) => handleProviderChange(e.target.value as "ollama" | "openai")}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 disabled:bg-slate-100"
            >
              <option value="ollama" disabled={!ollamaAllowed}>
                {ollamaAllowed ? "Ollama Lokal (GPU)" : "Ollama Lokal (Nonaktif di Mode Publik)"}
              </option>
              <option value="openai" disabled={!openaiAllowed}>
                {openaiAllowed
                  ? "OpenAI (ChatGPT API)"
                  : modelsQ.data?.openai_enabled === false
                  ? "OpenAI (Nonaktif: flag server)"
                  : "OpenAI (Nonaktif: kunci .env kosong)"}
              </option>
            </select>
          </label>
          <label className="block font-medium text-slate-700">
            Model ({provider === "openai" ? "OpenAI" : "SLM Lokal"}):
            <select
              value={model}
              disabled={mode === "strict_retrieval" || !llmSynthesisAllowed}
              onChange={(e) => setModel(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 disabled:bg-slate-100"
            >
              {providerModels.map((m) => (
                <option key={m.name} value={m.name} disabled={m.provider === "openai" && !m.available}>
                  {m.name} ({m.parameter_size})
                </option>
              ))}
            </select>
          </label>
          <label className="block font-medium text-slate-700">
            Mode Pencarian:
            <select
              value={retrievalMode}
              onChange={(e) => setRetrievalMode(e.target.value as "hybrid" | "hybrid_rerank" | "bm25" | "dense")}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2"
            >
              <option value="hybrid_rerank">Hybrid + Rerank (CPU)</option>
              <option value="hybrid">Hybrid (BM25 + FAISS CPU)</option>
              <option value="bm25">BM25 Saja</option>
              <option value="dense">Dense FAISS Saja</option>
            </select>
          </label>
          <label className="block font-medium text-slate-700">
            Jumlah Rujukan (top_k):
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2"
            >
              <option value={3}>3 Dokumen</option>
              <option value={5}>5 Dokumen</option>
            </select>
          </label>
        </div>

        {(publicDemoMode || !llmSynthesisAllowed) && (
          <div className="flex items-center gap-2 rounded-lg border border-teal-200 bg-teal-50 px-3 py-2 text-[11px] text-teal-900">
            <Lock className="h-3.5 w-3.5 shrink-0 text-teal-700" />
            <span>
              <strong>Mode Demo Publik Aktif:</strong>{" "}
              {!llmSynthesisAllowed
                ? `Default memakai Strict Citation (Zero-LLM) dan analitik MCDM deterministik tanpa biaya token LLM. Permintaan berat dibatasi ${modelsQ.data?.rate_limit_heavy_per_min ?? 15} kali/menit per IP.`
                : `Default memakai Strict Citation (Zero-LLM); opsi sintesis LLM terbatas maksimal ${modelsQ.data?.rate_limit_llm_per_min ?? 6} kali/menit per IP.`}
            </span>
          </div>
        )}

        {llmSynthesisAllowed && !openaiConfigured && openaiDisabledReason && (
          <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] text-slate-700">
            <Lock className="h-3.5 w-3.5 shrink-0 text-slate-500" />
            <span>
              <strong>Opsi OpenAI Dinonaktifkan:</strong> {openaiDisabledReason}
            </span>
          </div>
        )}

        {mode === "slm_synthesis" && provider === "openai" && openaiConfigured && (
          <div className="flex items-center gap-2 rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-[11px] text-sky-900">
            <Cloud className="h-3.5 w-3.5 shrink-0 text-sky-700" />
            <span>
              <strong>Mode Cloud OpenAI Aktif ({model}):</strong> Hanya potongan korpus kebijakan publik yang dikirim ke OpenAI (tanpa teks Google Maps maupun PII), VRAM lokal dilewati, dan penggunaan token dikenai kuota API.
            </span>
          </div>
        )}

        <div className="flex gap-2">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void handleAsk();
            }}
            placeholder="Ajukan pertanyaan kebijakan pariwisata Kuningan..."
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-teal-600 focus:outline-none"
          />
          <button
            onClick={() => void handleAsk()}
            disabled={streaming}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            {streaming ? "Menghasilkan..." : "Tanya Asisten"}
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950">
          <strong>Pemberitahuan Layanan &amp; Fallback Otomatis:</strong> {errorMsg}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-7 space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
            <h3 className="text-sm font-bold text-slate-900">Jawaban Terverifikasi</h3>
            <div className="flex flex-wrap items-center gap-1.5">
              {(verification?.route || routeInfo?.route) && (
                <span
                  className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                    ROUTE_META[(verification?.route || routeInfo?.route)!].cls
                  }`}
                  title={verification?.route_reason || routeInfo?.route_reason || ""}
                >
                  Rute: {ROUTE_META[(verification?.route || routeInfo?.route)!].label}
                </span>
              )}
              {verification?.citation_status && (
                <span
                  className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                    CITATION_META[verification.citation_status].cls
                  }`}
                >
                  {CITATION_META[verification.citation_status].label}
                </span>
              )}
              {(verification?.relevance_status || routeInfo?.relevance_status) && (
                <span
                  className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                    RELEVANCE_META[(verification?.relevance_status || routeInfo?.relevance_status)!].cls
                  }`}
                >
                  {RELEVANCE_META[(verification?.relevance_status || routeInfo?.relevance_status)!].label}
                </span>
              )}
              {verification && (
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                    verification.verification_status === "VERIFIED"
                      ? "bg-emerald-100 text-emerald-800"
                      : verification.verification_status === "PARTIAL_WARNING"
                      ? "bg-amber-100 text-amber-900"
                      : "bg-rose-100 text-rose-900"
                  }`}
                >
                  {verification.verification_status === "VERIFIED" ? (
                    <CheckCircle2 className="h-3.5 w-3.5" />
                  ) : verification.verification_status === "PARTIAL_WARNING" ? (
                    <AlertTriangle className="h-3.5 w-3.5" />
                  ) : (
                    <ShieldAlert className="h-3.5 w-3.5" />
                  )}
                  {verification.verification_status}
                </span>
              )}
            </div>
          </div>

          {(verification?.abstained || routeInfo?.abstained) && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
              <strong>Mode Abstain Aktif (Bukti Tidak Mencukupi):</strong>{" "}
              {verification?.route_reason || routeInfo?.route_reason || "Pertanyaan tidak didukung oleh bukti korpus kebijakan maupun DataStore Kuningan."}
            </div>
          )}

          <div className="min-h-44 whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
            {answer || (
              <span className="text-slate-400">
                Jawaban akan tampil di sini beserta kode rujukan [DOC_ID] dan hasil verifikasi otomatis.
              </span>
            )}
          </div>

          {verification?.fallback_summary && (
            <div className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950">
              <div className="font-bold mb-1">
                Fallback Ketat (Terdeteksi sitasi asing: {verification.hallucinated_citations.join(", ")}):
              </div>
              <div className="whitespace-pre-wrap">{verification.fallback_summary}</div>
            </div>
          )}

          {telemetry && (
            <div className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-50 p-2.5 text-[11px] text-slate-700 border border-slate-100">
              <span className="inline-flex items-center gap-1 font-semibold">
                {telemetry.provider === "openai" ? (
                  <Cloud className="h-3.5 w-3.5 text-sky-700" />
                ) : (
                  <Cpu className="h-3.5 w-3.5 text-teal-700" />
                )}
                {telemetry.model
                  ? `${telemetry.provider === "openai" ? "OpenAI" : "Ollama"}: ${telemetry.model}`
                  : telemetry.execution_label
                  ? telemetry.execution_label
                  : telemetry.provider === "local_analytic_engine"
                  ? "Deterministik MCDM (Zero-LLM)"
                  : telemetry.provider === "strict_fallback"
                  ? "Strict Fallback (Zero-LLM)"
                  : telemetry.provider === "relevance_gate"
                  ? "Gerbang Relevansi (Zero-LLM)"
                  : "Strict Citation (Zero-LLM)"}
              </span>
              <span>Retrieval CPU: <strong>{retrievalMs ?? "-"} ms</strong></span>
              <span>TTFT: <strong>{telemetry.ttft_ms} ms</strong></span>
              <span>Latensi E2E: <strong>{telemetry.e2e_ms ?? telemetry.gen_wall_ms} ms</strong></span>
              <span>Kecepatan: <strong>{telemetry.tokens_per_sec} tok/s</strong></span>
              {totalTokens > 0 && (
                <span>
                  Token: <strong>{totalTokens}</strong> ({telemetry.prompt_tokens ?? telemetry.prompt_eval_count} in / {telemetry.completion_tokens ?? telemetry.eval_count} out)
                </span>
              )}
              <span>
                Peak VRAM:{" "}
                <strong>
                  {telemetry.provider === "openai"
                    ? "Dilewati (Cloud API)"
                    : telemetry.vram_label
                    ? telemetry.vram_label
                    : telemetry.vram_mode === "zero_llm_deterministic" ||
                      !telemetry.model ||
                      telemetry.provider === "strict_retrieval" ||
                      telemetry.provider === "local_analytic_engine" ||
                      telemetry.provider === "strict_fallback" ||
                      telemetry.provider === "relevance_gate"
                    ? "0 MiB (Zero-LLM / Deterministik)"
                    : telemetry.peak_vram_mib !== null && telemetry.peak_vram_mib !== undefined
                    ? `${telemetry.peak_vram_mib} MiB`
                    : "-"}
                </strong>
              </span>
              {verification && (
                <span>
                  Cek Angka: <strong>{verification.numeric_checks.matched_count}/{verification.numeric_checks.checked_count} cocok</strong>
                </span>
              )}
            </div>
          )}

          {destProfile && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700">
              <strong>Konteks Profil Spasial ({destProfile.kecamatan}):</strong> MARCOS #{destProfile.marcos_rank} ({destProfile.marcos_score.toFixed(4)}), Koridor {destProfile.corridor_id}, Jarak Faskes {destProfile.nearest_health_km} km, Akomodasi 3km={destProfile.accommodation_3km}, Rawan Longsor={destProfile.is_landslide_art32 ? "Ya" : "Tidak"}.
            </div>
          )}
        </div>

        <div className="lg:col-span-5 space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-100 pb-2">
            <h3 className="text-sm font-bold text-slate-900">Dokumen Rujukan &amp; Arsip 5 PDF Resmi</h3>
            <span className="text-[11px] text-slate-500">{hits.length} hasil</span>
          </div>

          <div className="space-y-2 max-h-96 overflow-y-auto">
            {hits.map((h) => (
              <div key={h.doc_id} className="rounded-lg border border-slate-200 p-2.5 text-xs space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-bold text-teal-800">
                      [{h.doc_id}{h.page_label ? `, ${h.page_label}` : ""}]
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        h.source_origin === "pdf_chunk"
                          ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                          : h.source_origin === "analytic_datastore"
                          ? "bg-indigo-50 text-indigo-800 border border-indigo-200"
                          : "bg-slate-100 text-slate-700"
                      }`}
                    >
                      {h.source_origin === "pdf_chunk"
                        ? `PDF Penuh${h.page_label ? ` | ${h.page_label}` : ""}`
                        : h.source_origin === "analytic_datastore"
                        ? "Data Spasial MCDM"
                        : "Korpus Kurasi"}
                    </span>
                  </div>
                  <span className="text-[11px] text-slate-500">
                    RRF {h.rrf_score.toFixed(4)} | BM25 {h.bm25_score.toFixed(2)} | Dense {h.dense_score.toFixed(3)}
                    {h.rerank_score !== null ? ` | CE ${h.rerank_score.toFixed(2)}` : ""}
                  </span>
                </div>
                <div className="font-semibold text-slate-800">
                  {h.document_ref} ({h.article_section})
                </div>
                <p className="text-slate-600 leading-relaxed">{h.text}</p>
                {h.pdf_filename && (
                  <button
                    onClick={() => openDocPdf(h)}
                    className="inline-flex items-center gap-1 rounded bg-blue-50 px-2 py-1 text-[11px] font-semibold text-blue-800 hover:bg-blue-100"
                  >
                    <FileText className="h-3 w-3" /> Buka PDF {h.page_label ? `(${h.page_label})` : "Pasal Asli"}
                  </button>
                )}
              </div>
            ))}
          </div>

          <div className="border-t border-slate-100 pt-2 space-y-1">
            <div className="text-[11px] font-bold text-slate-700">Daftar Putih 5 PDF Peraturan Resmi (JDIH BPK)</div>
            <div className="flex flex-wrap gap-1.5">
              {(pdfsQ.data?.pdfs || []).map((p) => (
                <button
                  key={p.filename}
                  onClick={() => setPdfModal({ filename: p.filename, title: p.title, section: "Dokumen Lengkap" })}
                  className="inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] text-slate-700 hover:bg-slate-100"
                >
                  <FileText className="h-3 w-3 text-teal-700" />
                  {p.filename.slice(0, 22)}...
                </button>
              ))}
            </div>
          </div>
        </div>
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
