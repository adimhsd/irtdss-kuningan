import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ScatterChart, Scatter, XAxis, YAxis, ZAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { Play, Award, Loader2, AlertTriangle, Lock } from "lucide-react";
import { api } from "../api/client";

const OLLAMA_MODELS = ["qwen2.5:1.5b", "qwen2.5:3b", "llama3.2:3b", "qwen2.5:7b"];
const DEFAULT_OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1-nano"];
const ALL_MODES = ["hybrid", "hybrid_rerank", "bm25", "dense"];

export function BenchmarkLabPage() {
  const qc = useQueryClient();
  const [runName, setRunName] = useState("Evaluasi SLM Kuningan 28 Kueri");
  const [selectedModels, setSelectedModels] = useState<string[]>(["qwen2.5:1.5b", "llama3.2:3b"]);
  const [selectedModes, setSelectedModes] = useState<string[]>(["hybrid_rerank"]);
  const [smokeLimit, setSmokeLimit] = useState(3);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const queriesQ = useQuery({ queryKey: ["benchmark-queries"], queryFn: api.getBenchmarkQueries });
  const modelsQ = useQuery({ queryKey: ["rag-models"], queryFn: api.getRagModels });
  const runsQ = useQuery({
    queryKey: ["benchmark-runs"],
    queryFn: api.listBenchmarkRuns,
    refetchInterval: (q) => {
      const hasRunning = (q.state.data?.runs || []).some((r) => r.status === "pending" || r.status === "running");
      return hasRunning ? 2500 : false;
    },
  });

  const openaiConfigured = Boolean(modelsQ.data?.openai_configured);
  const openaiModelList = (modelsQ.data?.models || [])
    .filter((m) => m.provider === "openai")
    .map((m) => m.name);
  const openaiModels = openaiModelList.length > 0 ? openaiModelList : DEFAULT_OPENAI_MODELS;

  const latestRun = runsQ.data?.runs?.[0];
  const inspectRunId = activeRunId || latestRun?.run_id || null;

  const detailQ = useQuery({
    queryKey: ["benchmark-detail", inspectRunId],
    queryFn: () => api.getBenchmarkRunDetail(inspectRunId!),
    enabled: Boolean(inspectRunId),
    refetchInterval: (q) => {
      const st = q.state.data?.status;
      return st === "pending" || st === "running" ? 2500 : false;
    },
  });

  const startMut = useMutation({
    mutationFn: api.startBenchmarkRun,
    onSuccess: (res) => {
      setErrMsg(null);
      setActiveRunId(res.run_id);
      qc.invalidateQueries({ queryKey: ["benchmark-runs"] });
    },
    onError: (err) => setErrMsg(err instanceof Error ? err.message : String(err)),
  });

  const toggleItem = (list: string[], setList: (v: string[]) => void, val: string) => {
    if (list.includes(val)) {
      if (list.length > 1) setList(list.filter((x) => x !== val));
    } else {
      setList([...list, val]);
    }
  };

  const selectedOpenaiModels = selectedModels.filter((m) => openaiModels.includes(m));
  const queryCount = smokeLimit > 0 ? smokeLimit : queriesQ.data?.total ?? 28;
  const estOpenaiCalls = selectedOpenaiModels.length * selectedModes.length * queryCount;

  const detail = detailQ.data;
  const leaderboard = detail?.summary?.leaderboard || [];
  const scatterData = leaderboard.map((row) => ({
    name: `${row.model} (${row.retrieval_mode})`,
    x: Number((row.mean_e2e_ms / 1000).toFixed(2)),
    y: row.composite_score,
    z: row.max_peak_vram_mib ?? 1600,
  }));

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900">Laboratorium Evaluasi Model SLM Lokal &amp; Pembanding OpenAI (28 Kueri Kuningan)</h2>
            <p className="text-xs text-slate-600">
              Menjalankan benchmark berurutan untuk model lokal Ollama (pelepasan VRAM otomatis keep_alive=0) dan model pembanding opsional OpenAI API (tanpa VRAM lokal).
            </p>
          </div>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">
            Dataset Resmi: {queriesQ.data?.total ?? 28} kueri (Tema A-D)
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-12 text-xs">
          <div className="md:col-span-5 space-y-2">
            <div>
              <div className="font-bold text-slate-700 mb-1">Model Ollama Lokal (Gratis, GPU Lokal):</div>
              <div className="flex flex-wrap gap-1.5">
                {OLLAMA_MODELS.map((m) => (
                  <button
                    key={m}
                    onClick={() => toggleItem(selectedModels, setSelectedModels, m)}
                    className={`rounded-lg border px-2.5 py-1.5 font-medium ${
                      selectedModels.includes(m)
                        ? "border-teal-700 bg-teal-700 text-white"
                        : "border-slate-300 bg-white text-slate-700"
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex items-center gap-1.5 font-bold text-slate-700 mb-1">
                <span>Model Pembanding OpenAI (Opsional, API Berbayar):</span>
                {!openaiConfigured && <Lock className="h-3.5 w-3.5 text-slate-400" />}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {openaiModels.map((m) => (
                  <button
                    key={m}
                    disabled={!openaiConfigured}
                    title={openaiConfigured ? "Pembanding opsional OpenAI API (berbayar)" : "Isi OPENAI_API_KEY di .env untuk mengaktifkan"}
                    onClick={() => toggleItem(selectedModels, setSelectedModels, m)}
                    className={`rounded-lg border px-2.5 py-1.5 font-medium disabled:cursor-not-allowed disabled:opacity-45 ${
                      selectedModels.includes(m)
                        ? "border-sky-700 bg-sky-700 text-white"
                        : "border-slate-300 bg-white text-slate-700"
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
              {!openaiConfigured && (
                <div className="mt-1 text-[11px] text-slate-500">
                  Opsi OpenAI nonaktif karena OPENAI_API_KEY belum diisi di berkas .env.
                </div>
              )}
            </div>
          </div>

          <div className="md:col-span-3 space-y-1.5">
            <div className="font-bold text-slate-700">Mode Retrieval:</div>
            <div className="flex flex-wrap gap-1.5">
              {ALL_MODES.map((m) => (
                <button
                  key={m}
                  onClick={() => toggleItem(selectedModes, setSelectedModes, m)}
                  className={`rounded-lg border px-2.5 py-1.5 font-medium ${
                    selectedModes.includes(m)
                      ? "border-blue-700 bg-blue-700 text-white"
                      : "border-slate-300 bg-white text-slate-700"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <div className="md:col-span-4 space-y-1.5">
            <div className="font-bold text-slate-700">Cakupan Kueri &amp; Nama Run:</div>
            <div className="flex gap-2">
              <select
                value={smokeLimit}
                onChange={(e) => setSmokeLimit(Number(e.target.value))}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value={3}>Uji Cepat (3 kueri)</option>
                <option value={5}>Uji Asap (5 kueri)</option>
                <option value={0}>Penuh (28 kueri)</option>
              </select>
              <input
                type="text"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5"
              />
            </div>
          </div>
        </div>

        {selectedOpenaiModels.length > 0 && (
          <div className="flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-700 mt-0.5" />
            <div>
              <strong>Peringatan Biaya OpenAI API:</strong> Anda memilih model pembanding berbayar ({selectedOpenaiModels.join(", ")}). Eksekusi ini akan melakukan sekitar <strong>{estOpenaiCalls}</strong> panggilan API ke OpenAI (hanya korpus kebijakan publik yang dikirim, tanpa data Google Maps maupun PII; pemantauan VRAM dilewati untuk OpenAI). Gunakan mode <strong>Uji Cepat (3 kueri)</strong> terlebih dahulu untuk menghemat biaya.
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            onClick={() =>
              startMut.mutate({
                run_name: runName,
                models: selectedModels,
                retrieval_modes: selectedModes,
                smoke_limit: smokeLimit,
              })
            }
            disabled={startMut.isPending}
            className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-4 py-2 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" /> Jalankan Benchmark Model
          </button>

          {runsQ.data && runsQ.data.runs.length > 0 && (
            <select
              value={inspectRunId || ""}
              onChange={(e) => setActiveRunId(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              {runsQ.data.runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_name} ({r.run_id}) [{r.status}] {r.completed_items}/{r.total_items}
                </option>
              ))}
            </select>
          )}
        </div>

        {errMsg && <div className="rounded-lg border border-rose-200 bg-rose-50 p-2 text-xs text-rose-900">{errMsg}</div>}

        {detail && (detail.status === "pending" || detail.status === "running") && (
          <div className="rounded-lg border border-blue-200 bg-blue-50 p-3 text-xs text-blue-900 space-y-1.5">
            <div className="flex items-center gap-2 font-semibold">
              <Loader2 className="h-4 w-4 animate-spin" />
              Menjalankan {detail.run_id}: {detail.completed_items} / {detail.total_items} item selesai...
            </div>
            <div className="h-2 w-full rounded-full bg-blue-200 overflow-hidden">
              <div
                className="h-full bg-blue-700 transition-all"
                style={{ width: `${Math.round((100 * detail.completed_items) / Math.max(1, detail.total_items))}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {detail?.recommended_model && (
        <div className="flex items-center gap-3 rounded-xl border border-emerald-200 bg-emerald-50 p-3.5 text-xs text-emerald-950">
          <Award className="h-6 w-6 shrink-0 text-emerald-700" />
          <div>
            <div className="font-bold text-sm">Model Pemenang MVP Terkini: {detail.recommended_model}</div>
            <div>Dipilih berdasarkan skor komposit tertinggi (akurasi sitasi, kemiripan semantik, kepatuhan kurung siku, kecepatan E2E, serta penalti halusinasi &gt;5% atau VRAM &gt;= 7.600 MiB).</div>
          </div>
        </div>
      )}

      {leaderboard.length > 0 && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="lg:col-span-8 rounded-xl border border-slate-200 bg-white p-4 shadow-xs overflow-x-auto">
            <h3 className="text-sm font-bold text-slate-900 mb-2">Papan Skor Komparasi Model</h3>
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-700 border-b border-slate-200">
                <tr>
                  <th className="px-2 py-2">Penyedia</th>
                  <th className="px-2 py-2">Model</th>
                  <th className="px-2 py-2">Mode</th>
                  <th className="px-2 py-2">N</th>
                  <th className="px-2 py-2">R@3</th>
                  <th className="px-2 py-2">Cit. F1</th>
                  <th className="px-2 py-2">Raw Adh%</th>
                  <th className="px-2 py-2">Adh%</th>
                  <th className="px-2 py-2">Halluc</th>
                  <th className="px-2 py-2">TTFT (ms)</th>
                  <th className="px-2 py-2">E2E (ms)</th>
                  <th className="px-2 py-2">tok/s</th>
                  <th className="px-2 py-2">Token</th>
                  <th className="px-2 py-2">Peak VRAM</th>
                  <th className="px-2 py-2">Skor</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {leaderboard.map((row) => {
                  const prov = row.provider || (openaiModels.includes(row.model) ? "openai" : "ollama");
                  return (
                    <tr key={`${row.model}_${row.retrieval_mode}`}>
                      <td className="px-2 py-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                            prov === "openai" ? "bg-sky-100 text-sky-800" : "bg-teal-100 text-teal-800"
                          }`}
                        >
                          {prov}
                        </span>
                      </td>
                      <td className="px-2 py-2 font-bold">{row.model}</td>
                      <td className="px-2 py-2">{row.retrieval_mode}</td>
                      <td className="px-2 py-2">{row.n_queries}</td>
                      <td className="px-2 py-2">{row.recall_at_3.toFixed(3)}</td>
                      <td className="px-2 py-2">{row.citation_f1.toFixed(3)}</td>
                      <td className="px-2 py-2">{(row.raw_bracket_adherence ?? row.bracket_adherence)}%</td>
                      <td className="px-2 py-2">{row.bracket_adherence}%</td>
                      <td className="px-2 py-2">{(row.hallucinated_docid_rate * 100).toFixed(1)}%</td>
                      <td className="px-2 py-2">{row.mean_ttft_ms.toFixed(0)}</td>
                      <td className="px-2 py-2">{row.mean_e2e_ms.toFixed(0)}</td>
                      <td className="px-2 py-2">{row.mean_tok_s.toFixed(1)}</td>
                      <td className="px-2 py-2">{row.total_tokens ?? "-"}</td>
                      <td className="px-2 py-2">
                        {prov === "openai"
                          ? "Dilewati (API)"
                          : row.max_peak_vram_mib
                          ? `${row.max_peak_vram_mib} MiB`
                          : "-"}
                      </td>
                      <td className="px-2 py-2 font-extrabold text-teal-700">{row.composite_score.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="lg:col-span-4 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
            <h3 className="text-sm font-bold text-slate-900 mb-2">Skor Kelayakan vs Latensi E2E (detik)</h3>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="x" name="E2E (detik)" unit="s" />
                  <YAxis type="number" dataKey="y" name="Skor" domain={[0, 100]} />
                  <ZAxis type="number" dataKey="z" range={[80, 320]} name="VRAM (MiB)" />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                  <Scatter name="Model LLM" data={scatterData} fill="#0f766e" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {queriesQ.data && (
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <h3 className="text-sm font-bold text-slate-900 mb-2">Daftar 28 Pertanyaan Benchmark DMO Kabupaten Kuningan</h3>
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-50 text-slate-700 border-b border-slate-200">
                <tr>
                  <th className="px-2.5 py-2">ID</th>
                  <th className="px-2.5 py-2">Tema</th>
                  <th className="px-2.5 py-2">Filter Kecamatan</th>
                  <th className="px-2.5 py-2">Pertanyaan</th>
                  <th className="px-2.5 py-2">Gold DocID</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {queriesQ.data.queries.map((q) => (
                  <tr key={q.query_id}>
                    <td className="px-2.5 py-1.5 font-mono font-bold">{q.query_id}</td>
                    <td className="px-2.5 py-1.5">{q.theme_group}: {q.theme_label}</td>
                    <td className="px-2.5 py-1.5 font-mono">{q.spatial_destination_id || "GLOBAL"}</td>
                    <td className="px-2.5 py-1.5">{q.query}</td>
                    <td className="px-2.5 py-1.5 font-mono text-teal-800">{q.relevant_doc_ids.join(", ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
