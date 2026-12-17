import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Map, BarChart3, SlidersHorizontal, MessageSquareText, ClipboardCheck, FlaskConical, Cpu, Database } from "lucide-react";
import { api } from "./api/client";
import { ComplianceBadge } from "./components/ComplianceBadge";
import { GisDashboardPage } from "./pages/GisDashboardPage";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { McdmSimulatorPage } from "./pages/McdmSimulatorPage";
import { RagAssistantPage } from "./pages/RagAssistantPage";
import { MonitoringCompliancePage } from "./pages/MonitoringCompliancePage";
import { BenchmarkLabPage } from "./pages/BenchmarkLabPage";
import { VectorIndexPage } from "./pages/VectorIndexPage";

type TabKey = "gis" | "analytics" | "mcdm" | "rag" | "vector_index" | "monitoring" | "benchmark";

const TABS: Array<{ key: TabKey; label: string; icon: typeof Map }> = [
  { key: "gis", label: "1. Peta GIS", icon: Map },
  { key: "analytics", label: "2. Analitik Koridor", icon: BarChart3 },
  { key: "mcdm", label: "3. MCDM & What-If", icon: SlidersHorizontal },
  { key: "rag", label: "4. Asisten Kebijakan RAG", icon: MessageSquareText },
  { key: "monitoring", label: "5. Rekomendasi & KunReview", icon: ClipboardCheck },
  { key: "benchmark", label: "6. Lab Evaluasi SLM", icon: FlaskConical },
  { key: "vector_index", label: "7. Indeks Vektor Dokumen", icon: Database },
];

const VALID_TAB_KEYS: ReadonlySet<string> = new Set(TABS.map((t) => t.key));

function getInitialTab(): TabKey {
  if (typeof window === "undefined") return "gis";
  const tabParam = new URLSearchParams(window.location.search).get("tab");
  if (tabParam && VALID_TAB_KEYS.has(tabParam)) {
    return tabParam as TabKey;
  }
  return "gis";
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>(getInitialTab);
  const [selectedDestId, setSelectedDestId] = useState("KEC_CIBINGBIN");

  const healthQ = useQuery({ queryKey: ["health"], queryFn: api.getHealth });
  const auditQ = useQuery({ queryKey: ["compliance-audit"], queryFn: api.getComplianceAudit });

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      <header className="border-b border-slate-200 bg-white no-print">
        <div className="mx-auto max-w-7xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded-lg bg-teal-700 px-2 py-0.5 text-xs font-extrabold tracking-wide text-white">
                SIMPARDA MVP
              </span>
              <h1 className="text-base font-extrabold text-slate-900 sm:text-lg">
                IRTDSS Kuningan: Sistem Pendukung Keputusan Pariwisata Daerah
              </h1>
            </div>
            <p className="text-xs text-slate-600">
              Basis Spasial 32 Kecamatan, Pembobotan CRITIC-MEREC, Peringkat MARCOS-TOPSIS-MABAC, dan Policy RAG (Ollama Lokal &amp; OpenAI API)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {auditQ.data && <ComplianceBadge status={auditQ.data.status} />}
            {healthQ.data && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700">
                <Cpu className="h-3.5 w-3.5 text-teal-700" />
                {healthQ.data.llm_provider === "openai" && healthQ.data.openai_configured
                  ? `OpenAI Siap (${healthQ.data.llm.openai_model})`
                  : healthQ.data.ollama.reachable
                  ? `Ollama Siap (${healthQ.data.ollama.available_models.length} SLM)`
                  : healthQ.data.openai_configured
                  ? `OpenAI Siap (${healthQ.data.llm.openai_model})`
                  : "LLM Offline (Mode Strict)"}
              </span>
            )}
          </div>
        </div>

        <nav className="mx-auto max-w-7xl px-4 flex gap-1 overflow-x-auto pb-0">
          {TABS.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.key;
            return (
              <button
                key={t.key}
                onClick={() => setActiveTab(t.key)}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap border-b-2 px-3.5 py-2.5 text-xs font-semibold transition-colors ${
                  active
                    ? "border-teal-700 text-teal-800 bg-teal-50/40"
                    : "border-transparent text-slate-600 hover:text-slate-900 hover:bg-slate-50"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {t.label}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-5">
        {activeTab === "gis" && (
          <GisDashboardPage
            selectedId={selectedDestId}
            onSelectId={setSelectedDestId}
            onNavigateRag={(id) => {
              setSelectedDestId(id);
              setActiveTab("rag");
            }}
            onNavigateWhatIf={(id) => {
              setSelectedDestId(id);
              setActiveTab("mcdm");
            }}
          />
        )}
        {activeTab === "analytics" && <AnalyticsPage />}
        {activeTab === "mcdm" && <McdmSimulatorPage initialDestId={selectedDestId} />}
        {activeTab === "rag" && <RagAssistantPage initialDestId={selectedDestId} />}
        {activeTab === "vector_index" && <VectorIndexPage />}
        {activeTab === "monitoring" && <MonitoringCompliancePage />}
        {activeTab === "benchmark" && <BenchmarkLabPage />}
      </main>

      <footer className="border-t border-slate-200 bg-white py-3 text-center text-[11px] text-slate-500 no-print">
        IRTDSS Kuningan MVP | Fondasi Riset gmaps-research-toolkit (32 Kecamatan, 361 OSM POI ODbL 1.0, 2.945 Allowlist Place ID Agregat Zona) | Perbup Kab. Kuningan No. 90 Tahun 2020
      </footer>
    </div>
  );
}

export default App;
