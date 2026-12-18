import { useEffect, useState, type MouseEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Map,
  BarChart3,
  SlidersHorizontal,
  MessageSquareText,
  ClipboardCheck,
  FlaskConical,
  Cpu,
  Database,
  Home,
} from "lucide-react";
import { api } from "./api/client";
import { ComplianceBadge } from "./components/ComplianceBadge";
import { GisDashboardPage } from "./pages/GisDashboardPage";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { McdmSimulatorPage } from "./pages/McdmSimulatorPage";
import { RagAssistantPage } from "./pages/RagAssistantPage";
import { MonitoringCompliancePage } from "./pages/MonitoringCompliancePage";
import { BenchmarkLabPage } from "./pages/BenchmarkLabPage";
import { VectorIndexPage } from "./pages/VectorIndexPage";
import { LandingPage, type UiLang } from "./pages/LandingPage";

type TabKey = "gis" | "analytics" | "mcdm" | "rag" | "vector_index" | "monitoring" | "benchmark";
type AppView = "landing" | "dashboard";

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
const LANG_STORAGE_KEY = "irtdss_lang";

function parseBoolFlag(raw: unknown): boolean {
  const s = String(raw ?? "").trim().toLowerCase();
  return s === "1" || s === "true" || s === "yes" || s === "ya" || s === "on";
}

const BUILD_PUBLIC_DEMO_MODE =
  parseBoolFlag(typeof __PUBLIC_DEMO_MODE__ !== "undefined" ? __PUBLIC_DEMO_MODE__ : "") ||
  parseBoolFlag(import.meta.env.VITE_PUBLIC_DEMO_MODE);

function parseLangParam(raw: string | null): UiLang | null {
  if (!raw) return null;
  const normalized = raw.trim().toLowerCase();
  if (normalized === "en" || normalized === "id") {
    return normalized;
  }
  return null;
}

function readStoredLang(): UiLang | null {
  try {
    return parseLangParam(window.localStorage.getItem(LANG_STORAGE_KEY));
  } catch {
    return null;
  }
}

function writeStoredLang(lang: UiLang): void {
  try {
    window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  } catch {
    // ignore storage access restrictions
  }
}

function getInitialLang(): UiLang {
  if (typeof window === "undefined") return "id";
  const paramLang = parseLangParam(new URLSearchParams(window.location.search).get("lang"));
  if (paramLang) {
    writeStoredLang(paramLang);
    return paramLang;
  }
  return readStoredLang() ?? "id";
}

function sanitizeTab(tab: TabKey, isPublicDemo: boolean): TabKey {
  if (isPublicDemo && tab === "benchmark") {
    return "gis";
  }
  return tab;
}

function parseLocationRoute(
  pathname: string,
  search: string,
  isPublicDemo: boolean
): { view: AppView; tab: TabKey } {
  const normalizedPath = pathname.replace(/\/+$/, "") || "/";
  const tabParam = new URLSearchParams(search).get("tab");
  const hasValidTab = Boolean(tabParam && VALID_TAB_KEYS.has(tabParam));

  if (normalizedPath === "/dashboard" || hasValidTab) {
    const resolvedTab = hasValidTab ? sanitizeTab(tabParam as TabKey, isPublicDemo) : "gis";
    return { view: "dashboard", tab: resolvedTab };
  }
  return { view: "landing", tab: "gis" };
}

export function App() {
  const [initialRoute] = useState<{ view: AppView; tab: TabKey }>(() => {
    if (typeof window === "undefined") return { view: "landing", tab: "gis" };
    return parseLocationRoute(window.location.pathname, window.location.search, BUILD_PUBLIC_DEMO_MODE);
  });
  const [view, setView] = useState<AppView>(initialRoute.view);
  const [activeTab, setActiveTab] = useState<TabKey>(initialRoute.tab);
  const [lang, setLang] = useState<UiLang>(getInitialLang);
  const [selectedDestId, setSelectedDestId] = useState("KEC_CIBINGBIN");

  const healthQ = useQuery({ queryKey: ["health"], queryFn: api.getHealth, retry: 1 });
  const auditQ = useQuery({ queryKey: ["compliance-audit"], queryFn: api.getComplianceAudit, retry: 1 });

  const publicDemoMode = BUILD_PUBLIC_DEMO_MODE || Boolean(healthQ.data?.public_demo_mode);
  const visibleTabs = publicDemoMode ? TABS.filter((t) => t.key !== "benchmark") : TABS;

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onPopState = () => {
      const nextRoute = parseLocationRoute(window.location.pathname, window.location.search, publicDemoMode);
      setView(nextRoute.view);
      setActiveTab(nextRoute.tab);
      const urlLang = parseLangParam(new URLSearchParams(window.location.search).get("lang"));
      if (urlLang) {
        setLang(urlLang);
        writeStoredLang(urlLang);
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [publicDemoMode]);

  useEffect(() => {
    if (publicDemoMode && activeTab === "benchmark") {
      setActiveTab("gis");
      if (typeof window !== "undefined" && view === "dashboard") {
        window.history.replaceState({ view: "dashboard", tab: "gis" }, "", "/dashboard?tab=gis");
      }
    }
  }, [publicDemoMode, activeTab, view]);

  useEffect(() => {
    if (typeof document === "undefined") return;
    document.documentElement.lang = lang;
    document.title =
      lang === "en"
        ? "IRTDSS Kuningan - Regional Tourism Decision Support System"
        : "IRTDSS Kuningan - Sistem Pendukung Keputusan Pariwisata Daerah";
  }, [lang]);

  const handleChangeLang = (nextLang: UiLang) => {
    setLang(nextLang);
    writeStoredLang(nextLang);
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      if (params.has("lang")) {
        params.set("lang", nextLang);
        const q = params.toString();
        const nextUrl = `${window.location.pathname}${q ? `?${q}` : ""}`;
        window.history.replaceState(window.history.state, "", nextUrl);
      }
    }
  };

  const navigateToLanding = () => {
    setView("landing");
    if (typeof window !== "undefined") {
      if (window.location.pathname !== "/" || window.location.search !== "") {
        window.history.pushState({ view: "landing" }, "", "/");
      }
      window.scrollTo(0, 0);
    }
  };

  const navigateToDashboard = (tab?: TabKey, destId?: string) => {
    const safeTab = sanitizeTab(tab ?? "gis", publicDemoMode);
    if (destId) {
      setSelectedDestId(destId);
    }
    setActiveTab(safeTab);
    setView("dashboard");
    if (typeof window !== "undefined") {
      const targetUrl = tab ? `/dashboard?tab=${safeTab}` : "/dashboard";
      const currentUrl = `${window.location.pathname}${window.location.search}`;
      if (currentUrl !== targetUrl) {
        window.history.pushState({ view: "dashboard", tab: safeTab }, "", targetUrl);
      }
      window.scrollTo(0, 0);
    }
  };

  const handleSelectTab = (nextTab: TabKey) => {
    const safeTab = sanitizeTab(nextTab, publicDemoMode);
    setActiveTab(safeTab);
    if (typeof window !== "undefined") {
      const targetUrl = `/dashboard?tab=${safeTab}`;
      const currentUrl = `${window.location.pathname}${window.location.search}`;
      if (currentUrl !== targetUrl) {
        window.history.replaceState({ view: "dashboard", tab: safeTab }, "", targetUrl);
      }
    }
  };

  const handleLandingLinkClick = (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
      return;
    }
    e.preventDefault();
    navigateToLanding();
  };

  if (view === "landing") {
    return (
      <LandingPage
        lang={lang}
        onChangeLang={handleChangeLang}
        onEnterDashboard={navigateToDashboard}
        publicDemoMode={publicDemoMode}
        health={healthQ.data}
        healthLoading={healthQ.isLoading}
        healthError={healthQ.isError}
        audit={auditQ.data}
        auditLoading={auditQ.isLoading}
        auditError={auditQ.isError}
      />
    );
  }

  const llmControls = healthQ.data?.llm_controls;
  const healthBadgeText = (() => {
    const h = healthQ.data;
    if (!h) return "";
    if (publicDemoMode) {
      if (!llmControls?.synthesis_enabled) {
        return "Mode Demo Publik (Strict Zero-LLM)";
      }
      if (llmControls.openai_enabled && h.openai_configured) {
        return `Mode Demo Publik (OpenAI ${h.llm.openai_model})`;
      }
      if (llmControls.ollama_enabled && h.ollama.reachable) {
        return `Mode Demo Publik (Ollama ${h.ollama.available_models.length} SLM)`;
      }
      return "Mode Demo Publik (Strict Zero-LLM)";
    }
    if (h.llm_provider === "openai" && h.openai_configured) {
      return `OpenAI Siap (${h.llm.openai_model})`;
    }
    if (h.ollama.reachable) {
      return `Ollama Siap (${h.ollama.available_models.length} SLM)`;
    }
    if (h.openai_configured) {
      return `OpenAI Siap (${h.llm.openai_model})`;
    }
    return "LLM Offline (Mode Strict)";
  })();

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      <header className="border-b border-slate-200 bg-white no-print">
        <div className="mx-auto max-w-7xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <a
              href="/"
              onClick={handleLandingLinkClick}
              title={lang === "en" ? "Back to Home" : "Kembali ke Beranda"}
              className="group flex items-center gap-2 rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-600"
            >
              <span className="rounded-lg bg-teal-700 px-2 py-0.5 text-xs font-extrabold tracking-wide text-white group-hover:bg-teal-800 transition-colors">
                SIMPARDA MVP
              </span>
              <h1 className="text-base font-extrabold text-slate-900 sm:text-lg group-hover:text-teal-800 transition-colors">
                IRTDSS Kuningan: Sistem Pendukung Keputusan Pariwisata Daerah
              </h1>
            </a>
            <p className="text-xs text-slate-600">
              Basis Spasial 32 Kecamatan, Pembobotan CRITIC-MEREC, Peringkat MARCOS-TOPSIS-MABAC, dan Policy RAG (Ollama Lokal &amp; OpenAI API)
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <a
              href="/"
              onClick={handleLandingLinkClick}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-300 bg-white px-3 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100 hover:text-slate-900 transition-colors"
            >
              <Home className="h-3.5 w-3.5 text-teal-700" />
              {lang === "en" ? "Home" : "Beranda"}
            </a>
            {auditQ.data && <ComplianceBadge status={auditQ.data.status} lang={lang} />}
            {healthQ.data && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700">
                <Cpu className="h-3.5 w-3.5 text-teal-700" />
                {healthBadgeText}
              </span>
            )}
          </div>
        </div>

        <nav className="mx-auto max-w-7xl px-4 flex gap-1 overflow-x-auto pb-0">
          {visibleTabs.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.key;
            return (
              <button
                key={t.key}
                onClick={() => handleSelectTab(t.key)}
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
              handleSelectTab("rag");
            }}
            onNavigateWhatIf={(id) => {
              setSelectedDestId(id);
              handleSelectTab("mcdm");
            }}
          />
        )}
        {activeTab === "analytics" && <AnalyticsPage />}
        {activeTab === "mcdm" && <McdmSimulatorPage initialDestId={selectedDestId} publicDemoMode={publicDemoMode} />}
        {activeTab === "rag" && <RagAssistantPage initialDestId={selectedDestId} publicDemoMode={publicDemoMode} />}
        {activeTab === "vector_index" && <VectorIndexPage publicDemoMode={publicDemoMode} />}
        {activeTab === "monitoring" && <MonitoringCompliancePage publicDemoMode={publicDemoMode} />}
        {!publicDemoMode && activeTab === "benchmark" && <BenchmarkLabPage />}
      </main>

      <footer className="border-t border-slate-200 bg-white py-3 text-center text-[11px] text-slate-500 no-print">
        IRTDSS Kuningan MVP | Fondasi Riset gmaps-research-toolkit (32 Kecamatan, 361 OSM POI ODbL 1.0, 2.945 Allowlist Place ID Agregat Zona) | Perbup Kab. Kuningan No. 90 Tahun 2020
      </footer>
    </div>
  );
}

export default App;
