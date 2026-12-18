import type { MouseEvent } from "react";
import {
  ArrowRight,
  BookOpenCheck,
  Compass,
  Cpu,
  ExternalLink,
  FileSearch,
  Layers,
  Lock,
  Map as MapIcon,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import type { ComplianceAuditResponse, HealthResponse } from "../api/types";
import { ComplianceBadge } from "../components/ComplianceBadge";

export type UiLang = "id" | "en";
export type DashboardTabKey =
  | "gis"
  | "analytics"
  | "mcdm"
  | "rag"
  | "vector_index"
  | "monitoring"
  | "benchmark";

interface Props {
  lang: UiLang;
  onChangeLang: (lang: UiLang) => void;
  onEnterDashboard: (tab?: DashboardTabKey, destId?: string) => void;
  publicDemoMode: boolean;
  health: HealthResponse | undefined;
  healthLoading: boolean;
  healthError: boolean;
  audit: ComplianceAuditResponse | undefined;
  auditLoading: boolean;
  auditError: boolean;
}

interface ScaleMetric {
  value: string;
  label: string;
  detail: string;
}

interface BenefitCard {
  id: string;
  title: string;
  description: string;
  badge: string;
}

interface QuickStep {
  step: string;
  tab: DashboardTabKey;
  destId?: string;
  href: string;
  title: string;
  description: string;
  cta: string;
}

interface CopyBundle {
  headerSubtitle: string;
  headerCta: string;
  langGroupLabel: string;
  eyebrow: string;
  heroTitle: string;
  heroLead: string;
  primaryCta: string;
  secondaryCta: string;
  demoActiveBadge: string;
  localModeBadge: string;
  healthChecking: string;
  healthOffline: string;
  auditChecking: string;
  auditWaiting: string;
  archCardTag: string;
  archCardTitle: string;
  archNodes: Array<{ title: string; subtitle: string }>;
  archHighlights: Array<{ label: string; value: string }>;
  scaleSectionTag: string;
  scaleSectionTitle: string;
  scaleSectionSubtitle: string;
  scaleMetrics: ScaleMetric[];
  benefitsSectionTag: string;
  benefitsSectionTitle: string;
  benefits: BenefitCard[];
  guideSectionTag: string;
  guideSectionTitle: string;
  guideSectionSubtitle: string;
  steps: QuickStep[];
  securityTitle: string;
  securityLead: string;
  securityBullets: string[];
  securityModeActive: string;
  securityModeLocal: string;
  footerText: string;
  footerDashboard: string;
  footerGithub: string;
}

const GITHUB_REPO_URL = "https://github.com/adimhsd/irtdss-kuningan";

const COPY: Record<UiLang, CopyBundle> = {
  id: {
    headerSubtitle: "Luaran Riset Akademik | FEB Universitas Kuningan",
    headerCta: "Masuk Dashboard",
    langGroupLabel: "Pilihan bahasa antarmuka",
    eyebrow: "Produk Luaran Riset Akademik | FEB Universitas Kuningan",
    heroTitle: "Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan",
    heroLead:
      "Platform pendukung keputusan spasial dan kebijakan pariwisata daerah Kabupaten Kuningan, dikembangkan sebagai luaran riset akademik FEB Universitas Kuningan yang selaras dengan Perbup Kuningan No. 90/2020 (RIPPARKAB) dan Perda RTRW No. 26/2011.",
    primaryCta: "Masuk Dashboard",
    secondaryCta: "Repositori GitHub",
    demoActiveBadge: "PUBLIC_DEMO_MODE Aktif",
    localModeBadge: "Mode Riset Lokal",
    healthChecking: "Memeriksa status layanan...",
    healthOffline: "Backend belum terhubung (Pratinjau Statis)",
    auditChecking: "Memeriksa audit kepatuhan...",
    auditWaiting: "Audit Kepatuhan Google ToS & OSM: Menunggu API",
    archCardTag: "Arsitektur Fase 4 Terverifikasi",
    archCardTitle: "Alur Data Terbuka ke Keputusan Kebijakan",
    archNodes: [
      {
        title: "1. Basis Spasial & Agregat Zona",
        subtitle: "32 poligon HDX-BPS-2020, 361 titik OSM ODbL 1.0, 2.945 allowlist Place ID agregat zona",
      },
      {
        title: "2. Mesin MCDM Objektif & What-If",
        subtitle: "Pembobotan CRITIC-MEREC + peringkat MARCOS, TOPSIS, dan MABAC (in-memory)",
      },
      {
        title: "3. Policy RAG & Sitasi Pasal PDF",
        subtitle: "174 unit korpus regulasi (32 rekaman + 142 fragmen dari 5 PDF, 243 halaman) ke tautan #page=X",
      },
    ],
    archHighlights: [
      { label: "Ketimpangan Koridor Utara-Selatan", value: "1,93x" },
      { label: "Simulasi What-If Cibingbin", value: "#21 -> #14 (+7)" },
    ],
    scaleSectionTag: "Skala Data & Temuan Fase 4",
    scaleSectionTitle: "Ringkasan Skala Riset Terverifikasi",
    scaleSectionSubtitle:
      "Seluruh indikator disinkronkan langsung dengan artefak teraudit Fase 4 dan naskah evaluasi akademik.",
    scaleMetrics: [
      {
        value: "32",
        label: "Kecamatan Kuningan",
        detail: "Batas administratif resmi HDX-BPS-2020 terpetakan pada koridor C1, C2, dan C3.",
      },
      {
        value: "361",
        label: "Titik Fasilitas Terbuka OSM",
        detail: "Data geospasial terbuka OpenStreetMap berlisensi ODbL 1.0 untuk aksesibilitas dan amenitas.",
      },
      {
        value: "2.945",
        label: "Allowlist Place ID (Agregat Zona)",
        detail: "Diagregasi ketat di level kecamatan; 0 atribut per-tempat Google Maps disimpan atau ditampilkan.",
      },
      {
        value: "174",
        label: "Unit Korpus Regulasi",
        detail: "Terdiri atas 32 rekaman kebijakan terstruktur dan 142 fragmen pasal dari 5 PDF resmi (243 halaman).",
      },
      {
        value: "1,93x",
        label: "Ketimpangan Koridor Utara-Selatan",
        detail: "Terukur melalui bobot objektif CRITIC-MEREC dan konsistensi peringkat MARCOS-TOPSIS-MABAC.",
      },
      {
        value: "#21 -> #14 (+7)",
        label: "Simulasi What-If Cibingbin",
        detail: "Kenaikan peringkat Kecamatan Cibingbin melalui simulasi intervensi infrastruktur secara in-memory.",
      },
    ],
    benefitsSectionTag: "Kapabilitas Utama",
    benefitsSectionTitle: "Tujuan & Manfaat Sistem",
    benefits: [
      {
        id: "a",
        badge: "GIS & MCDM",
        title: "Pemetaan Ketimpangan Spasial & Peringkat MCDM 32 Kecamatan",
        description:
          "Mengidentifikasi kesenjangan potensi dan aksesibilitas antara koridor utara-perkotaan (C1/C2) dan koridor timur-selatan (C3) menggunakan pembobotan objektif CRITIC-MEREC serta validasi silang MARCOS, TOPSIS, dan MABAC.",
      },
      {
        id: "b",
        badge: "In-Memory",
        title: "Simulasi What-If Intervensi Infrastruktur (In-Memory)",
        description:
          "Memungkinkan pengambil kebijakan menguji dampak penambahan fasilitas kesehatan, akomodasi, dan akses transportasi secara real-time di memori tanpa mengubah basis data utama.",
      },
      {
        id: "c",
        badge: "Policy RAG",
        title: "Asisten Kebijakan RAG Terverifikasi dengan Tautan Pasal PDF (#page=X)",
        description:
          "Menjawab pertanyaan regulasi dan potensi wisata berbasis retrieval hibrida pada Perbup No. 90/2020 dan Perda RTRW No. 26/2011 lengkap dengan verifikasi sitasi serta pembuka halaman PDF langsung.",
      },
      {
        id: "d",
        badge: "Compliance",
        title: "Kepatuhan Data Terbuka & Isolasi Google Maps ToS",
        description:
          "Memisahkan sepenuhnya teks regulasi, poin terbuka OSM ODbL 1.0, dan agregasi zona allowlist Place ID agar tidak ada konten per-tempat Google Maps yang disimpan atau dikirim ke model bahasa.",
      },
    ],
    guideSectionTag: "Panduan Cepat",
    guideSectionTitle: "3 Langkah Menggunakan IRTDSS Kuningan",
    guideSectionSubtitle: "Pilih salah satu pintu masuk di bawah untuk langsung menuju modul terkait tanpa perlu masuk akun.",
    steps: [
      {
        step: "01",
        tab: "gis",
        href: "/dashboard?tab=gis",
        title: "Jelajahi Peta GIS & Analitik Koridor C1-C3",
        description:
          "Inspeksi distribusi spasial 32 kecamatan, sebaran 361 titik fasilitas OSM, serta profil komparatif koridor C1, C2, dan C3.",
        cta: "Buka Peta GIS",
      },
      {
        step: "02",
        tab: "mcdm",
        destId: "KEC_CIBINGBIN",
        href: "/dashboard?tab=mcdm",
        title: "Uji Simulasi What-If Kecamatan Cibingbin",
        description:
          "Buka simulator CRITIC-MEREC dan jalankan skenario intervensi Cibingbin (#21 ke #14, +7 peringkat) secara in-memory.",
        cta: "Buka Simulator What-If",
      },
      {
        step: "03",
        tab: "rag",
        href: "/dashboard?tab=rag",
        title: "Ajukan Kueri di Policy RAG & Klik Tautan Buka PDF #page=X",
        description:
          "Tanyakan pertanyaan regulasi atau analitik wilayah, lalu verifikasi pasal sumber langsung pada penampil PDF #page=X.",
        cta: "Buka Policy RAG",
      },
    ],
    securityTitle: "Catatan Mode Demo Publik & Keamanan",
    securityLead:
      "Saat aplikasi dijalankan dalam mode demo publik (PUBLIC_DEMO_MODE=true), tata kelola berikut diterapkan secara transparan untuk menjaga stabilitas layanan dan keutuhan data riset:",
    securityBullets: [
      "Mode jawaban bawaan menggunakan Strict Retrieval (Zero-LLM) sehingga tidak memicu panggilan API berbayar atau inferensi GPU secara otomatis.",
      "Seluruh simulasi What-If berjalan murni secara in-memory tanpa menulis atau menimpa basis data penelitian (data/irtdss.db).",
      "Pembatasan laju permintaan per IP (rate limiting) aktif pada endpoint analitik, pencarian indeks, dan RAG untuk mencegah beban berlebih.",
      "Endpoint admin, Menu 6 Lab Evaluasi SLM, rebuild indeks vektor, dan endpoint penulisan basis data dikunci menggunakan ADMIN_TOKEN (header X-Admin-Token) serta disembunyikan pada mode demo publik.",
    ],
    securityModeActive: "Status instance saat ini: PUBLIC_DEMO_MODE=true aktif (Strict Zero-LLM default, Menu 6 & tulis DB terkunci).",
    securityModeLocal: "Status instance saat ini: Mode riset lokal (pengujian lengkap tersedia; pengaman token tetap berlaku jika diaktifkan).",
    footerText:
      "Luaran Riset Akademik FEB Universitas Kuningan | Selaras Perbup Kuningan No. 90/2020 (RIPPARKAB) & Perda RTRW No. 26/2011 | Basis Terbuka gmaps-research-toolkit",
    footerDashboard: "Masuk Dashboard",
    footerGithub: "Repositori GitHub",
  },
  en: {
    headerSubtitle: "Academic Research Output | FEB Universitas Kuningan",
    headerCta: "Enter Dashboard",
    langGroupLabel: "Interface language selector",
    eyebrow: "Academic Research Output | FEB Universitas Kuningan",
    heroTitle: "Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan",
    heroLead:
      "A spatial decision support and tourism policy platform for Kuningan Regency, developed as an academic research output at FEB Universitas Kuningan aligned with Regent Regulation (Perbup) No. 90/2020 (RIPPARKAB) and Spatial Plan Bylaw (Perda RTRW) No. 26/2011.",
    primaryCta: "Enter Dashboard",
    secondaryCta: "GitHub Repository",
    demoActiveBadge: "PUBLIC_DEMO_MODE Active",
    localModeBadge: "Local Research Mode",
    healthChecking: "Checking service status...",
    healthOffline: "Backend offline (Static Preview)",
    auditChecking: "Checking compliance audit...",
    auditWaiting: "Google ToS & OSM Compliance Audit: Waiting for API",
    archCardTag: "Verified Phase 4 Architecture",
    archCardTitle: "Open Spatial Data to Policy Decisions",
    archNodes: [
      {
        title: "1. Spatial Basis & Zone Aggregation",
        subtitle: "32 HDX-BPS-2020 polygons, 361 OSM ODbL 1.0 POIs, 2,945 zone-aggregated Place ID allowlist",
      },
      {
        title: "2. Objective MCDM & What-If Engine",
        subtitle: "CRITIC-MEREC objective weighting + MARCOS, TOPSIS, and MABAC rankings (in-memory)",
      },
      {
        title: "3. Policy RAG & PDF Article Links",
        subtitle: "174 regulatory corpus units (32 structured records + 142 fragments from 5 PDFs, 243 pages) to #page=X",
      },
    ],
    archHighlights: [
      { label: "North-South Corridor Disparity", value: "1.93x" },
      { label: "Cibingbin What-If Simulation", value: "#21 -> #14 (+7)" },
    ],
    scaleSectionTag: "Phase 4 Scale & Findings",
    scaleSectionTitle: "Verified Research Scale Summary",
    scaleSectionSubtitle:
      "Every indicator below reflects the finalized Phase 4 research artifacts and peer-review evaluation.",
    scaleMetrics: [
      {
        value: "32",
        label: "Districts (Kecamatan)",
        detail: "Official HDX-BPS-2020 administrative polygons mapped across Corridors C1, C2, and C3.",
      },
      {
        value: "361",
        label: "OpenStreetMap Open POIs",
        detail: "Open geospatial facility points licensed under ODbL 1.0 for accessibility and amenity coverage.",
      },
      {
        value: "2,945",
        label: "Place ID Allowlist (Zone Level)",
        detail: "Aggregated strictly at district zone level; 0 per-place Google Maps attributes stored or displayed.",
      },
      {
        value: "174",
        label: "Regulatory Corpus Units",
        detail: "32 structured policy records plus 142 statutory fragments across 5 official regulatory PDFs (243 pages).",
      },
      {
        value: "1.93x",
        label: "North-South Corridor Disparity",
        detail: "Measured via CRITIC-MEREC objective weights and consistent MARCOS-TOPSIS-MABAC composite rankings.",
      },
      {
        value: "#21 -> #14 (+7)",
        label: "Cibingbin What-If Simulation",
        detail: "In-memory rank gain for Cibingbin District under infrastructure intervention without altering stored data.",
      },
    ],
    benefitsSectionTag: "Core Capabilities",
    benefitsSectionTitle: "Key Objectives & Benefits",
    benefits: [
      {
        id: "a",
        badge: "GIS & MCDM",
        title: "Spatial Disparity Mapping & 32-District MCDM Ranking",
        description:
          "Identifies infrastructure and tourism gaps between northern urban corridors (C1/C2) and eastern-southern districts (C3) using CRITIC-MEREC weights and MARCOS, TOPSIS, and MABAC rankings.",
      },
      {
        id: "b",
        badge: "In-Memory",
        title: "What-If Infrastructure Intervention Simulator (In-Memory)",
        description:
          "Enables policymakers to test healthcare, accommodation, and transport access improvements in real time inside memory without modifying the underlying research database.",
      },
      {
        id: "c",
        badge: "Policy RAG",
        title: "Verified Policy RAG Assistant with PDF Article Links (#page=X)",
        description:
          "Answers regulatory and district queries via hybrid retrieval over Perbup No. 90/2020 and Perda RTRW No. 26/2011 with citation checks and direct PDF #page=X jumps.",
      },
      {
        id: "d",
        badge: "Compliance",
        title: "Open-Data Compliance & Google Maps ToS Isolation",
        description:
          "Strictly separates statutory texts, ODbL 1.0 OpenStreetMap points, and zone-level Place ID aggregations so zero per-place Google Maps content is persisted or sent to language models.",
      },
    ],
    guideSectionTag: "Quick Start",
    guideSectionTitle: "3 Steps to Use IRTDSS Kuningan",
    guideSectionSubtitle: "Jump directly into any module below with one click and no login required.",
    steps: [
      {
        step: "01",
        tab: "gis",
        href: "/dashboard?tab=gis",
        title: "Explore the GIS Map & Corridor C1-C3 Analytics",
        description:
          "Inspect the spatial distribution of all 32 districts, 361 open OSM facility points, and Corridor C1-C3 disparity metrics.",
        cta: "Open GIS Map",
      },
      {
        step: "02",
        tab: "mcdm",
        destId: "KEC_CIBINGBIN",
        href: "/dashboard?tab=mcdm",
        title: "Test the Cibingbin District What-If Simulation",
        description:
          "Adjust CRITIC-MEREC parameters and run the Cibingbin intervention scenario (#21 to #14, +7 ranks) purely in-memory.",
        cta: "Open What-If Simulator",
      },
      {
        step: "03",
        tab: "rag",
        href: "/dashboard?tab=rag",
        title: "Ask Policy RAG Queries & Click Open PDF #page=X",
        description:
          "Submit regulatory or analytical queries and inspect the cited source article directly in the #page=X PDF viewer.",
        cta: "Open Policy RAG",
      },
    ],
    securityTitle: "Public Demo Mode & Security Notice",
    securityLead:
      "When deployed with public demo safeguards enabled (PUBLIC_DEMO_MODE=true), the platform enforces transparent guardrails to protect service stability and research data integrity:",
    securityBullets: [
      "Strict Retrieval (Zero-LLM) is the default answer mode, ensuring no paid external LLM API or local GPU inference runs automatically.",
      "All What-If simulations execute strictly in-memory without writing to or overwriting the research database (data/irtdss.db).",
      "Per-IP rate limiting protects heavy analytical, index search, and RAG endpoints against traffic spikes.",
      "Admin operations, Menu 6 SLM Benchmark Lab, vector index rebuilds, and database write endpoints are locked behind ADMIN_TOKEN (X-Admin-Token header) and hidden in public demo mode.",
    ],
    securityModeActive: "Current instance status: PUBLIC_DEMO_MODE=true is active (Strict Zero-LLM default, Menu 6 & DB writes locked).",
    securityModeLocal: "Current instance status: Local research mode (full evaluation features available; admin token guards apply when configured).",
    footerText:
      "Academic Research Output, FEB Universitas Kuningan | Aligned with Perbup Kuningan No. 90/2020 (RIPPARKAB) & Perda RTRW No. 26/2011 | Open Basis: gmaps-research-toolkit",
    footerDashboard: "Enter Dashboard",
    footerGithub: "GitHub Repository",
  },
};

function handleSpaLink(
  e: MouseEvent<HTMLAnchorElement>,
  onEnterDashboard: Props["onEnterDashboard"],
  tab?: DashboardTabKey,
  destId?: string
) {
  if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
    return;
  }
  e.preventDefault();
  onEnterDashboard(tab, destId);
}

function formatHealthStatus(
  lang: UiLang,
  publicDemoMode: boolean,
  health: HealthResponse | undefined,
  healthLoading: boolean,
  healthError: boolean,
  t: CopyBundle
): { text: string; tone: "neutral" | "warn" | "ok" } {
  if (healthLoading) {
    return { text: t.healthChecking, tone: "neutral" };
  }
  if (healthError || !health) {
    return { text: t.healthOffline, tone: "warn" };
  }

  const llmControls = health.llm_controls;
  const ollamaCount = health.ollama?.available_models?.length ?? 0;
  const openaiModel = health.llm?.openai_model || "gpt-4o-mini";

  if (publicDemoMode) {
    if (!llmControls?.synthesis_enabled) {
      return {
        text: lang === "en" ? "Public Demo Mode (Strict Zero-LLM)" : "Mode Demo Publik (Strict Zero-LLM)",
        tone: "ok",
      };
    }
    if (llmControls.openai_enabled && health.openai_configured) {
      return {
        text: lang === "en" ? `Public Demo Mode (OpenAI ${openaiModel})` : `Mode Demo Publik (OpenAI ${openaiModel})`,
        tone: "ok",
      };
    }
    if (llmControls.ollama_enabled && health.ollama?.reachable) {
      return {
        text:
          lang === "en"
            ? `Public Demo Mode (Ollama ${ollamaCount} SLMs)`
            : `Mode Demo Publik (Ollama ${ollamaCount} SLM)`,
        tone: "ok",
      };
    }
    return {
      text: lang === "en" ? "Public Demo Mode (Strict Zero-LLM)" : "Mode Demo Publik (Strict Zero-LLM)",
      tone: "ok",
    };
  }

  if (health.llm_provider === "openai" && health.openai_configured) {
    return {
      text: lang === "en" ? `OpenAI Ready (${openaiModel})` : `OpenAI Siap (${openaiModel})`,
      tone: "ok",
    };
  }
  if (health.ollama?.reachable) {
    return {
      text: lang === "en" ? `Ollama Ready (${ollamaCount} SLMs)` : `Ollama Siap (${ollamaCount} SLM)`,
      tone: "ok",
    };
  }
  if (health.openai_configured) {
    return {
      text: lang === "en" ? `OpenAI Ready (${openaiModel})` : `OpenAI Siap (${openaiModel})`,
      tone: "ok",
    };
  }
  return {
    text: lang === "en" ? "LLM Offline (Strict Mode)" : "LLM Offline (Mode Strict)",
    tone: "neutral",
  };
}

export function LandingPage({
  lang,
  onChangeLang,
  onEnterDashboard,
  publicDemoMode,
  health,
  healthLoading,
  healthError,
  audit,
  auditLoading,
  auditError,
}: Props) {
  const t = COPY[lang];
  const healthBadge = formatHealthStatus(lang, publicDemoMode, health, healthLoading, healthError, t);
  const heavyLimit = health?.rate_limit?.enabled ? health.rate_limit.heavy_per_min : null;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto max-w-7xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-teal-700 text-white shadow-xs">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-5 w-5"
                aria-hidden="true"
              >
                <polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21" />
                <line x1="9" y1="3" x2="9" y2="18" />
                <line x1="15" y1="6" x2="15" y2="21" />
              </svg>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-extrabold tracking-tight text-slate-900 sm:text-base">
                  IRTDSS Kuningan
                </span>
                <span className="hidden rounded-md bg-teal-50 px-2 py-0.5 text-[11px] font-bold text-teal-800 border border-teal-200 sm:inline-block">
                  {lang === "en" ? "Phase 4" : "Fase 4"}
                </span>
              </div>
              <p className="text-xs text-slate-600">{t.headerSubtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div
              role="group"
              aria-label={t.langGroupLabel}
              className="inline-flex rounded-lg border border-slate-300 bg-slate-100 p-0.5 text-xs font-bold"
            >
              <button
                type="button"
                aria-pressed={lang === "id"}
                onClick={() => onChangeLang("id")}
                className={`rounded-md px-2.5 py-1 transition-colors ${
                  lang === "id" ? "bg-teal-700 text-white shadow-xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                ID
              </button>
              <button
                type="button"
                aria-pressed={lang === "en"}
                onClick={() => onChangeLang("en")}
                className={`rounded-md px-2.5 py-1 transition-colors ${
                  lang === "en" ? "bg-teal-700 text-white shadow-xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                EN
              </button>
            </div>

            <a
              href="/dashboard"
              onClick={(e) => handleSpaLink(e, onEnterDashboard, "gis")}
              className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-3.5 py-2 text-xs font-bold text-white shadow-xs hover:bg-teal-800 transition-colors"
            >
              {t.headerCta}
              <ArrowRight className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      </header>

      <main className="flex-1">
        <section className="border-b border-slate-200 bg-gradient-to-b from-white via-teal-50/40 to-slate-50">
          <div className="mx-auto max-w-7xl px-4 py-10 sm:py-14">
            <div className="grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-center">
              <div className="lg:col-span-7 space-y-5">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50 px-3 py-1 text-xs font-bold text-teal-800">
                  <Sparkles className="h-3.5 w-3.5" />
                  {t.eyebrow}
                </span>

                <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-4xl leading-tight">
                  {t.heroTitle}
                </h1>

                <p className="text-sm leading-relaxed text-slate-700 sm:text-base max-w-2xl">
                  {t.heroLead}
                </p>

                <div className="flex flex-wrap items-center gap-3 pt-1">
                  <a
                    href="/dashboard"
                    onClick={(e) => handleSpaLink(e, onEnterDashboard, "gis")}
                    className="inline-flex items-center gap-2 rounded-xl bg-teal-700 px-5 py-3 text-sm font-bold text-white shadow-sm hover:bg-teal-800 transition-colors"
                  >
                    {t.primaryCta}
                    <ArrowRight className="h-4 w-4" />
                  </a>

                  <a
                    href={GITHUB_REPO_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm font-semibold text-slate-800 shadow-xs hover:bg-slate-50 transition-colors"
                  >
                    <svg viewBox="0 0 24 24" fill="currentColor" className="h-4 w-4 text-slate-700" aria-hidden="true">
                      <path
                        fillRule="evenodd"
                        clipRule="evenodd"
                        d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
                      />
                    </svg>
                    {t.secondaryCta}
                    <ExternalLink className="h-3.5 w-3.5 text-slate-500" />
                  </a>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-2">
                  {audit ? (
                    <ComplianceBadge status={audit.status} lang={lang} />
                  ) : (
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${
                        auditLoading
                          ? "border-slate-200 bg-slate-100 text-slate-600"
                          : auditError || !audit
                            ? "border-amber-200 bg-amber-50 text-amber-800"
                            : "border-slate-200 bg-white text-slate-700"
                      }`}
                    >
                      <ShieldCheck className="h-3.5 w-3.5" />
                      {auditLoading ? t.auditChecking : t.auditWaiting}
                    </span>
                  )}

                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
                      healthBadge.tone === "warn"
                        ? "border-amber-200 bg-amber-50 text-amber-800"
                        : healthBadge.tone === "neutral"
                          ? "border-slate-200 bg-slate-100 text-slate-600"
                          : "border-slate-200 bg-white text-slate-700"
                    }`}
                  >
                    <Cpu className="h-3.5 w-3.5 text-teal-700" />
                    {healthBadge.text}
                  </span>

                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${
                      publicDemoMode
                        ? "border-blue-200 bg-blue-50 text-blue-800"
                        : "border-slate-200 bg-slate-100 text-slate-700"
                    }`}
                  >
                    <Lock className="h-3.5 w-3.5" />
                    {publicDemoMode ? t.demoActiveBadge : t.localModeBadge}
                  </span>
                </div>
              </div>

              <div className="lg:col-span-5">
                <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
                  <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-3">
                    <div>
                      <div className="text-[11px] font-bold uppercase tracking-wider text-teal-700">
                        {t.archCardTag}
                      </div>
                      <h2 className="text-sm font-extrabold text-slate-900">{t.archCardTitle}</h2>
                    </div>
                    <Compass className="h-5 w-5 text-teal-700 shrink-0" />
                  </div>

                  <div className="space-y-2.5">
                    {t.archNodes.map((node, idx) => (
                      <div key={node.title} className="rounded-xl border border-slate-200 bg-slate-50/80 p-3">
                        <div className="flex items-center gap-2">
                          <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-teal-700 text-[11px] font-bold text-white">
                            {idx + 1}
                          </span>
                          <span className="text-xs font-bold text-slate-900">{node.title}</span>
                        </div>
                        <p className="mt-1 pl-7 text-xs leading-relaxed text-slate-600">{node.subtitle}</p>
                      </div>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-2.5 pt-1">
                    {t.archHighlights.map((item) => (
                      <div
                        key={item.label}
                        className="rounded-xl border border-teal-200 bg-teal-50/60 p-3 text-center"
                      >
                        <div className="text-base font-extrabold text-teal-800 sm:text-lg">{item.value}</div>
                        <div className="mt-0.5 text-[11px] font-medium text-slate-700">{item.label}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="mx-auto max-w-7xl px-4 py-10 space-y-5">
          <div>
            <div className="text-xs font-bold uppercase tracking-wider text-teal-700">{t.scaleSectionTag}</div>
            <h2 className="mt-1 text-xl font-extrabold text-slate-900 sm:text-2xl">{t.scaleSectionTitle}</h2>
            <p className="mt-1 text-sm text-slate-600">{t.scaleSectionSubtitle}</p>
          </div>

          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
            {t.scaleMetrics.map((m) => (
              <div
                key={m.label}
                className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs flex flex-col justify-between"
              >
                <div>
                  <div className="text-2xl font-extrabold text-teal-800">{m.value}</div>
                  <div className="mt-1 text-sm font-bold text-slate-900">{m.label}</div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{m.detail}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="border-y border-slate-200 bg-white">
          <div className="mx-auto max-w-7xl px-4 py-10 space-y-5">
            <div>
              <div className="text-xs font-bold uppercase tracking-wider text-teal-700">{t.benefitsSectionTag}</div>
              <h2 className="mt-1 text-xl font-extrabold text-slate-900 sm:text-2xl">{t.benefitsSectionTitle}</h2>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {t.benefits.map((card) => {
                const Icon =
                  card.id === "a"
                    ? Layers
                    : card.id === "b"
                      ? SlidersHorizontal
                      : card.id === "c"
                        ? FileSearch
                        : ShieldCheck;
                return (
                  <div key={card.id} className="rounded-xl border border-slate-200 bg-slate-50/70 p-5 space-y-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-teal-700 text-white">
                        <Icon className="h-4 w-4" />
                      </div>
                      <span className="rounded-full border border-teal-200 bg-teal-50 px-2.5 py-0.5 text-[11px] font-bold text-teal-800">
                        {card.badge}
                      </span>
                    </div>
                    <h3 className="text-sm font-extrabold text-slate-900 sm:text-base">{card.title}</h3>
                    <p className="text-xs leading-relaxed text-slate-600 sm:text-sm">{card.description}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        <section className="mx-auto max-w-7xl px-4 py-10 space-y-5">
          <div>
            <div className="text-xs font-bold uppercase tracking-wider text-teal-700">{t.guideSectionTag}</div>
            <h2 className="mt-1 text-xl font-extrabold text-slate-900 sm:text-2xl">{t.guideSectionTitle}</h2>
            <p className="mt-1 text-sm text-slate-600">{t.guideSectionSubtitle}</p>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {t.steps.map((s) => {
              const Icon = s.tab === "gis" ? MapIcon : s.tab === "mcdm" ? SlidersHorizontal : BookOpenCheck;
              return (
                <div
                  key={s.step}
                  className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs flex flex-col justify-between gap-4"
                >
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="rounded-lg bg-slate-900 px-2.5 py-1 text-xs font-extrabold text-white">
                        {s.step}
                      </span>
                      <Icon className="h-4 w-4 text-teal-700" />
                    </div>
                    <h3 className="text-sm font-extrabold text-slate-900">{s.title}</h3>
                    <p className="text-xs leading-relaxed text-slate-600">{s.description}</p>
                  </div>

                  <a
                    href={s.href}
                    onClick={(e) => handleSpaLink(e, onEnterDashboard, s.tab, s.destId)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-teal-700 bg-teal-50/70 px-3.5 py-2 text-xs font-bold text-teal-800 hover:bg-teal-700 hover:text-white transition-colors"
                  >
                    {s.cta}
                    <ArrowRight className="h-3.5 w-3.5" />
                  </a>
                </div>
              );
            })}
          </div>
        </section>

        <section className="mx-auto max-w-7xl px-4 pb-10">
          <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-5 sm:p-6 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Lock className="h-4 w-4 text-amber-800 shrink-0" />
                <h2 className="text-sm font-extrabold text-slate-900 sm:text-base">{t.securityTitle}</h2>
              </div>
              {heavyLimit !== null && (
                <span className="rounded-full border border-amber-300 bg-white px-2.5 py-0.5 text-[11px] font-bold text-amber-900">
                  {lang === "en" ? `Rate Limit: ${heavyLimit} req/min/IP` : `Batas Laju: ${heavyLimit} req/menit/IP`}
                </span>
              )}
            </div>

            <p className="text-xs leading-relaxed text-slate-700 sm:text-sm">{t.securityLead}</p>

            <ul className="grid grid-cols-1 gap-2 sm:grid-cols-2 text-xs text-slate-700">
              {t.securityBullets.map((item) => (
                <li key={item} className="rounded-lg border border-amber-200/80 bg-white/80 px-3 py-2 leading-relaxed">
                  {item}
                </li>
              ))}
            </ul>

            <p className="text-xs font-semibold text-amber-900 pt-1">
              {publicDemoMode ? t.securityModeActive : t.securityModeLocal}
            </p>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white py-4">
        <div className="mx-auto max-w-7xl px-4 flex flex-wrap items-center justify-between gap-3 text-[11px] text-slate-600">
          <span>{t.footerText}</span>
          <div className="flex items-center gap-4 font-semibold">
            <a
              href="/dashboard"
              onClick={(e) => handleSpaLink(e, onEnterDashboard, "gis")}
              className="text-teal-800 hover:underline"
            >
              {t.footerDashboard}
            </a>
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="text-slate-700 hover:underline"
            >
              {t.footerGithub}
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
