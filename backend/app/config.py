"""Application configuration, Drive D cache redirection, LLM provider resolution, and PDF allowlist."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv as _dotenv_load
from gmaps_research.config import load_dotenv as _fallback_load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATH = PROJECT_ROOT / ".env"
if _ENV_PATH.is_file():
    _dotenv_load(_ENV_PATH, override=False, encoding="utf-8-sig")
else:
    _fallback_load_dotenv(_ENV_PATH)

# Redirect all ML caches to Drive D on Windows before importing sentence_transformers.
if os.name == "nt":
    os.environ.setdefault("UV_CACHE_DIR", r"D:\OpenBot-Cache\uv")
    os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")
    os.environ.setdefault("PIP_CACHE_DIR", r"D:\OpenBot-Cache\pip")
    os.environ.setdefault("OLLAMA_MODELS", r"D:\OpenBot-Cache\ollama")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "ya", "on"}:
        return True
    if val in {"0", "false", "no", "tidak", "off"}:
        return False
    return default


def _env_optional_bool(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "ya", "on"}:
        return True
    if val in {"0", "false", "no", "tidak", "off"}:
        return False
    return None


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


def _env_csv_tuple(name: str) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())

GMAPS_TOOLKIT_ROOT = Path(
    os.environ.get("GMAPS_TOOLKIT_ROOT", r"C:\Users\adimhsd\OpenBot\Shared\gmaps-research-toolkit")
).resolve()

DB_PATH = Path(
    os.environ.get("IRTDSS_DB_PATH", str(PROJECT_ROOT / "data" / "irtdss.db"))
).resolve()
VECTOR_INDEX_DIR_RAW = os.environ.get("IRTDSS_VECTOR_INDEX_DIR", "").strip()
VECTOR_INDEX_DIR: Path | None = Path(VECTOR_INDEX_DIR_RAW).resolve() if VECTOR_INDEX_DIR_RAW else None

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
IRTDSS_HOST = os.environ.get("IRTDSS_HOST", "127.0.0.1")
IRTDSS_PORT = int(os.environ.get("IRTDSS_PORT", "8020"))

LLM_PROVIDER_RAW = os.environ.get("LLM_PROVIDER", "").strip().lower()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
OPENAI_BASE_URL = (
    os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    or "https://api.openai.com/v1"
).rstrip("/")
OPENAI_TIMEOUT_S = float(os.environ.get("OPENAI_TIMEOUT_S", "60") or "60")

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:5175",
    "http://localhost:5175",
    "http://127.0.0.1:8020",
    "http://localhost:8020",
)

PUBLIC_DEMO_MODE = _env_bool("PUBLIC_DEMO_MODE", False)
_DEFAULT_RAG_MODE_RAW = os.environ.get("DEFAULT_RAG_MODE", "strict_retrieval").strip().lower() or "strict_retrieval"
DEFAULT_RAG_MODE: Literal["strict_retrieval", "slm_synthesis"] = (
    "slm_synthesis" if _DEFAULT_RAG_MODE_RAW == "slm_synthesis" else "strict_retrieval"
)
ENABLE_OPENAI_SYNTHESIS = _env_optional_bool("ENABLE_OPENAI_SYNTHESIS")
ENABLE_OLLAMA_SYNTHESIS = _env_optional_bool("ENABLE_OLLAMA_SYNTHESIS")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()
RATE_LIMIT_ENABLED = _env_bool("RATE_LIMIT_ENABLED", True)
RATE_LIMIT_WINDOW_SECONDS = _env_int("RATE_LIMIT_WINDOW_SECONDS", 60, minimum=1)
RATE_LIMIT_HEAVY_PER_MIN = _env_int("RATE_LIMIT_HEAVY_PER_MIN", 15, minimum=0)
RATE_LIMIT_LLM_PER_MIN = _env_int("RATE_LIMIT_LLM_PER_MIN", 6, minimum=0)
TRUST_PROXY_HEADERS = _env_bool("TRUST_PROXY_HEADERS", True)
CORS_ALLOW_ORIGINS: tuple[str, ...] = _env_csv_tuple("CORS_ALLOW_ORIGINS") or DEFAULT_CORS_ORIGINS
LOG_RAG_CHATS_TO_DB = _env_optional_bool("LOG_RAG_CHATS_TO_DB")
ENABLE_API_DOCS = _env_optional_bool("ENABLE_API_DOCS")
RAG_LAZY_LOAD_MODELS = _env_bool("RAG_LAZY_LOAD_MODELS", False)
RAG_IDLE_UNLOAD_MINUTES = _env_float("RAG_IDLE_UNLOAD_MINUTES", 0.0, minimum=0.0)

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"
RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_RETRIEVAL_MODE = "hybrid_rerank"
RERANK_CE_MIN_SCORE = -5.2
RERANK_CE_SOFT_SCORE = -3.0
RERANK_CE_HIGH_SCORE = -1.5
DENSE_MIN_SCORE = 0.805
BM25_MIN_SCORE = 2.0
SUBSTANTIVE_OVERLAP_MIN_RATIO = 0.14
DEFAULT_SLM_MODEL = "llama3.2:3b"
SUPPORTED_SLM_MODELS: tuple[str, ...] = (
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "llama3.2:3b",
    "qwen2.5:7b",
)

SUPPORTED_OPENAI_MODELS: tuple[str, ...] = (
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
)

MODEL_PROFILES: dict[str, dict[str, str]] = {
    "qwen2.5:1.5b": {
        "parameter_size": "1.5B (4-bit)",
        "approx_size": "986 MB",
        "vram_note": "Sangat ringan (~2.5-3.0 GiB), cocok untuk latensi tercepat.",
    },
    "qwen2.5:3b": {
        "parameter_size": "3B (4-bit)",
        "approx_size": "1.9 GB",
        "vram_note": "Menengah (~3.8-4.2 GiB), perlu dipantau tingkat kehati-hatian menjawab.",
    },
    "llama3.2:3b": {
        "parameter_size": "3B (4-bit)",
        "approx_size": "2.0 GB",
        "vram_note": "Seimbang kecepatan dan akurasi (~4.4-4.6 GiB), kandidat utama MVP.",
    },
    "qwen2.5:7b": {
        "parameter_size": "7B (4-bit)",
        "approx_size": "4.7 GB",
        "vram_note": "Kepatuhan sitasi tertinggi (~6.7-7.2 GiB dari 8 GiB VRAM), lebih lambat.",
    },
}

OPENAI_MODEL_PROFILES: dict[str, dict[str, str]] = {
    "gpt-4o-mini": {
        "parameter_size": "Cloud API",
        "approx_size": "OpenAI Managed",
        "vram_note": "Tanpa VRAM lokal (inferensi cloud OpenAI).",
        "cost_note": "Berbayar per token (hemat biaya, cocok untuk produksi dan evaluasi cepat).",
    },
    "gpt-4o": {
        "parameter_size": "Cloud API",
        "approx_size": "OpenAI Managed",
        "vram_note": "Tanpa VRAM lokal (inferensi cloud OpenAI).",
        "cost_note": "Berbayar per token (kapasitas penalaran tinggi, biaya lebih besar).",
    },
    "gpt-4.1-mini": {
        "parameter_size": "Cloud API",
        "approx_size": "OpenAI Managed",
        "vram_note": "Tanpa VRAM lokal (inferensi cloud OpenAI).",
        "cost_note": "Berbayar per token (kepatuhan instruksi dan sitasi tinggi).",
    },
    "gpt-4.1-nano": {
        "parameter_size": "Cloud API",
        "approx_size": "OpenAI Managed",
        "vram_note": "Tanpa VRAM lokal (inferensi cloud OpenAI).",
        "cost_note": "Berbayar per token (sangat cepat dan biaya paling rendah).",
    },
}

ALLOWED_PDF_FILENAMES: dict[str, str] = {
    "01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf": "Peraturan Bupati Kuningan No. 90 Tahun 2020 tentang RIPPARKAB 2020-2028",
    "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf": "Peraturan Daerah Kabupaten Kuningan No. 26 Tahun 2011 tentang RTRW 2011-2031",
    "03_perda_kuningan_02_2013_penyelenggaraan_kepariwisataan.pdf": "Peraturan Daerah Kabupaten Kuningan No. 2 Tahun 2013 tentang Penyelenggaraan Kepariwisataan",
    "04_perbup_kuningan_31_2020_aplikasi_dtw.pdf": "Peraturan Bupati Kuningan No. 31 Tahun 2020 tentang Pengembangan Pariwisata Melalui Aplikasi DTW",
    "05_permenparekraf_09_2021_destinasi_pariwisata_berkelanjutan.pdf": "Permenparekraf RI No. 9 Tahun 2021 tentang Pedoman Destinasi Pariwisata Berkelanjutan",
}

PDF_INDEX_CATALOG: dict[str, dict[str, str]] = {
    "01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf": {
        "doc_prefix": "PDF_RIPPARKAB",
        "short_label": "Perbup 90/2020 RIPPARKAB",
        "source_type": "ripparda_policy_open",
        "year": "2020",
        "license": "JDIH BPK / Dokumen Publik Pemerintah",
        "title": ALLOWED_PDF_FILENAMES["01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf"],
    },
    "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf": {
        "doc_prefix": "PDF_RTRW",
        "short_label": "Perda 26/2011 RTRW",
        "source_type": "government_regulation_open",
        "year": "2011",
        "license": "JDIH BPK / Dokumen Publik Pemerintah",
        "title": ALLOWED_PDF_FILENAMES["02_perda_kuningan_26_2011_rtrw_2011_2031.pdf"],
    },
    "03_perda_kuningan_02_2013_penyelenggaraan_kepariwisataan.pdf": {
        "doc_prefix": "PDF_PERDA02",
        "short_label": "Perda 2/2013 Kepariwisataan",
        "source_type": "government_regulation_open",
        "year": "2013",
        "license": "JDIH BPK / Dokumen Publik Pemerintah",
        "title": ALLOWED_PDF_FILENAMES["03_perda_kuningan_02_2013_penyelenggaraan_kepariwisataan.pdf"],
    },
    "04_perbup_kuningan_31_2020_aplikasi_dtw.pdf": {
        "doc_prefix": "PDF_DTW",
        "short_label": "Perbup 31/2020 Aplikasi DTW",
        "source_type": "government_regulation_open",
        "year": "2020",
        "license": "JDIH BPK / Dokumen Publik Pemerintah",
        "title": ALLOWED_PDF_FILENAMES["04_perbup_kuningan_31_2020_aplikasi_dtw.pdf"],
    },
    "05_permenparekraf_09_2021_destinasi_pariwisata_berkelanjutan.pdf": {
        "doc_prefix": "PDF_PERMEN09",
        "short_label": "Permenparekraf 9/2021",
        "source_type": "government_regulation_open",
        "year": "2021",
        "license": "JDIH Kemenparekraf / Dokumen Publik",
        "title": ALLOWED_PDF_FILENAMES["05_permenparekraf_09_2021_destinasi_pariwisata_berkelanjutan.pdf"],
    },
}


def resolve_llm_provider(configured_provider: str | None, openai_api_key: str) -> Literal["openai", "ollama"]:
    """Resolve active LLM provider with safe fallback to ollama when OpenAI key is empty."""
    raw = str(configured_provider or "").strip().lower()
    has_key = bool(str(openai_api_key or "").strip())
    if raw == "ollama":
        return "ollama"
    if raw == "openai":
        return "openai" if has_key else "ollama"
    return "openai" if has_key else "ollama"


def map_doc_id_to_pdfs(doc_id: str) -> tuple[str | None, list[str]]:
    """Map a corpus doc_id deterministically to its primary and secondary official PDFs."""
    key = str(doc_id or "").strip().upper()
    if key.startswith("RIPPARKAB_"):
        return "01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf", []
    if key in {"RTRW_001", "RTRW_002"}:
        return "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf", []
    if key.startswith("RTRW_"):
        return (
            "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf",
            ["01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf"],
        )
    if key in {"REG_001", "REG_002"}:
        return "03_perda_kuningan_02_2013_penyelenggaraan_kepariwisataan.pdf", []
    if key == "REG_003":
        return "04_perbup_kuningan_31_2020_aplikasi_dtw.pdf", []
    if key == "REG_004":
        return "05_permenparekraf_09_2021_destinasi_pariwisata_berkelanjutan.pdf", []
    return None, []


def map_doc_id_to_regulation_family(doc_id: str) -> str | None:
    """Map both curated corpus IDs and PDF chunk IDs to their parent regulation family."""
    key = str(doc_id or "").strip().upper()
    if not key:
        return None
    if key.startswith("RIPPARKAB_") or key.startswith("PDF_RIPPARKAB_"):
        return "01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf"
    if key.startswith("RTRW_") or key.startswith("PDF_RTRW_"):
        return "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf"
    if key in {"REG_001", "REG_002"} or key.startswith("PDF_PERDA02_"):
        return "03_perda_kuningan_02_2013_penyelenggaraan_kepariwisataan.pdf"
    if key == "REG_003" or key.startswith("PDF_DTW_"):
        return "04_perbup_kuningan_31_2020_aplikasi_dtw.pdf"
    if key == "REG_004" or key.startswith("PDF_PERMEN09_"):
        return "05_permenparekraf_09_2021_destinasi_pariwisata_berkelanjutan.pdf"
    if key.startswith("BPS_"):
        return "BPS_STATS"
    return None


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings object injectable for tests."""

    project_root: Path = PROJECT_ROOT
    toolkit_root: Path = GMAPS_TOOLKIT_ROOT
    db_path: Path = DB_PATH
    vector_index_dir: Path | None = VECTOR_INDEX_DIR
    ollama_base_url: str = OLLAMA_BASE_URL
    host: str = IRTDSS_HOST
    port: int = IRTDSS_PORT
    llm_provider: str = LLM_PROVIDER_RAW
    openai_api_key: str = field(default=OPENAI_API_KEY, repr=False)
    openai_model: str = OPENAI_MODEL
    openai_base_url: str = OPENAI_BASE_URL
    openai_timeout_s: float = OPENAI_TIMEOUT_S
    admin_token: str = field(default=ADMIN_TOKEN, repr=False)
    public_demo_mode: bool = PUBLIC_DEMO_MODE
    default_rag_mode: Literal["strict_retrieval", "slm_synthesis"] = DEFAULT_RAG_MODE
    enable_openai_synthesis: bool | None = ENABLE_OPENAI_SYNTHESIS
    enable_ollama_synthesis: bool | None = ENABLE_OLLAMA_SYNTHESIS
    rate_limit_enabled: bool = RATE_LIMIT_ENABLED
    rate_limit_window_seconds: int = RATE_LIMIT_WINDOW_SECONDS
    rate_limit_heavy_per_min: int = RATE_LIMIT_HEAVY_PER_MIN
    rate_limit_llm_per_min: int = RATE_LIMIT_LLM_PER_MIN
    trust_proxy_headers: bool = TRUST_PROXY_HEADERS
    cors_allow_origins: tuple[str, ...] = CORS_ALLOW_ORIGINS
    log_rag_chats_to_db: bool | None = LOG_RAG_CHATS_TO_DB
    enable_api_docs: bool | None = ENABLE_API_DOCS
    rag_lazy_load_models: bool = RAG_LAZY_LOAD_MODELS
    rag_idle_unload_minutes: float = RAG_IDLE_UNLOAD_MINUTES

    @property
    def resolved_vector_index_dir(self) -> Path:
        if self.vector_index_dir is not None:
            return Path(self.vector_index_dir).resolve()
        return (Path(self.db_path).resolve().parent / "vector_index")

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.strip())

    @property
    def admin_token_configured(self) -> bool:
        return bool(self.admin_token and self.admin_token.strip())

    @property
    def openai_synthesis_enabled(self) -> bool:
        if self.enable_openai_synthesis is not None:
            return bool(self.enable_openai_synthesis)
        return not self.public_demo_mode

    @property
    def ollama_synthesis_enabled(self) -> bool:
        if self.enable_ollama_synthesis is not None:
            return bool(self.enable_ollama_synthesis)
        return not self.public_demo_mode

    @property
    def llm_synthesis_enabled(self) -> bool:
        return self.openai_synthesis_enabled or self.ollama_synthesis_enabled

    @property
    def resolved_default_rag_mode(self) -> Literal["strict_retrieval", "slm_synthesis"]:
        if not self.llm_synthesis_enabled:
            return "strict_retrieval"
        if self.openai_synthesis_enabled and not self.ollama_synthesis_enabled and not self.openai_configured:
            return "strict_retrieval"
        return self.default_rag_mode

    @property
    def should_log_rag_chats(self) -> bool:
        if self.log_rag_chats_to_db is not None:
            return bool(self.log_rag_chats_to_db)
        return not self.public_demo_mode

    @property
    def api_docs_enabled(self) -> bool:
        if self.enable_api_docs is not None:
            return bool(self.enable_api_docs)
        return not self.public_demo_mode

    @property
    def active_llm_provider(self) -> Literal["openai", "ollama"]:
        return resolve_llm_provider(self.llm_provider, self.openai_api_key)

    @property
    def supported_openai_models(self) -> tuple[str, ...]:
        items: list[str] = []
        default_m = (self.openai_model or "").strip()
        if default_m:
            items.append(default_m)
        for m in SUPPORTED_OPENAI_MODELS:
            if m not in items:
                items.append(m)
        return tuple(items)


def is_openai_model(model_name: str, settings: AppSettings) -> bool:
    """Return True when model_name belongs to the supported OpenAI catalog."""
    name = (model_name or "").strip()
    return name in settings.supported_openai_models


def resolve_provider_and_model(
    settings: AppSettings,
    provider: str | None,
    model: str | None,
) -> tuple[Literal["ollama", "openai"], str]:
    """Validate and resolve (provider, model_name) pair for RAG synthesis."""
    prov = (provider or "").strip().lower() or None
    req_model = (model or "").strip() or None

    if prov == "openai":
        chosen = req_model or settings.openai_model or "gpt-4o-mini"
        if chosen not in settings.supported_openai_models:
            raise ValueError(
                f"Model OpenAI {chosen!r} tidak didukung. Pilihan: {list(settings.supported_openai_models)}."
            )
        return "openai", chosen

    if prov == "ollama":
        chosen = req_model or DEFAULT_SLM_MODEL
        if chosen not in SUPPORTED_SLM_MODELS:
            raise ValueError(
                f"Model Ollama {chosen!r} tidak didukung. Pilihan: {list(SUPPORTED_SLM_MODELS)}."
            )
        return "ollama", chosen

    if prov is not None:
        raise ValueError(f"Penyedia LLM {provider!r} tidak didukung. Pilih 'ollama' atau 'openai'.")

    if req_model is not None:
        if req_model in SUPPORTED_SLM_MODELS:
            return "ollama", req_model
        if req_model in settings.supported_openai_models:
            return "openai", req_model
        supported = list(SUPPORTED_SLM_MODELS) + list(settings.supported_openai_models)
        raise ValueError(
            f"Model {req_model!r} tidak termasuk daftar yang didukung: {supported}."
        )

    if settings.openai_synthesis_enabled and not settings.ollama_synthesis_enabled:
        return "openai", settings.openai_model or "gpt-4o-mini"
    if settings.ollama_synthesis_enabled and not settings.openai_synthesis_enabled:
        return "ollama", DEFAULT_SLM_MODEL

    active = settings.active_llm_provider
    if active == "openai":
        return "openai", settings.openai_model or "gpt-4o-mini"
    return "ollama", DEFAULT_SLM_MODEL
