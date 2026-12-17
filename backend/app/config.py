"""Application configuration, Drive D cache redirection, and PDF allowlist."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Redirect all ML caches to Drive D before importing gmaps_research or sentence_transformers.
os.environ.setdefault("UV_CACHE_DIR", r"D:\OpenBot-Cache\uv")
os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")
os.environ.setdefault("PIP_CACHE_DIR", r"D:\OpenBot-Cache\pip")
os.environ.setdefault("OLLAMA_MODELS", r"D:\OpenBot-Cache\ollama")

from gmaps_research.config import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

GMAPS_TOOLKIT_ROOT = Path(
    os.environ.get("GMAPS_TOOLKIT_ROOT", r"C:\Users\adimhsd\OpenBot\Shared\gmaps-research-toolkit")
).resolve()

DB_PATH = Path(
    os.environ.get("IRTDSS_DB_PATH", str(PROJECT_ROOT / "data" / "irtdss.db"))
).resolve()

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
IRTDSS_HOST = os.environ.get("IRTDSS_HOST", "127.0.0.1")
IRTDSS_PORT = int(os.environ.get("IRTDSS_PORT", "8020"))

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"
RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_SLM_MODEL = "llama3.2:3b"
SUPPORTED_SLM_MODELS: tuple[str, ...] = (
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "llama3.2:3b",
    "qwen2.5:7b",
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

ALLOWED_PDF_FILENAMES: dict[str, str] = {
    "01_perbup_kuningan_90_2020_ripparkab_2020_2028.pdf": "Peraturan Bupati Kuningan No. 90 Tahun 2020 tentang RIPPARKAB 2020-2028",
    "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf": "Peraturan Daerah Kabupaten Kuningan No. 26 Tahun 2011 tentang RTRW 2011-2031",
    "03_perda_kuningan_02_2013_penyelenggaraan_kepariwisataan.pdf": "Peraturan Daerah Kabupaten Kuningan No. 2 Tahun 2013 tentang Penyelenggaraan Kepariwisataan",
    "04_perbup_kuningan_31_2020_aplikasi_dtw.pdf": "Peraturan Bupati Kuningan No. 31 Tahun 2020 tentang Pengembangan Pariwisata Melalui Aplikasi DTW",
    "05_permenparekraf_09_2021_destinasi_pariwisata_berkelanjutan.pdf": "Permenparekraf RI No. 9 Tahun 2021 tentang Pedoman Destinasi Pariwisata Berkelanjutan",
}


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


@dataclass(frozen=True)
class AppSettings:
    """Runtime settings object injectable for tests."""

    project_root: Path = PROJECT_ROOT
    toolkit_root: Path = GMAPS_TOOLKIT_ROOT
    db_path: Path = DB_PATH
    ollama_base_url: str = OLLAMA_BASE_URL
    host: str = IRTDSS_HOST
    port: int = IRTDSS_PORT
