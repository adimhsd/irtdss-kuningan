"""CPU-pinned Hybrid RAG index (BM25 + FAISS multilingual-e5-base + optional CPU Cross-Encoder) & LLM prompts."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import logging
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Ensure Drive D offline cache before loading SentenceTransformer / CrossEncoder on Windows.
if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from gmaps_research.primary_corpus import anonymize_pii
from gmaps_research.rag_dss import (
    HybridRagIndex,
    _rag_tokenize,
    generate_grounded_dss_brief,
    load_policy_corpus,
)

from app.config import (
    BM25_MIN_SCORE,
    DENSE_MIN_SCORE,
    EMBEDDING_MODEL_NAME,
    PDF_INDEX_CATALOG,
    RERANK_CE_HIGH_SCORE,
    RERANK_CE_MIN_SCORE,
    RERANK_CE_SOFT_SCORE,
    RERANKER_MODEL_NAME,
    SUBSTANTIVE_OVERLAP_MIN_RATIO,
)
from app.db import get_connection

if TYPE_CHECKING:
    from app.services.data_loader import DataStore

logger = logging.getLogger(__name__)

VALID_RETRIEVAL_MODES = frozenset({"hybrid", "hybrid_rerank", "bm25", "dense"})
PUBLIC_CORPUS_SOURCE_TYPES = frozenset(
    {"ripparda_policy_open", "government_regulation_open", "bps_statistics_open"}
)

ABSTENTION_RESPONSE_TEXT = (
    "Informasi tidak ditemukan dalam korpus kebijakan maupun profil spasial yang tersedia "
    "(bukti rujukan tidak mencukupi untuk menjawab pertanyaan ini secara terverifikasi)."
)

_QUERY_BOILERPLATE_TOKENS: frozenset[str] = frozenset(
    {
        "apa",
        "apakah",
        "siapa",
        "kapan",
        "dimana",
        "mana",
        "berapa",
        "bagaimana",
        "mengapa",
        "kenapa",
        "bisakah",
        "tolong",
        "sebutkan",
        "jelaskan",
        "bandingkan",
        "apabila",
        "bila",
        "antara",
        "terhadap",
        "mengenai",
        "tentang",
        "kabupaten",
        "kuningan",
        "daerah",
        "wilayah",
        "tahun",
        "jumlah",
        "total",
        "saat",
        "ini",
        "memiliki",
        "punya",
        "dalam",
        "untuk",
        "secara",
        "berdasarkan",
        "menurut",
        "ketentuan",
        "aturan",
        "peraturan",
        "kebijakan",
        "kota",
        "indonesia",
        "yang",
        "dan",
        "atau",
        "hari",
        "bulan",
        "depan",
        "lalu",
        "terkini",
        "sekarang",
    }
)

SYS_PROMPT_IRTDSS = (
    "Anda adalah asisten resmi Sistem Pendukung Keputusan Pariwisata Daerah (IRTDSS/SIMPARDA) Kabupaten Kuningan. "
    "Jawab pertanyaan pengguna dalam Bahasa Indonesia yang jelas, ringkas, dan mudah dipahami pengambil kebijakan (3 sampai 5 poin bullet terstruktur) "
    "HANYA berdasarkan [PROFIL_SPASIAL_MCDM] (jika disertakan) dan [DOKUMEN_KEBIJAKAN_RESMI] pada giliran pengguna terakhir. "
    "ATURAN WAJIB SITASI: setiap poin jawaban WAJIB ditutup minimal satu kode sumber persis di dalam tanda kurung siku [], "
    "misalnya [RTRW_011], [RIPPARKAB_006], [PDF_RTRW_P042_C29, Hal. 42], atau [PROFIL_SPASIAL_MCDM]. Jangan menulis kode dokumen tanpa tanda kurung siku dan jangan mengarang kode baru atau angka baru. "
    "ATURAN ANTI-PENOLAKAN BERLEBIHAN: apabila tersedia potongan dokumen yang relevan pada konteks, Anda WAJIB menjawab berdasarkan bukti tersebut dan dilarang menolak. "
    "Hanya jika topik pertanyaan benar-benar berada di luar pariwisata, tata ruang, akomodasi, atau kebijakan Kabupaten Kuningan, jawab persis: "
    "'Informasi tidak ditemukan dalam korpus kebijakan maupun profil spasial yang tersedia.' "
    "Jangan pernah menyalin kode contoh [CONTOH_001] atau [CONTOH_002] ke jawaban nyata; gunakan HANYA kode [DOC_ID] yang tercantum pada daftar valid di giliran pengguna terakhir."
)

SYS_PROMPT_IRTDSS_OPENAI = (
    "Anda adalah asisten resmi Sistem Pendukung Keputusan Pariwisata Daerah (IRTDSS/SIMPARDA) Kabupaten Kuningan. "
    "Jawab pertanyaan pengguna dalam Bahasa Indonesia yang jelas, ringkas, dan mudah dipahami pengambil kebijakan (3 sampai 5 poin bullet terstruktur) "
    "HANYA berdasarkan potongan [DOKUMEN_KEBIJAKAN_RESMI] pada giliran pengguna terakhir. "
    "ATURAN WAJIB SITASI: setiap poin jawaban WAJIB ditutup minimal satu kode sumber persis di dalam tanda kurung siku [], "
    "seperti [RTRW_011], [RIPPARKAB_006], [PDF_RTRW_P042_C29, Hal. 42], atau [BPS_001]. Jangan menulis kode dokumen tanpa tanda kurung siku dan jangan mengarang kode baru atau angka baru. "
    "ATURAN ANTI-PENOLAKAN BERLEBIHAN: selama tersedia kutipan kebijakan pada konteks yang menjawab sebagian atau seluruh pertanyaan, Anda WAJIB merangkum jawaban yang berguna dan dilarang menolak. "
    "Hanya jika topik pertanyaan benar-benar berada di luar pariwisata, tata ruang, akomodasi, atau kebijakan Kabupaten Kuningan, jawab persis: "
    "'Informasi tidak ditemukan dalam korpus kebijakan yang tersedia.' "
    "Jangan pernah menyalin kode contoh [CONTOH_001] atau [CONTOH_002] ke jawaban nyata; gunakan HANYA kode [DOC_ID] yang tercantum pada daftar valid di giliran pengguna terakhir."
)

FEW_SHOT_USER = (
    "[DOKUMEN_KEBIJAKAN_RESMI]\n"
    "Kutipan 1 [CONTOH_001] (Peraturan Contoh No. 1 Tahun 2020 | Pasal 10): "
    "Kawasan selatan ditetapkan sebagai prioritas pemerataan infrastruktur akses dan penginapan berbasis masyarakat.\n\n"
    "Kode [DOC_ID] yang valid untuk dikutip: [CONTOH_001]\n"
    "Pertanyaan Pengguna: Mengapa kawasan selatan menjadi prioritas pembangunan?"
)

FEW_SHOT_ASSISTANT = (
    "- Kawasan selatan ditetapkan sebagai prioritas pemerataan infrastruktur akses wisata daerah [CONTOH_001].\n"
    "- Pengembangan fasilitas penginapan diarahkan berbasis pemberdayaan masyarakat lokal sesuai amanat regulasi [CONTOH_001]."
)

FEW_SHOT_USER_OLLAMA_2 = (
    "[PROFIL_SPASIAL_MCDM]\n"
    "kecamatan: Contoh Selatan\n"
    "marcos_rank: #25 (marcos_score: 0.2200)\n"
    "nearest_health_km: 12.50\n\n"
    "[DOKUMEN_KEBIJAKAN_RESMI]\n"
    "Kutipan 1 [CONTOH_002] (Peraturan Contoh | Pasal 18, Hal. 12): "
    "Wilayah selatan diarahkan menjadi prioritas aksesibilitas dan layanan medis wisata.\n\n"
    "Kode [DOC_ID] yang valid untuk dikutip: [PROFIL_SPASIAL_MCDM], [CONTOH_002]\n"
    "Pertanyaan Pengguna: Mengapa wilayah Contoh Selatan perlu prioritas aksesibilitas?"
)

FEW_SHOT_ASSISTANT_OLLAMA_2 = (
    "- Contoh Selatan berada pada peringkat MARCOS #25 (skor 0.2200) dengan jarak faskes terdekat 12.50 km [PROFIL_SPASIAL_MCDM].\n"
    "- Wilayah selatan diarahkan menjadi prioritas pembangunan aksesibilitas dan layanan medis wisata [CONTOH_002]."
)

FEW_SHOT_USER_OPENAI_2 = (
    "[DOKUMEN_KEBIJAKAN_RESMI]\n"
    "Kutipan 1 [CONTOH_002] (Peraturan Contoh No. 2 Tahun 2021 | Pasal 5): "
    "Pencadangan usaha mikro dan kecil wajib diprioritaskan di zona tertinggal.\n\n"
    "Kode [DOC_ID] yang valid untuk dikutip: [CONTOH_002]\n"
    "Pertanyaan Pengguna: Bagaimana arahan dukungan usaha kecil di wilayah selatan?"
)

FEW_SHOT_ASSISTANT_OPENAI_2 = (
    "- Pelaku usaha mikro dan kecil wajib memperoleh perlindungan pencadangan usaha di zona tertinggal [CONTOH_002]."
)


def build_subtype_methodology_note(subtype_labels: list[str] | None) -> str:
    """Build transparent methodological disclosure for thematic tourism subtype inventory answers."""
    labels = [str(x).strip() for x in (subtype_labels or []) if str(x).strip()]
    if not labels:
        return ""
    label_str = ", ".join(labels)
    return (
        f"Catatan metodologi: Daftar dan sebaran objek sub-jenis wisata ({label_str}) berikut bersumber dari "
        "inventarisasi resmi Perbup 90/2020 (RIPPARKAB Pasal 23) dan dokumen peraturan daerah yang terambil, "
        "bukan peringkat skor komposit MCDM umum."
    )


def _extract_substantive_tokens(text: str) -> list[str]:
    toks = _rag_tokenize(text)
    out: list[str] = []
    seen: set[str] = set()
    for tok in toks:
        if len(tok) < 3 or tok in _QUERY_BOILERPLATE_TOKENS:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _stem_variants(tok: str) -> set[str]:
    t = tok.lower()
    variants = {t}
    if len(t) >= 5:
        variants.add(t[:5])
    for pref in ("meng", "meny", "memb", "memp", "mend", "peng", "peny", "pemb", "pem", "men", "pen", "per", "ber", "ter", "mem", "me", "pe", "di", "ke", "se"):
        if t.startswith(pref) and len(t) - len(pref) >= 4:
            variants.add(t[len(pref) :])
    for suff in ("kannya", "annya", "inya", "kan", "nya", "an", "i"):
        if t.endswith(suff) and len(t) - len(suff) >= 4:
            variants.add(t[: -len(suff)])
    return {v for v in variants if len(v) >= 4}


def _corpus_hit_has_signal(hit: dict[str, Any], base_mode: str) -> bool:
    bm = float(hit.get("bm25_score") or 0.0)
    dn = float(hit.get("dense_score") or 0.0)
    if base_mode == "bm25":
        return bm > 0.0
    if base_mode == "dense":
        return dn > 0.0
    return bm > 0.0 or dn > 0.0


def _is_hf_offline() -> bool:
    raw = os.environ.get("HF_HUB_OFFLINE")
    if raw is not None and raw.strip():
        val = raw.strip().lower()
        if val in {"0", "false", "no", "tidak", "off"}:
            return False
        if val in {"1", "true", "yes", "ya", "on"}:
            return True
    return os.name == "nt"


def _trim_linux_heap() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
        return True
    except Exception:
        return False


def _load_cpu_embedder(model_name: str) -> SentenceTransformer:
    offline = _is_hf_offline()
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=offline)
    except TypeError:
        return SentenceTransformer(model_name, device="cpu")


def _load_cpu_reranker(model_name: str) -> CrossEncoder:
    offline = _is_hf_offline()
    try:
        return CrossEncoder(model_name, device="cpu", max_length=512, local_files_only=offline)
    except TypeError:
        return CrossEncoder(model_name, device="cpu", max_length=512)


def _format_page_label(page_start: int | None, page_end: int | None) -> str | None:
    if page_start is None or int(page_start) <= 0:
        return None
    ps = int(page_start)
    pe = int(page_end) if page_end is not None and int(page_end) > 0 else ps
    return f"Hal. {ps}" if ps == pe else f"Hal. {ps}-{pe}"


def _format_citation_tag(hit: dict[str, Any]) -> str:
    doc_id = str(hit.get("doc_id") or "").strip()
    page_label = str(hit.get("page_label") or "").strip()
    if page_label:
        return f"[{doc_id}, {page_label}]"
    return f"[{doc_id}]"


class RagService:
    """CPU-pinned retrieval and structured prompt builder preserving 100% GPU VRAM for Ollama."""

    def __init__(
        self,
        data_store: DataStore,
        *,
        load_reranker_eager: bool = False,
        db_path: Path | None = None,
        vector_index_dir: Path | None = None,
        lazy_load_models: bool = False,
        idle_unload_minutes: float = 0.0,
    ) -> None:
        self.data_store = data_store
        self.db_path = Path(db_path).resolve() if db_path is not None else None
        self.vector_index_dir = Path(vector_index_dir).resolve() if vector_index_dir is not None else None
        self.embedding_model_name = EMBEDDING_MODEL_NAME
        self.reranker_model_name = RERANKER_MODEL_NAME
        self.embedding_device = "cpu"
        self.contains_google_text = False
        self.lazy_load_models = bool(lazy_load_models)
        self.idle_unload_minutes = max(0.0, float(idle_unload_minutes or 0.0))

        self._embedder_lock = threading.RLock()
        self._index_lock = threading.RLock()
        self._active_inferences = 0
        self._last_model_activity: float | None = None
        self._embedding_dim: int | None = None
        self._dense_backend_name = "native_faiss_sentence_transformers"

        self._policy_docs = load_policy_corpus(self.data_store.policy_corpus_path)
        self._policy_sources = sorted(
            {
                str(getattr(doc, "source_type", "") or "").strip().lower()
                for doc in self._policy_docs
                if str(getattr(doc, "source_type", "") or "").strip()
            }
        )

        self.embedder: Any = None
        self.reranker: Any = None
        self.index: HybridRagIndex | None = None

        # Persistent 5-PDF chunk index state (loaded atomically from disk + SQLite)
        self._pdf_chunks: list[dict[str, Any]] = []
        self._pdf_faiss_index: Any = None
        self._pdf_doc_tokens: list[list[str]] = []
        self._pdf_doc_tfs: list[Counter[str]] = []
        self._pdf_df: Counter[str] = Counter()
        self._pdf_avg_dl: float = 1.0
        self._pdf_indexed_files_count: int = 0
        self._pdf_index_size_bytes: int = 0

        if not self.lazy_load_models:
            self._ensure_embedder()
            if load_reranker_eager:
                self._get_reranker()
            self._ensure_corpus_index()

        if self.db_path is not None and self.vector_index_dir is not None:
            self.reload_pdf_index()

    @property
    def pdf_faiss_path(self) -> Path | None:
        if self.vector_index_dir is None:
            return None
        return self.vector_index_dir / "pdf_chunks.faiss"

    @property
    def embedding_dim(self) -> int | None:
        if self.index is not None and self.index.embedding_dim is not None:
            return int(self.index.embedding_dim)
        return self._embedding_dim

    @contextlib.contextmanager
    def inference_guard(self):
        with self._embedder_lock:
            self._active_inferences += 1
        try:
            yield
        finally:
            with self._embedder_lock:
                self._active_inferences = max(0, self._active_inferences - 1)
                if self.embedder is not None or self.reranker is not None or self.index is not None:
                    self._last_model_activity = time.monotonic()

    def _ensure_embedder(self) -> Any:
        with self._embedder_lock:
            if self.embedder is None:
                self.embedder = _load_cpu_embedder(self.embedding_model_name)
            self._last_model_activity = time.monotonic()
            return self.embedder

    def _ensure_corpus_index(self) -> HybridRagIndex:
        with self._embedder_lock:
            if self.index is None:
                embedder = self._ensure_embedder()
                # Pass explicit CPU embedder so gmaps_research.HybridRagIndex never touches CUDA VRAM.
                idx = HybridRagIndex(
                    use_native_faiss=True,
                    embedding_model_name=self.embedding_model_name,
                    embedder=embedder,
                    local_files_only=_is_hf_offline(),
                )
                idx.add_documents(self._policy_docs)
                self.index = idx
                self._dense_backend_name = idx.dense_backend
                if idx.embedding_dim is not None:
                    self._embedding_dim = int(idx.embedding_dim)
            self._last_model_activity = time.monotonic()
            return self.index

    def _get_reranker(self) -> Any:
        with self._embedder_lock:
            if self.reranker is None:
                self.reranker = _load_cpu_reranker(self.reranker_model_name)
            self._last_model_activity = time.monotonic()
            return self.reranker

    def models_loaded_status(self) -> dict[str, bool]:
        return {
            "embedder": self.embedder is not None,
            "reranker": self.reranker is not None,
        }

    def unload_models_if_idle(
        self,
        *,
        idle_minutes: float | None = None,
        now_monotonic: float | None = None,
    ) -> dict[str, Any]:
        """Release embedder, reranker, and corpus index when idle past threshold, then trim heap on Linux."""
        threshold_min = self.idle_unload_minutes if idle_minutes is None else max(0.0, float(idle_minutes))
        if threshold_min <= 0.0:
            return {
                "unloaded": False,
                "reason": "disabled",
                "models_loaded": self.models_loaded_status(),
            }

        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._embedder_lock:
            if self.embedder is None and self.reranker is None and self.index is None:
                return {
                    "unloaded": False,
                    "reason": "already_unloaded",
                    "models_loaded": self.models_loaded_status(),
                }
            if self._active_inferences > 0:
                return {
                    "unloaded": False,
                    "reason": "inference_active",
                    "active_inferences": self._active_inferences,
                    "models_loaded": self.models_loaded_status(),
                }
            last_act = self._last_model_activity
            if last_act is None:
                return {
                    "unloaded": False,
                    "reason": "already_unloaded",
                    "models_loaded": self.models_loaded_status(),
                }
            idle_sec = max(0.0, now - last_act)
            threshold_sec = threshold_min * 60.0
            if idle_sec < threshold_sec:
                return {
                    "unloaded": False,
                    "reason": "not_idle_yet",
                    "idle_seconds": round(idle_sec, 2),
                    "threshold_seconds": round(threshold_sec, 2),
                    "models_loaded": self.models_loaded_status(),
                }

            idx = self.index
            if idx is not None:
                try:
                    idx._embed_model = None
                    idx._faiss_index = None
                except Exception:
                    pass
            self.index = None
            self.embedder = None
            self.reranker = None
            self._last_model_activity = None

        gc.collect()
        trimmed = _trim_linux_heap()
        logger.info(
            "Unloaded idle RAG models after %.1fs idle (malloc_trimmed=%s).",
            idle_sec,
            trimmed,
        )
        return {
            "unloaded": True,
            "reason": "idle_timeout",
            "idle_seconds": round(idle_sec, 2),
            "malloc_trimmed": trimmed,
            "models_loaded": self.models_loaded_status(),
        }

    def encode_texts_cpu(
        self,
        texts: list[str],
        *,
        is_query: bool,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode texts on CPU with E5 prefix and L2 normalization under embedder lock."""
        if not texts:
            dim = int(self.embedding_dim or 768)
            return np.zeros((0, dim), dtype=np.float32)

        if "e5" in self.embedding_model_name.lower():
            prefix = "query: " if is_query else "passage: "
            formatted = [f"{prefix}{t}" for t in texts]
        else:
            formatted = list(texts)

        with self.inference_guard():
            with self._embedder_lock:
                embedder = self._ensure_embedder()
                try:
                    raw = embedder.encode(
                        formatted,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        batch_size=batch_size,
                        show_progress_bar=False,
                    )
                except TypeError:
                    raw = embedder.encode(formatted)
                self._last_model_activity = time.monotonic()

            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[1] > 0:
                self._embedding_dim = int(arr.shape[1])
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, np.float32(1.0))
        return np.ascontiguousarray(arr / norms, dtype=np.float32)

    def reload_pdf_index(self) -> dict[str, Any]:
        """Reload persistent PDF FAISS index + SQLite chunk metadata and swap atomically."""
        if self.db_path is None or self.vector_index_dir is None or not self.db_path.is_file():
            with self._index_lock:
                self._pdf_chunks = []
                self._pdf_faiss_index = None
                self._pdf_doc_tokens = []
                self._pdf_doc_tfs = []
                self._pdf_df = Counter()
                self._pdf_avg_dl = 1.0
                self._pdf_indexed_files_count = 0
                self._pdf_index_size_bytes = 0
            return {"loaded": False, "pdf_chunk_count": 0, "pdf_indexed_files": 0}

        faiss_path = self.vector_index_dir / "pdf_chunks.faiss"
        conn = get_connection(self.db_path)
        try:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='vector_index_chunks'"
            ).fetchone()
            if tbl is None:
                rows = []
                indexed_files = 0
            else:
                rows = conn.execute(
                    """
                    SELECT chunk_id, filename, doc_prefix, document_ref, source_type,
                           page_start, page_end, pasal_label, chunk_index_in_doc,
                           token_count, char_count, text, faiss_pos
                    FROM vector_index_chunks
                    ORDER BY faiss_pos ASC
                    """
                ).fetchall()
                cnt_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM vector_index_documents WHERE status = 'indexed'"
                ).fetchone()
                indexed_files = int(cnt_row["cnt"]) if cnt_row else 0
        finally:
            conn.close()

        loaded_index = None
        index_size = 0
        chunks: list[dict[str, Any]] = [dict(r) for r in rows]

        if faiss_path.is_file() and chunks:
            raw_bytes = faiss_path.read_bytes()
            index_size = len(raw_bytes)
            cand_index = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype=np.uint8))
            if int(cand_index.ntotal) == len(chunks):
                loaded_index = cand_index
            else:
                chunks = []
                loaded_index = None
                index_size = 0
        else:
            chunks = []

        # Build BM25 statistics outside the read lock
        doc_tokens = [_rag_tokenize(c["text"]) for c in chunks]
        doc_tfs = [Counter(toks) for toks in doc_tokens]
        df_counter: Counter[str] = Counter()
        for tf in doc_tfs:
            df_counter.update(tf.keys())
        n_docs = len(chunks)
        avg_dl = (sum(len(t) for t in doc_tokens) / n_docs) if n_docs > 0 else 1.0

        with self._index_lock:
            self._pdf_chunks = chunks
            self._pdf_faiss_index = loaded_index
            self._pdf_doc_tokens = doc_tokens
            self._pdf_doc_tfs = doc_tfs
            self._pdf_df = df_counter
            self._pdf_avg_dl = avg_dl
            self._pdf_indexed_files_count = indexed_files
            self._pdf_index_size_bytes = index_size
        if loaded_index is not None:
            with self._embedder_lock:
                if self._embedding_dim is None:
                    self._embedding_dim = int(loaded_index.d)

        return {
            "loaded": loaded_index is not None,
            "pdf_chunk_count": len(chunks),
            "pdf_indexed_files": indexed_files,
            "pdf_index_size_bytes": index_size,
        }

    def get_index_summary(self) -> dict[str, Any]:
        with self._index_lock:
            pdf_count = len(self._pdf_chunks)
            pdf_ntotal = int(self._pdf_faiss_index.ntotal) if self._pdf_faiss_index is not None else 0
            pdf_files = self._pdf_indexed_files_count
            pdf_size = self._pdf_index_size_bytes
            pdf_sources = {str(c.get("source_type") or "").strip().lower() for c in self._pdf_chunks if c.get("source_type")}

        idx = self.index
        if idx is not None:
            corpus_count = len(idx.documents)
            corpus_sources = set(idx.indexed_sources)
            corpus_faiss_ntotal = idx.faiss_ntotal
            dense_backend = idx.dense_backend
            emb_dim = idx.embedding_dim
        else:
            corpus_count = len(self._policy_docs)
            corpus_sources = set(self._policy_sources)
            corpus_faiss_ntotal = 0
            dense_backend = self._dense_backend_name
            emb_dim = self._embedding_dim

        all_sources = sorted(corpus_sources | pdf_sources)
        return {
            "total_documents": corpus_count + pdf_count,
            "policy_corpus_documents": corpus_count,
            "pdf_chunk_count": pdf_count,
            "pdf_indexed_files": pdf_files,
            "pdf_faiss_ntotal": pdf_ntotal,
            "pdf_index_file": str(self.pdf_faiss_path) if self.pdf_faiss_path else None,
            "pdf_index_size_bytes": pdf_size,
            "dense_backend": dense_backend,
            "embedding_device": self.embedding_device,
            "embedding_model": self.embedding_model_name,
            "embedding_dim": emb_dim,
            "faiss_ntotal": corpus_faiss_ntotal + pdf_ntotal,
            "indexed_sources": all_sources,
            "contains_google_text": self.contains_google_text,
            "models_loaded": self.models_loaded_status(),
            "lazy_load_enabled": self.lazy_load_models,
            "idle_unload_minutes": self.idle_unload_minutes,
        }

    def index_stats(self) -> dict[str, Any]:
        """Return lightweight index and model-load status without loading ML weights."""
        return self.get_index_summary()

    def _pdf_bm25_scores(
        self,
        q_tokens: list[str],
        doc_tokens: list[list[str]],
        doc_tfs: list[Counter[str]],
        df: Counter[str],
        avg_dl: float,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[float]:
        n = len(doc_tokens)
        scores = [0.0] * n
        if n == 0 or not q_tokens:
            return scores
        for term in set(q_tokens):
            df_t = df.get(term, 0)
            if df_t == 0:
                continue
            idf = math.log((n - df_t + 0.5) / (df_t + 0.5) + 1.0)
            for idx in range(n):
                tf_t = doc_tfs[idx].get(term, 0)
                if tf_t == 0:
                    continue
                dl = max(1, len(doc_tokens[idx]))
                denom = tf_t + k1 * (1.0 - b + b * (dl / max(1e-6, avg_dl)))
                scores[idx] += idf * (tf_t * (k1 + 1.0)) / denom
        return scores

    def search_pdf_chunks(
        self,
        query: str,
        *,
        top_k: int = 5,
        filename: str | None = None,
        retrieval_mode: str = "hybrid",
        rrf_k: int = 60,
    ) -> tuple[list[dict[str, Any]], float]:
        """Search persistent PDF chunks using BM25, FAISS dense cosine (CPU), or Hybrid RRF."""
        mode = str(retrieval_mode or "hybrid").strip().lower()
        if mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError(f"Mode retrieval PDF tidak valid: {retrieval_mode!r}")

        t0 = time.perf_counter()
        with self._index_lock:
            chunks = list(self._pdf_chunks)
            faiss_index = self._pdf_faiss_index
            doc_tokens = list(self._pdf_doc_tokens)
            doc_tfs = list(self._pdf_doc_tfs)
            df = self._pdf_df.copy()
            avg_dl = self._pdf_avg_dl

        if not chunks or faiss_index is None:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

        fname_filter = filename.strip() if filename and filename.strip() else None
        eligible = [
            idx
            for idx, c in enumerate(chunks)
            if fname_filter is None or c["filename"] == fname_filter
        ]
        if not eligible:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

        n_docs = len(chunks)
        q_tokens = _rag_tokenize(query)
        bm25 = (
            self._pdf_bm25_scores(q_tokens, doc_tokens, doc_tfs, df, avg_dl)
            if mode in {"hybrid", "bm25"}
            else [0.0] * n_docs
        )

        dense = [0.0] * n_docs
        if mode in {"hybrid", "dense"} and str(query or "").strip():
            q_vec = self.encode_texts_cpu([query], is_query=True)
            sims, idxs = faiss_index.search(q_vec, n_docs)
            for score_val, doc_idx in zip(sims[0], idxs[0]):
                di = int(doc_idx)
                if 0 <= di < n_docs:
                    dense[di] = float(score_val)

        bm25_ranked = sorted(eligible, key=lambda i: (-bm25[i], i))
        dense_ranked = sorted(eligible, key=lambda i: (-dense[i], i))
        bm25_pos = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}
        dense_pos = {idx: rank for rank, idx in enumerate(dense_ranked, start=1)}

        scored: list[tuple[int, float]] = []
        if mode == "hybrid":
            for idx in eligible:
                if bm25[idx] <= 0.0 and dense[idx] <= 0.0:
                    continue
                rrf = (1.0 / (rrf_k + bm25_pos[idx])) + (1.0 / (rrf_k + dense_pos[idx]))
                scored.append((idx, rrf))
        elif mode == "bm25":
            for idx in eligible:
                if bm25[idx] <= 0.0:
                    continue
                scored.append((idx, 1.0 / (rrf_k + bm25_pos[idx])))
        else:
            for idx in eligible:
                if dense[idx] <= 0.0:
                    continue
                scored.append((idx, 1.0 / (rrf_k + dense_pos[idx])))

        if not scored:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

        scored.sort(key=lambda x: (-x[1], x[0]))
        hits = [
            self._enrich_pdf_hit(
                chunks[idx],
                rrf_score=round(rrf_score, 6),
                bm25_score=round(bm25[idx], 4),
                dense_score=round(dense[idx], 4),
                rerank_score=None,
                mode=mode,
            )
            for idx, rrf_score in scored[:top_k]
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, elapsed_ms

    def _enrich_pdf_hit(
        self,
        chunk: dict[str, Any],
        *,
        rrf_score: float,
        bm25_score: float,
        dense_score: float,
        rerank_score: float | None,
        mode: str,
    ) -> dict[str, Any]:
        fname = str(chunk["filename"])
        cat = PDF_INDEX_CATALOG.get(fname, {})
        page_start = int(chunk["page_start"])
        page_end = int(chunk["page_end"])
        page_label = _format_page_label(page_start, page_end)
        pasal_label = str(chunk.get("pasal_label") or "").strip()
        if pasal_label and page_label:
            article_section = f"{pasal_label} ({page_label})"
        else:
            article_section = pasal_label or page_label or ""

        text = str(chunk["text"])
        return {
            "doc_id": str(chunk["chunk_id"]),
            "destination_id": "POLICY_GLOBAL",
            "destination_name": cat.get("short_label", str(chunk.get("document_ref") or fname)),
            "source_type": str(chunk["source_type"]),
            "source_origin": "pdf_chunk",
            "filename": fname,
            "retrieval_mode": mode,
            "rrf_score": rrf_score,
            "bm25_score": bm25_score,
            "dense_score": dense_score,
            "rerank_score": rerank_score,
            "text": text,
            "text_snippet": text[:280],
            "document_ref": str(chunk.get("document_ref") or cat.get("short_label", fname)),
            "title": cat.get("title", str(chunk.get("document_ref") or fname)),
            "article_section": article_section,
            "pasal_label": pasal_label,
            "page_start": page_start,
            "page_end": page_end,
            "page_label": page_label,
            "token_count": int(chunk.get("token_count") or 0),
            "year": cat.get("year", ""),
            "license": cat.get("license", "JDIH BPK / Dokumen Publik Pemerintah"),
            "pdf_filename": fname,
            "secondary_pdfs": [],
            "pdf_url": f"/api/v1/policies/pdfs/{fname}",
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        destination_id: str | None = None,
        retrieval_mode: str = "hybrid",
        include_pdf_chunks: bool = True,
        expansion_terms: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        mode = str(retrieval_mode or "hybrid").strip().lower()
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"Mode retrieval tidak valid: {retrieval_mode!r}")

        dest_filter = destination_id.strip() if destination_id and destination_id.strip() else None
        clean_exp = [str(t).strip() for t in (expansion_terms or []) if str(t).strip()]
        search_query = f"{query} {' '.join(clean_exp)}".strip() if clean_exp else query
        rerank_query = (
            f"{query} ({', '.join(clean_exp[:6])})"
            if clean_exp
            else query
        )
        t0 = time.perf_counter()

        with self.inference_guard():
            corpus_index = self._ensure_corpus_index()
            with self._index_lock:
                has_pdf_chunks = bool(self._pdf_chunks) and (self._pdf_faiss_index is not None)

            if not include_pdf_chunks or not has_pdf_chunks:
                if mode == "hybrid_rerank":
                    pool_k = max(10, min(len(corpus_index.documents), top_k * 2))
                    with self._embedder_lock:
                        candidates = corpus_index.search(
                            search_query,
                            top_k=pool_k,
                            destination_id=dest_filter,
                            retrieval_mode="hybrid",
                        )
                        self._last_model_activity = time.monotonic()
                    candidates = [h for h in candidates if _corpus_hit_has_signal(h, "hybrid")]
                    if candidates:
                        reranker = self._get_reranker()
                        pairs = [
                            (
                                rerank_query,
                                self.data_store.policy_by_doc_id.get(hit["doc_id"], {}).get("text", hit["text_snippet"]),
                            )
                            for hit in candidates
                        ]
                        with self._embedder_lock:
                            try:
                                scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
                            except TypeError:
                                scores = reranker.predict(pairs)
                            self._last_model_activity = time.monotonic()
                        paired = sorted(
                            zip(candidates, [float(s) for s in scores]),
                            key=lambda item: item[1]
                            + (1.5 if (dest_filter and item[0].get("destination_id") == dest_filter) else 0.0),
                            reverse=True,
                        )
                        hits = [
                            self._enrich_hit(hit, rerank_score=round(r_score, 4), mode="hybrid_rerank")
                            for hit, r_score in paired[:top_k]
                        ]
                    else:
                        hits = []
                else:
                    with self._embedder_lock:
                        raw_hits = corpus_index.search(
                            search_query,
                            top_k=top_k,
                            destination_id=dest_filter,
                            retrieval_mode=mode,
                        )
                        self._last_model_activity = time.monotonic()
                    raw_hits = [h for h in raw_hits if _corpus_hit_has_signal(h, mode)]
                    hits = [self._enrich_hit(h, rerank_score=None, mode=mode) for h in raw_hits]

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return hits, elapsed_ms

            # Combined retrieval across curated 32-entry policy corpus + full 5-PDF chunk index
            base_mode = "hybrid" if mode == "hybrid_rerank" else mode
            corpus_pool_k = max(12, min(len(corpus_index.documents), top_k * 3))
            with self._embedder_lock:
                raw_corpus = corpus_index.search(
                    search_query,
                    top_k=corpus_pool_k,
                    destination_id=dest_filter,
                    retrieval_mode=base_mode,
                )
                self._last_model_activity = time.monotonic()
            raw_corpus = [h for h in raw_corpus if _corpus_hit_has_signal(h, base_mode)]
            corpus_hits = [self._enrich_hit(h, rerank_score=None, mode=mode) for h in raw_corpus]
            pdf_hits, _ = self.search_pdf_chunks(
                search_query,
                top_k=max(12, top_k * 3) if clean_exp else max(10, top_k * 2),
                retrieval_mode=base_mode,
            )

            dest_name_low = ""
            if dest_filter and dest_filter in self.data_store.kecamatan_by_id:
                dest_name_low = str(self.data_store.kecamatan_by_id[dest_filter].get("kecamatan") or "").strip().lower()

            subtype_lex_terms = [
                t.lower()
                for t in clean_exp
                if t.lower() not in {"pasal 23", "ripparkab", "rtrw", "perda 2/2013"}
            ]

            if mode == "hybrid_rerank":
                rerank_pool: list[dict[str, Any]] = []
                seen_pool: set[str] = set()
                exact_corpus = [h for h in corpus_hits if dest_filter and h.get("destination_id") == dest_filter]
                pdf_pool_limit = max(8, top_k + 3) if clean_exp else max(6, top_k)
                for h in exact_corpus + corpus_hits[: max(6, top_k)] + pdf_hits[:pdf_pool_limit]:
                    if h["doc_id"] not in seen_pool:
                        seen_pool.add(h["doc_id"])
                        rerank_pool.append(h)

                if rerank_pool:
                    reranker = self._get_reranker()
                    pairs = [(rerank_query, h["text"]) for h in rerank_pool]
                    with self._embedder_lock:
                        try:
                            scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
                        except TypeError:
                            scores = reranker.predict(pairs)
                        self._last_model_activity = time.monotonic()
                    scored_items: list[tuple[float, dict[str, Any]]] = []
                    for h, s in zip(rerank_pool, scores):
                        s_val = float(s)
                        h_copy = dict(h)
                        h_copy["rerank_score"] = round(s_val, 4)
                        bonus = 1.5 if (dest_filter and h_copy.get("destination_id") == dest_filter) else 0.0
                        txt_low = str(h_copy.get("text") or "").lower()
                        if dest_name_low and dest_name_low in txt_low:
                            bonus += 0.75
                        if subtype_lex_terms:
                            lex_hits = sum(1 for term in subtype_lex_terms if term in txt_low)
                            bonus += min(2.8, 0.55 * lex_hits)
                            art_low = str(h_copy.get("article_section") or "").lower()
                            if h_copy.get("source_origin") == "pdf_chunk" and ("pasal 23" in art_low or "pasal 23" in txt_low) and lex_hits >= 2:
                                bonus += 0.9
                        scored_items.append((s_val + bonus, h_copy))
                    scored_items.sort(key=lambda item: item[0], reverse=True)
                    ranked_all = [item[1] for item in scored_items]
                else:
                    ranked_all = []
            else:
                ranked_all = self._merge_corpus_and_pdf_hits(
                    corpus_hits,
                    pdf_hits,
                    mode=mode,
                    dest_filter=dest_filter,
                )

            final_hits = self._select_balanced_top_k(
                ranked_all,
                corpus_hits=corpus_hits,
                pdf_hits=pdf_hits,
                top_k=top_k,
                dest_filter=dest_filter,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return final_hits, elapsed_ms

    def _merge_corpus_and_pdf_hits(
        self,
        corpus_hits: list[dict[str, Any]],
        pdf_hits: list[dict[str, Any]],
        *,
        mode: str,
        dest_filter: str | None,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        combined: list[dict[str, Any]] = []
        seen: set[str] = set()
        for h in corpus_hits + pdf_hits:
            did = str(h["doc_id"])
            if did not in seen:
                seen.add(did)
                combined.append(dict(h))
        if not combined:
            return []

        n = len(combined)
        indices = list(range(n))

        def _exact_bonus(idx: int) -> float:
            if dest_filter and combined[idx].get("destination_id") == dest_filter:
                return 1.0
            return 0.0

        bm25_ranked = sorted(
            indices,
            key=lambda i: (-(float(combined[i].get("bm25_score") or 0.0) + 0.5 * _exact_bonus(i)), i),
        )
        dense_ranked = sorted(
            indices,
            key=lambda i: (-(float(combined[i].get("dense_score") or 0.0) + 0.015 * _exact_bonus(i)), i),
        )
        bm25_pos = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}
        dense_pos = {idx: rank for rank, idx in enumerate(dense_ranked, start=1)}

        scored: list[tuple[int, float]] = []
        for idx in indices:
            if mode == "bm25":
                score = (1.0 / (rrf_k + bm25_pos[idx])) + (0.002 * _exact_bonus(idx))
            elif mode == "dense":
                score = (1.0 / (rrf_k + dense_pos[idx])) + (0.002 * _exact_bonus(idx))
            else:
                score = (1.0 / (rrf_k + bm25_pos[idx])) + (1.0 / (rrf_k + dense_pos[idx])) + (0.004 * _exact_bonus(idx))
            combined[idx]["rrf_score"] = round(score, 6)
            combined[idx]["retrieval_mode"] = mode
            scored.append((idx, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return [combined[idx] for idx, _ in scored]

    def _select_balanced_top_k(
        self,
        ranked_all: list[dict[str, Any]],
        *,
        corpus_hits: list[dict[str, Any]],
        pdf_hits: list[dict[str, Any]],
        top_k: int,
        dest_filter: str | None,
    ) -> list[dict[str, Any]]:
        selected = list(ranked_all[:top_k])
        if top_k < 3 or not pdf_hits or not corpus_hits:
            return selected

        selected_ids = {h["doc_id"] for h in selected}
        ranked_scores_by_id = {h["doc_id"]: h for h in ranked_all}
        relevant_pdfs = []
        for h in pdf_hits:
            enriched_cand = ranked_scores_by_id.get(h["doc_id"], h)
            ce_val = enriched_cand.get("rerank_score")
            if ce_val is not None and float(ce_val) < RERANK_CE_MIN_SCORE:
                continue
            if float(h.get("bm25_score") or 0.0) > 0.0 or float(h.get("dense_score") or 0.0) >= 0.78:
                relevant_pdfs.append(enriched_cand)

        target_pdf_min = min(2, max(1, top_k // 2), len(relevant_pdfs))
        current_pdfs = [h for h in selected if h.get("source_origin") == "pdf_chunk"]

        if len(current_pdfs) < target_pdf_min:
            needed = target_pdf_min - len(current_pdfs)
            candidates_to_add = [h for h in relevant_pdfs if h["doc_id"] not in selected_ids][:needed]
            for cand in candidates_to_add:
                # Replace lowest-ranked non-exact corpus hit from the tail
                replace_idx = None
                for i in range(len(selected) - 1, -1, -1):
                    item = selected[i]
                    if item.get("source_origin") != "pdf_chunk" and not (
                        dest_filter and item.get("destination_id") == dest_filter
                    ):
                        replace_idx = i
                        break
                if replace_idx is not None:
                    selected[replace_idx] = cand
                    selected_ids.add(cand["doc_id"])

        return selected[:top_k]

    def assess_retrieval_relevance(
        self,
        question: str,
        hits: list[dict[str, Any]],
        *,
        retrieval_mode: str = "hybrid_rerank",
        route: str = "policy_rag",
        expansion_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Calibrated relevance gate separating RELEVANT, PARTIALLY_RELEVANT, LOW_RELEVANCE, and INSUFFICIENT_EVIDENCE."""
        if route == "out_of_scope":
            return {
                "abstained": True,
                "relevance_status": "INSUFFICIENT_EVIDENCE",
                "reason": "Pertanyaan berada di luar cakupan pariwisata dan tata ruang Kabupaten Kuningan.",
                "top_rerank_score": None,
                "top_dense_score": 0.0,
                "top_bm25_score": 0.0,
                "substantive_overlap_ratio": 0.0,
                "substantive_matched_count": 0,
            }

        if route == "analytic_mcdm":
            return {
                "abstained": False,
                "relevance_status": "RELEVANT",
                "reason": "Dijawab deterministik dari DataStore MCDM & indikator 32 kecamatan.",
                "top_rerank_score": 1.0,
                "top_dense_score": 1.0,
                "top_bm25_score": 1.0,
                "substantive_overlap_ratio": 1.0,
                "substantive_matched_count": 1,
            }

        if not hits:
            return {
                "abstained": True,
                "relevance_status": "INSUFFICIENT_EVIDENCE",
                "reason": "Tidak ditemukan dokumen kebijakan atau chunk PDF yang cocok.",
                "top_rerank_score": None,
                "top_dense_score": 0.0,
                "top_bm25_score": 0.0,
                "substantive_overlap_ratio": 0.0,
                "substantive_matched_count": 0,
            }

        top_ce_vals = [float(h["rerank_score"]) for h in hits if h.get("rerank_score") is not None]
        top_ce = max(top_ce_vals) if top_ce_vals else None
        top_dense = max(float(h.get("dense_score") or 0.0) for h in hits)
        top_bm25 = max(float(h.get("bm25_score") or 0.0) for h in hits)

        q_subs = _extract_substantive_tokens(question)
        ev_blob = " ".join(
            " ".join(
                [
                    str(h.get("text") or ""),
                    str(h.get("document_ref") or ""),
                    str(h.get("title") or ""),
                    str(h.get("article_section") or ""),
                    str(h.get("destination_name") or ""),
                ]
            )
            for h in hits[:3]
        )
        ev_blob_low = ev_blob.lower()
        ev_tokens = set(_rag_tokenize(ev_blob))
        ev_stems: set[str] = set()
        for et in ev_tokens:
            ev_stems.update(_stem_variants(et))

        matched = 0
        for qt in q_subs:
            q_vars = _stem_variants(qt)
            if (qt in ev_tokens) or bool(q_vars & ev_stems) or any(v in ev_blob_low for v in q_vars):
                matched += 1

        # Include synonym expansion matches (e.g. 'wisata air' -> curug/situ/kolam renang) as lexical overlap support
        if expansion_terms:
            exp_hits = sum(
                1
                for term in expansion_terms
                if term.strip().lower() not in {"pasal 23", "ripparkab", "rtrw", "perda 2/2013"}
                and term.strip().lower() in ev_blob_low
            )
            if exp_hits > 0:
                matched = min(len(q_subs) or 1, matched + min(2, exp_hits))

        overlap_ratio = (matched / len(q_subs)) if q_subs else 1.0

        mode = str(retrieval_mode or "hybrid_rerank").strip().lower()
        abstain = False
        reason = "Bukti rujukan memenuhi ambang relevansi."
        rel_status = "RELEVANT"

        if q_subs and matched == 0:
            abstain = True
            reason = "Kata kunci substantif pertanyaan tidak ditemukan pada bukti teratas."
        elif mode == "hybrid_rerank":
            if top_ce is not None and top_ce < RERANK_CE_MIN_SCORE:
                abstain = True
                reason = f"Skor Cross-Encoder tertinggi ({top_ce:.2f}) berada di bawah ambang minimum ({RERANK_CE_MIN_SCORE:.2f})."
            elif top_ce is not None and top_ce < RERANK_CE_SOFT_SCORE and (
                top_dense < 0.820 or overlap_ratio < 0.25 or top_bm25 < 3.5
            ):
                abstain = True
                reason = (
                    f"Skor Cross-Encoder lemah ({top_ce:.2f}) dan dukungan semantik/leksikal tidak mencukupi "
                    f"(dense={top_dense:.3f}, overlap={overlap_ratio:.2f})."
                )
            elif top_dense < DENSE_MIN_SCORE and (top_ce is None or top_ce < 1.5):
                abstain = True
                reason = f"Skor kemiripan semantik ({top_dense:.3f}) di bawah ambang minimum ({DENSE_MIN_SCORE:.3f})."
            elif len(q_subs) >= 2 and overlap_ratio < SUBSTANTIVE_OVERLAP_MIN_RATIO and (top_ce is None or top_ce < 1.0):
                abstain = True
                reason = "Cakupan topik substantif pada dokumen teratas terlalu rendah."
            elif top_ce is not None and top_ce < RERANK_CE_HIGH_SCORE and not (
                overlap_ratio >= 0.35 and top_dense >= 0.835
            ):
                rel_status = "PARTIALLY_RELEVANT"
                reason = f"Bukti mendukung sebagian topik (CE={top_ce:.2f}, overlap={overlap_ratio:.2f})."
        elif mode == "hybrid":
            if top_dense < DENSE_MIN_SCORE and top_bm25 < 5.0:
                abstain = True
                reason = f"Skor dense ({top_dense:.3f}) dan BM25 ({top_bm25:.2f}) di bawah ambang minimum."
            elif len(q_subs) >= 2 and overlap_ratio < SUBSTANTIVE_OVERLAP_MIN_RATIO and top_dense < 0.84:
                abstain = True
                reason = "Cakupan topik substantif pada dokumen teratas terlalu rendah."
            elif top_dense < 0.835:
                rel_status = "PARTIALLY_RELEVANT"
        elif mode == "dense":
            if top_dense < DENSE_MIN_SCORE:
                abstain = True
                reason = f"Skor dense ({top_dense:.3f}) di bawah ambang minimum ({DENSE_MIN_SCORE:.3f})."
            elif top_dense < 0.835:
                rel_status = "PARTIALLY_RELEVANT"
        else:  # bm25
            if top_bm25 < BM25_MIN_SCORE:
                abstain = True
                reason = f"Skor BM25 ({top_bm25:.2f}) di bawah ambang minimum ({BM25_MIN_SCORE:.2f})."
            elif top_bm25 < 8.0:
                rel_status = "PARTIALLY_RELEVANT"

        if abstain:
            rel_status = "INSUFFICIENT_EVIDENCE"

        return {
            "abstained": abstain,
            "relevance_status": rel_status,
            "reason": reason,
            "top_rerank_score": round(top_ce, 4) if top_ce is not None else None,
            "top_dense_score": round(top_dense, 4),
            "top_bm25_score": round(top_bm25, 4),
            "substantive_overlap_ratio": round(overlap_ratio, 4),
            "substantive_matched_count": matched,
        }

    def _enrich_hit(
        self,
        hit: dict[str, Any],
        *,
        rerank_score: float | None,
        mode: str,
    ) -> dict[str, Any]:
        doc_id = hit["doc_id"]
        meta = self.data_store.policy_by_doc_id.get(doc_id, {})
        return {
            "doc_id": doc_id,
            "destination_id": hit["destination_id"],
            "destination_name": hit["destination_name"],
            "source_type": hit["source_type"],
            "source_origin": "policy_corpus",
            "retrieval_mode": mode,
            "rrf_score": hit["rrf_score"],
            "bm25_score": hit["bm25_score"],
            "dense_score": hit["dense_score"],
            "rerank_score": rerank_score,
            "text": meta.get("text") or hit.get("text_snippet", ""),
            "text_snippet": hit.get("text_snippet", ""),
            "document_ref": meta.get("document_ref", ""),
            "article_section": meta.get("article_section", ""),
            "pasal_label": "",
            "page_start": None,
            "page_end": None,
            "page_label": None,
            "year": meta.get("year", ""),
            "license": meta.get("license", ""),
            "pdf_filename": meta.get("pdf_filename"),
            "secondary_pdfs": meta.get("secondary_pdfs", []),
            "pdf_url": meta.get("pdf_url"),
        }

    def _summarize_hit_extractive(
        self,
        question: str,
        hit: dict[str, Any],
        *,
        max_chars: int = 340,
        extra_focus_terms: list[str] | None = None,
    ) -> str:
        raw = re.sub(r"\s+", " ", str(hit.get("text") or "")).strip()
        if not raw:
            return ""
        is_long_list = raw.count(")") >= 6
        if hit.get("source_origin") != "pdf_chunk" and len(raw) <= max_chars and not is_long_list:
            return raw
        if len(raw) <= max_chars and not is_long_list:
            return raw

        q_subs = _extract_substantive_tokens(question)
        q_stems: set[str] = set()
        for qt in q_subs:
            q_stems.update(_stem_variants(qt))

        focus_phrases: list[str] = []
        if extra_focus_terms:
            for term in extra_focus_terms:
                t_clean = str(term or "").strip().lower()
                if not t_clean or t_clean in {"pasal 23", "ripparkab", "rtrw", "perda 2/2013"}:
                    continue
                focus_phrases.append(t_clean)
                for tok in _extract_substantive_tokens(t_clean):
                    if tok not in {"pasal", "ripparkab"}:
                        q_stems.update(_stem_variants(tok))

        segments = [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\s+(?=\d{1,3}\)\s+)", raw) if len(s.strip()) >= 12]
        if not segments:
            return raw[:max_chars].rsplit(" ", 1)[0] + "... (teks lengkap di panel Dokumen Rujukan)"

        scored: list[tuple[float, int, str]] = []
        for idx, seg in enumerate(segments):
            seg_low = seg.lower()
            seg_toks = set(_rag_tokenize(seg))
            seg_stems: set[str] = set()
            for st in seg_toks:
                seg_stems.update(_stem_variants(st))
            hits_cnt = len(q_stems & seg_stems) if q_stems else 0
            phrase_bonus = sum(1.5 for ph in focus_phrases if ph in seg_low)
            pos_bonus = 0.25 if idx == 0 else (0.1 if idx == 1 else 0.0)
            scored.append((hits_cnt + phrase_bonus + pos_bonus, idx, seg))

        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen_indices: list[int] = []
        acc_len = 0
        max_segments = 6 if max_chars >= 700 else 3
        for _sc, idx, seg in scored:
            add_len = len(seg) + (2 if chosen_indices else 0)
            if chosen_indices and acc_len + add_len > max_chars:
                continue
            chosen_indices.append(idx)
            acc_len += add_len
            if len(chosen_indices) >= max_segments or acc_len >= max_chars - 40:
                break

        if not chosen_indices:
            chosen_indices = [0]
        chosen_indices.sort()
        summary = " ".join(segments[i] for i in chosen_indices)
        if len(summary) > max_chars:
            summary = summary[:max_chars].rsplit(" ", 1)[0]
        if len(summary) < len(raw):
            summary = f"{summary.rstrip('.;, ')}; ... (teks lengkap tersedia di Dokumen Rujukan & Penampil PDF)"
        return summary

    def build_strict_answer(
        self,
        question: str,
        hits: list[dict[str, Any]],
        destination_profile: dict[str, Any] | None,
        *,
        subtype_labels: list[str] | None = None,
        expansion_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        subtype_note = build_subtype_methodology_note(subtype_labels)

        if destination_profile:
            brief = generate_grounded_dss_brief(destination_profile, hits)
            detail_lines = [brief["recommendation_summary"]]
            if subtype_note:
                detail_lines.extend(["", subtype_note])
            detail_lines.append("")
            if destination_profile.get("is_landslide_art32"):
                detail_lines.append(
                    f"Catatan zonasi & akses: Kecamatan {destination_profile['kecamatan']} masuk koridor "
                    f"{destination_profile['corridor_id']}, rawan tanah longsor Pasal 32, jarak faskes terdekat "
                    f"{destination_profile['nearest_health_km']} km, akomodasi 3km={destination_profile['accommodation_3km']} [PROFIL_SPASIAL_MCDM]."
                )
            for idx, h in enumerate(hits, start=1):
                tag = _format_citation_tag(h)
                excerpt = self._summarize_hit_extractive(question, h, extra_focus_terms=expansion_terms)
                detail_lines.append(
                    f"{idx}. {tag} ({h['document_ref']} | {h['article_section']}): {excerpt}"
                )
            return {
                "answer": "\n".join(detail_lines).strip(),
                "brief": brief,
            }

        cite_str = ", ".join(_format_citation_tag(h) for h in hits)
        lines = [
            f"Ringkasan Rujukan Ketat (Zero-LLM) untuk pertanyaan: \"{question}\" didukung oleh dokumen {cite_str}.",
        ]
        if subtype_note:
            lines.extend(["", subtype_note])
        lines.append("")
        for idx, h in enumerate(hits, start=1):
            tag = _format_citation_tag(h)
            excerpt = self._summarize_hit_extractive(question, h, extra_focus_terms=expansion_terms)
            lines.append(f"{idx}. {tag} ({h['document_ref']} | {h['article_section']}): {excerpt}")
        return {
            "answer": "\n".join(lines).strip(),
            "brief": {
                "destination_id": "POLICY_GLOBAL",
                "cited_doc_ids": [h["doc_id"] for h in hits],
                "recommendation_summary": lines[0],
            },
        }

    def build_llm_messages(
        self,
        question: str,
        hits: list[dict[str, Any]],
        destination_profile: dict[str, Any] | None,
        *,
        provider: str = "ollama",
        subtype_labels: list[str] | None = None,
        expansion_terms: list[str] | None = None,
    ) -> list[dict[str, str]]:
        """Build chat messages with few-shot [DOC_ID] guidance and strict OpenAI privacy boundaries."""
        prov = str(provider or "ollama").strip().lower()
        blocks: list[str] = []
        valid_tags: list[str] = []

        def _prompt_excerpt(q_txt: str, h_item: dict[str, Any]) -> str:
            txt = str(h_item.get("text") or "").strip()
            if expansion_terms:
                if len(txt) <= 1100:
                    return txt
                return self._summarize_hit_extractive(
                    q_txt,
                    h_item,
                    max_chars=1100,
                    extra_focus_terms=expansion_terms,
                )
            if len(txt) <= 950:
                return txt
            return self._summarize_hit_extractive(q_txt, h_item, max_chars=820)

        if prov == "openai":
            safe_question, _ = anonymize_pii(str(question or "").strip())
            public_hits = [
                h
                for h in hits
                if str(h.get("source_type") or "").strip().lower() in PUBLIC_CORPUS_SOURCE_TYPES
            ]
            policy_lines = ["[DOKUMEN_KEBIJAKAN_RESMI]"]
            for idx, h in enumerate(public_hits, start=1):
                safe_text, _ = anonymize_pii(_prompt_excerpt(safe_question, h))
                tag = _format_citation_tag(h)
                policy_lines.append(
                    f"Kutipan {idx} {tag} ({h['document_ref']} | {h['article_section']}): {safe_text}"
                )
                valid_tags.append(tag)
            blocks.append("\n".join(policy_lines))
            sys_prompt = SYS_PROMPT_IRTDSS_OPENAI
            final_question = safe_question
            few_shot_2_user = FEW_SHOT_USER_OPENAI_2
            few_shot_2_assistant = FEW_SHOT_ASSISTANT_OPENAI_2
        else:
            if destination_profile:
                p = destination_profile
                blocks.append(
                    "[PROFIL_SPASIAL_MCDM]\n"
                    f"destination_id: {p['destination_id']}\n"
                    f"kecamatan: {p['kecamatan']}\n"
                    f"corridor_id: {p['corridor_id']} ({p['corridor_name']})\n"
                    f"marcos_rank: #{p['marcos_rank']} (marcos_score: {p['marcos_score']})\n"
                    f"topsis_rank: #{p['topsis_rank']} (topsis_score: {p['topsis_score']})\n"
                    f"mabac_rank: #{p['mabac_rank']} (mabac_score: {p['mabac_score']})\n"
                    f"zone_google_poi_count: {p['zone_google_poi_count']}\n"
                    f"zone_google_mean_rating: {p['zone_google_mean_rating']}\n"
                    f"zone_google_total_reviews: {p['zone_google_total_reviews']}\n"
                    f"poi_count_3km: {p['poi_count_3km']}\n"
                    f"accommodation_3km: {p['accommodation_3km']}\n"
                    f"transport_access_3km: {p['transport_access_3km']}\n"
                    f"nearest_health_km: {p['nearest_health_km']}\n"
                    f"nearest_accommodation_km: {p['nearest_accommodation_km']}\n"
                    f"is_landslide_art32: {int(bool(p['is_landslide_art32']))}\n"
                    f"is_tngc_art31: {int(bool(p['is_tngc_art31']))}\n"
                    f"is_geothermal_ksk: {int(bool(p['is_geothermal_ksk']))}"
                )
                valid_tags.append("[PROFIL_SPASIAL_MCDM]")

            policy_lines = ["[DOKUMEN_KEBIJAKAN_RESMI]"]
            for idx, h in enumerate(hits, start=1):
                tag = _format_citation_tag(h)
                excerpt_txt = _prompt_excerpt(str(question or ""), h)
                policy_lines.append(
                    f"Kutipan {idx} {tag} ({h['document_ref']} | {h['article_section']}): {excerpt_txt}"
                )
                valid_tags.append(tag)
            blocks.append("\n".join(policy_lines))
            sys_prompt = SYS_PROMPT_IRTDSS
            final_question = str(question or "").strip()
            few_shot_2_user = FEW_SHOT_USER_OLLAMA_2
            few_shot_2_assistant = FEW_SHOT_ASSISTANT_OLLAMA_2

        tag_str = ", ".join(valid_tags) if valid_tags else "(tidak ada)"
        subtype_guidance = ""
        if subtype_labels:
            label_str = ", ".join(subtype_labels)
            subtype_guidance = (
                f"Catatan khusus sub-jenis wisata ({label_str}): Nyatakan secara eksplisit bahwa daftar dan sebaran objek wisata ini "
                "berasal dari inventarisasi resmi RIPPARKAB (Perbup 90/2020 Pasal 23) dan peraturan daerah yang terambil, bukan peringkat skor komposit MCDM umum. "
                "Sebutkan kecamatan beserta contoh nama objek yang tercantum pada kutipan di atas tanpa mengarang angka baru.\n"
            )
        user_prompt = (
            "\n\n".join(blocks)
            + f"\n\nPertanyaan Pengguna: {final_question}\n"
            + f"HANYA boleh mengutip kode [DOC_ID] berikut: {tag_str}\n"
            + "Aturan wajib: Tulis 3 sampai 5 poin bullet (- ...). Setiap poin WAJIB ditutup kode [DOC_ID] persis dari daftar di atas (JANGAN menyalin [CONTOH_001] atau [CONTOH_002] dan JANGAN mencampur lokasi antar kecamatan).\n"
            + subtype_guidance
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": FEW_SHOT_USER},
            {"role": "assistant", "content": FEW_SHOT_ASSISTANT},
        ]
        if prov == "openai" or destination_profile is not None:
            messages.extend(
                [
                    {"role": "user", "content": few_shot_2_user},
                    {"role": "assistant", "content": few_shot_2_assistant},
                ]
            )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def build_slm_messages(
        self,
        question: str,
        hits: list[dict[str, Any]],
        destination_profile: dict[str, Any] | None,
    ) -> list[dict[str, str]]:
        return self.build_llm_messages(question, hits, destination_profile, provider="ollama")

    def cosine_similarity_cpu(self, text_a: str, text_b: str) -> float:
        """Compute semantic cosine similarity on CPU using multilingual-e5-base."""
        a = str(text_a or "").strip()
        b = str(text_b or "").strip()
        if not a or not b:
            return 0.0
        with self.inference_guard():
            with self._embedder_lock:
                embedder = self._ensure_embedder()
                try:
                    vecs = embedder.encode(
                        [f"query: {a}", f"passage: {b}"],
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                except TypeError:
                    vecs = embedder.encode([f"query: {a}", f"passage: {b}"])
                self._last_model_activity = time.monotonic()
        arr = np.asarray(vecs, dtype=np.float32)
        sim = float(np.dot(arr[0], arr[1]))
        return round(max(0.0, min(1.0, sim)), 4)
