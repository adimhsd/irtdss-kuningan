"""Persistent 5-PDF Document Vector Indexer (pypdf extraction, chunking, CPU-only E5 embedding, atomic FAISS+SQLite)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import faiss
import numpy as np
from pypdf import PdfReader

from gmaps_research.compliance import assert_rag_document_compliant, format_utc_iso

from app.config import PDF_INDEX_CATALOG
from app.db import get_connection
from app.schemas import ApiError
from app.services.rag_service import RagService

logging.getLogger("pypdf").setLevel(logging.ERROR)

_PAGE_DECORATED_RE = re.compile(
    r"^\s*(?:[-\u2013\u2014]+\s*\d{1,4}\s*[-\u2013\u2014]+|(?:halaman|hal\.?|page)\s+\d{1,4}(?:\s*(?:dari|of|/)\s*\d{1,4})?)\s*$",
    flags=re.IGNORECASE,
)
_PURE_INT_LINE_RE = re.compile(r"^\s*\d{1,4}\s*$")
_PAGE_ONLY_RE = re.compile(
    r"^\s*(?:[-\u2013\u2014]?\s*\d{1,4}\s*[-\u2013\u2014]?|(?:halaman|hal\.?|page)\s+\d{1,4}(?:\s*(?:dari|of|/)\s*\d{1,4})?)\s*$",
    flags=re.IGNORECASE,
)
_PASAL_RE = re.compile(r"\bPasal\s+(\d+[A-Za-z]?)\b", flags=re.IGNORECASE)
_STRUCTURAL_HEADING_EXACT_RE = re.compile(
    r"^(?:"
    r"BAB\s+[IVXLCDM0-9]+|"
    r"Bagian\s+(?:Kesatu|Kedua|Ketiga|Keempat|Kelima|Keenam|Ketujuh|Kedelapan|Kesembilan|Kesepuluh|Pertama|[A-Za-z]+)|"
    r"Paragraf\s+[A-Za-z0-9]+|"
    r"Pasal\s+\d+[A-Za-z]?|"
    r"Lampiran(?:\s+[IVXLCDM0-9]+)?|"
    r"SALINAN|MEMUTUSKAN|Menetapkan\s*:?"
    r")$",
    flags=re.IGNORECASE,
)
_STRUCTURAL_START_RE = re.compile(
    r"^(?:"
    r"BAB\s+[IVXLCDM0-9]+\b|"
    r"Bagian\s+(?:Kesatu|Kedua|Ketiga|Keempat|Kelima|Keenam|Ketujuh|Kedelapan|Kesembilan|Kesepuluh|Pertama|[A-Za-z]+)\b|"
    r"Paragraf\s+[A-Za-z0-9]+\b|"
    r"Pasal\s+\d+[A-Za-z]?\b|"
    r"Lampiran\b|"
    r"SALINAN\b|"
    r"Menimbang\b|Mengingat\b|MEMUTUSKAN\b|Menetapkan\b|"
    r"\(\d+[A-Za-z]?\)\s+|"
    r"\d{1,3}\)\s+|"
    r"\d{1,3}\.\s+|"
    r"[a-z]\.\s+|"
    r"[a-z]\)\s+|"
    r"[-*]\s+"
    r")",
    flags=re.IGNORECASE,
)
_ABBREV_END_RE = re.compile(r"(?:\bNo|\bKab|\bKec|\bs\.d|\bJl|\bdr|\bTbk|\bKep|\bPP|\bUU)\.$", flags=re.IGNORECASE)
_TERMINAL_PUNCT_RE = re.compile(r"[.;:!?]\s*$")


def _is_all_caps_heading(line: str) -> bool:
    s = line.strip()
    if len(s) < 4 or s.endswith((",", ";")):
        return False
    letters = [ch for ch in s if ch.isalpha()]
    return len(letters) >= 4 and s == s.upper()


def _is_prose_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if _TERMINAL_PUNCT_RE.search(s):
        return True
    words = s.split()
    has_lower = any(ch.islower() for ch in s)
    return len(words) >= 4 and has_lower


def _repair_line_breaks(lines: list[str]) -> str:
    """Rejoin mid-sentence wrapped PDF lines while preserving headings, Pasal, and list boundaries."""
    paragraphs: list[str] = []
    cur_lines: list[str] = []

    def _flush_cur() -> None:
        if cur_lines:
            paragraphs.append("\n".join(cur_lines).strip())
            cur_lines.clear()

    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln:
            _flush_cur()
            continue

        if not cur_lines:
            cur_lines.append(ln)
            continue

        prev = cur_lines[-1]
        is_structural = bool(_STRUCTURAL_START_RE.match(ln) or _is_all_caps_heading(ln))
        prev_is_heading = bool(_STRUCTURAL_HEADING_EXACT_RE.match(prev) or _is_all_caps_heading(prev))

        if prev_is_heading or is_structural or _PURE_INT_LINE_RE.match(prev) or _PURE_INT_LINE_RE.match(ln):
            cur_lines.append(ln)
            continue

        m_hyph = re.search(r"([A-Za-z]+)-$", prev)
        if m_hyph and not prev.endswith(" -"):
            prev_word = m_hyph.group(1).lower()
            next_first = ln.split()[0].lower().rstrip(".,;:!?") if ln.split() else ""
            if next_first == prev_word or next_first in {"undangan", "nya", "an"} or (
                len(prev_word) >= 4 and (prev_word in next_first or next_first in prev_word)
            ):
                cur_lines[-1] = f"{prev}{ln}"
            else:
                cur_lines[-1] = f"{prev[:-1]}{ln}"
            continue

        prev_ends_sentence = bool(_TERMINAL_PUNCT_RE.search(prev)) and not bool(_ABBREV_END_RE.search(prev))
        if not prev_ends_sentence:
            cur_lines[-1] = f"{prev} {ln}"
        else:
            cur_lines.append(ln)

    _flush_cur()
    return "\n\n".join(p for p in paragraphs if p).strip()


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB buffered reads."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def count_tokens_approx(text: str) -> int:
    """Approximate subword token count for Indonesian regulatory text (~1.35 tokens per whitespace word)."""
    words = re.findall(r"\S+", str(text or ""))
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.35)))


def clean_extracted_page_text(
    raw_text: str,
    *,
    page_num: int | None = None,
    repeating_edges: set[str] | None = None,
) -> str:
    """Normalize extracted PDF page text, strip page numbers/headers/footers, and repair wrapped lines."""
    text = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = text.replace("\u2014", " - ").replace("\u2013", "-")

    raw_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    orig_non_empty = [idx for idx, ln in enumerate(raw_lines) if ln]
    if not orig_non_empty:
        return ""
    edge_head = set(orig_non_empty[:2])
    edge_tail = set(orig_non_empty[-2:])
    edge_set = {e.strip().lower() for e in (repeating_edges or set()) if e and e.strip()}

    # Replace repeating header/footer boilerplate and decorated page numbers with empty markers to preserve line positions
    stage1: list[str] = []
    for ln in raw_lines:
        if ln and ln.lower() in edge_set and not _STRUCTURAL_HEADING_EXACT_RE.match(ln):
            stage1.append("")
            continue
        if ln and _PAGE_DECORATED_RE.match(ln):
            stage1.append("")
            continue
        stage1.append(ln)

    non_empty_indices = [idx for idx, ln in enumerate(stage1) if ln]
    if not non_empty_indices:
        return ""

    first_ne = non_empty_indices[0]
    last_ne = non_empty_indices[-1]

    stage2: list[str] = []
    for idx, ln in enumerate(stage1):
        if not ln:
            stage2.append("")
            continue

        if _PURE_INT_LINE_RE.match(ln):
            val = int(ln)
            if idx in edge_head or idx in edge_tail:
                continue
            prev_ne = max((p for p in non_empty_indices if p < idx), default=None)
            next_ne = min((p for p in non_empty_indices if p > idx), default=None)
            prev_prose = prev_ne is not None and _is_prose_line(stage1[prev_ne])
            next_prose = next_ne is not None and (
                _is_prose_line(stage1[next_ne])
                or bool(re.match(r"^(?:\(|[a-z]|\d+\))", stage1[next_ne]))
            )
            if (page_num is not None and val == page_num and (prev_prose or next_prose)) or (
                prev_prose and next_prose
            ):
                continue

        if page_num is not None:
            if idx == first_ne:
                ln = re.sub(rf"^{page_num}\s+(?=\(|[a-z])", "", ln)
            if idx == last_ne:
                ln = re.sub(rf"(?<=[.;,])\s+{page_num}$", "", ln)

        ln = ln.strip()
        if ln:
            stage2.append(ln)

    repaired = _repair_line_breaks(stage2)
    repaired = re.sub(r"\n{3,}", "\n\n", repaired).strip()
    if not repaired or _PAGE_ONLY_RE.match(repaired):
        return ""
    return repaired


def _detect_repeating_edge_lines(raw_page_texts: list[str]) -> set[str]:
    """Detect headers/footers appearing in the top-3 or bottom-3 lines of >= 30% of pages."""
    total_pages = len(raw_page_texts)
    if total_pages < 5:
        return set()

    freq: Counter[str] = Counter()
    for raw in raw_page_texts:
        lines = [
            re.sub(r"[ \t]+", " ", ln).strip()
            for ln in str(raw or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
        ]
        non_empty = [ln for ln in lines if ln]
        if not non_empty:
            continue
        candidates = set(non_empty[:3] + non_empty[-3:])
        for cand in candidates:
            if len(cand) < 4:
                continue
            if _PURE_INT_LINE_RE.match(cand) or _PAGE_DECORATED_RE.match(cand):
                continue
            if _STRUCTURAL_HEADING_EXACT_RE.match(cand):
                continue
            freq[cand.lower()] += 1

    min_count = max(3, int(round(total_pages * 0.30)))
    return {line_low for line_low, cnt in freq.items() if cnt >= min_count}


def extract_pdf_pages(pdf_path: Path) -> dict[str, Any]:
    """Extract per-page text with pypdf, strip headers/footers/page numbers, and detect scanned PDFs."""
    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    if page_count == 0:
        return {
            "page_count": 0,
            "text_page_count": 0,
            "empty_page_count": 0,
            "empty_pages": [],
            "pages": [],
            "is_scanned_without_text": True,
            "warning_message": "Berkas PDF kosong (0 halaman).",
        }

    raw_texts: list[str] = []
    for page in reader.pages:
        try:
            raw_texts.append(page.extract_text() or "")
        except Exception:
            raw_texts.append("")

    repeating_edges = _detect_repeating_edge_lines(raw_texts)
    pages: list[dict[str, Any]] = []
    empty_pages: list[int] = []

    for idx, raw in enumerate(raw_texts, start=1):
        cleaned = clean_extracted_page_text(raw, page_num=idx, repeating_edges=repeating_edges)
        words = cleaned.split()
        alnum_count = sum(1 for ch in cleaned if ch.isalnum())
        if len(words) >= 8 or alnum_count >= 40:
            pages.append(
                {
                    "page_num": idx,
                    "text": cleaned,
                    "word_count": len(words),
                    "token_count": count_tokens_approx(cleaned),
                }
            )
        else:
            empty_pages.append(idx)

    text_page_count = len(pages)
    empty_page_count = len(empty_pages)
    is_scanned_without_text = text_page_count == 0

    if is_scanned_without_text:
        warning = (
            "PDF terdeteksi sebagai hasil pindai (scan gambar) tanpa lapisan teks. "
            "Jalankan OCR terlebih dahulu sebelum mengindeks."
        )
    elif empty_pages:
        sample = ", ".join(str(p) for p in empty_pages[:8])
        suffix = ", ..." if len(empty_pages) > 8 else ""
        warning = (
            f"Sebagian halaman tidak memiliki teks yang dapat diekstrak "
            f"(halaman: {sample}{suffix}) dan dilewati."
        )
    else:
        warning = ""

    return {
        "page_count": page_count,
        "text_page_count": text_page_count,
        "empty_page_count": empty_page_count,
        "empty_pages": empty_pages,
        "pages": pages,
        "is_scanned_without_text": is_scanned_without_text,
        "warning_message": warning,
    }


def extract_pasal_labels(text: str, carry_pasal: str = "") -> tuple[str, str]:
    """Detect Indonesian regulatory Pasal headings inside chunk text with carry-over fallback."""
    matches = _PASAL_RE.findall(str(text or ""))
    nums = list(dict.fromkeys(m.upper() for m in matches if m))
    if not nums:
        return carry_pasal, carry_pasal
    if len(nums) == 1:
        label = f"Pasal {nums[0]}"
    elif len(nums) == 2:
        label = f"Pasal {nums[0]}, {nums[1]}"
    else:
        label = f"Pasal {nums[0]} s.d. {nums[-1]}"
    return label, f"Pasal {nums[-1]}"


def _split_oversized_segment(text: str, *, max_tokens: int, target_tokens: int) -> list[str]:
    if count_tokens_approx(text) <= max_tokens:
        return [text]

    sentences = [s.strip() for s in re.split(r"(?<=[.;!?])\s+", text) if s.strip()]
    pieces: list[str] = []
    buf = ""
    for sent in sentences:
        if count_tokens_approx(sent) > max_tokens:
            if buf:
                pieces.append(buf)
                buf = ""
            words = sent.split()
            word_limit = max(60, int(round(target_tokens / 1.35)))
            for start in range(0, len(words), word_limit):
                pieces.append(" ".join(words[start : start + word_limit]))
            continue
        cand = f"{buf} {sent}".strip() if buf else sent
        if count_tokens_approx(cand) <= target_tokens:
            buf = cand
        else:
            if buf:
                pieces.append(buf)
            buf = sent
    if buf:
        pieces.append(buf)
    return pieces or [text]


def _tail_overlap_text(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    words = str(text or "").split()
    target_words = max(1, int(round(overlap_tokens / 1.35)))
    if len(words) <= target_words:
        return ""
    return " ".join(words[-target_words:])


def chunk_pdf_pages(
    pages: list[dict[str, Any]],
    *,
    doc_prefix: str,
    filename: str,
    document_ref: str,
    source_type: str,
    target_tokens: int = 620,
    max_tokens: int = 780,
    overlap_tokens: int = 110,
) -> list[dict[str, Any]]:
    """Split extracted PDF pages into 500-800 token overlapping chunks with page and Pasal metadata."""
    segments: list[tuple[int, str]] = []
    sub_limit = min(230, max(160, max_tokens // 3))
    for pg in pages:
        p_num = int(pg["page_num"])
        raw_parts = re.split(r"\n\s*\n|\n(?=\s*Pasal\s+\d+\b)", str(pg["text"]), flags=re.IGNORECASE)
        for part in raw_parts:
            cleaned = part.strip()
            if not cleaned:
                continue
            for piece in _split_oversized_segment(
                cleaned, max_tokens=sub_limit, target_tokens=max(120, sub_limit - 30)
            ):
                if piece.strip():
                    segments.append((p_num, piece.strip()))

    if not segments:
        return []

    chunks: list[dict[str, Any]] = []
    buf: list[tuple[int, str]] = []
    carry_pasal = ""

    def _join_segments(items: list[tuple[int, str]]) -> str:
        joined = ""
        for _p, seg_txt in items:
            s = seg_txt.strip()
            if not s:
                continue
            if not joined:
                joined = s
                continue
            prev_ends_sentence = bool(_TERMINAL_PUNCT_RE.search(joined)) and not bool(_ABBREV_END_RE.search(joined))
            next_is_struct = bool(_STRUCTURAL_START_RE.match(s) or _is_all_caps_heading(s))
            if not prev_ends_sentence and not next_is_struct:
                joined = f"{joined} {s}"
            else:
                joined = f"{joined}\n\n{s}"
        return joined.strip()

    def _flush_buffer(buf_items: list[tuple[int, str]]) -> dict[str, Any]:
        nonlocal carry_pasal
        chunk_idx = len(chunks) + 1
        chunk_text = _join_segments(buf_items)
        page_start = min(p for p, _ in buf_items)
        page_end = max(p for p, _ in buf_items)
        pasal_label, carry_pasal = extract_pasal_labels(chunk_text, carry_pasal=carry_pasal)
        tok_cnt = count_tokens_approx(chunk_text)
        return {
            "chunk_id": f"{doc_prefix}_P{page_start:03d}_C{chunk_idx:02d}",
            "filename": filename,
            "doc_prefix": doc_prefix,
            "document_ref": document_ref,
            "source_type": source_type,
            "page_start": page_start,
            "page_end": page_end,
            "pasal_label": pasal_label,
            "chunk_index_in_doc": chunk_idx,
            "token_count": tok_cnt,
            "char_count": len(chunk_text),
            "text": chunk_text,
        }

    for p_num, seg in segments:
        if not buf:
            buf.append((p_num, seg))
            continue

        cur_text = _join_segments(buf)
        cur_tokens = count_tokens_approx(cur_text)
        cand_tokens = count_tokens_approx(f"{cur_text}\n\n{seg}")

        should_flush = cand_tokens > max_tokens or (cur_tokens >= 500 and cand_tokens > target_tokens + 60)
        if should_flush:
            emitted = _flush_buffer(buf)
            chunks.append(emitted)
            overlap_str = _tail_overlap_text(emitted["text"], overlap_tokens)
            overlap_page = buf[-1][0]
            buf = []
            if overlap_str:
                buf.append((overlap_page, overlap_str))
            buf.append((p_num, seg))
        else:
            buf.append((p_num, seg))

    if buf:
        chunks.append(_flush_buffer(buf))

    return chunks


class VectorIndexService:
    """Manages persistent PDF extraction, CPU embedding, atomic FAISS+SQLite writes, and live job status."""

    def __init__(
        self,
        *,
        db_path: Path,
        pdf_dir: Path,
        vector_index_dir: Path,
        rag_service: RagService,
        catalog: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.pdf_dir = Path(pdf_dir).resolve()
        self.vector_index_dir = Path(vector_index_dir).resolve()
        self.rag_service = rag_service
        self.catalog = catalog or PDF_INDEX_CATALOG

        self._build_lock = asyncio.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_job_id: str | None = None
        self._latest_job_id: str | None = None

    @property
    def faiss_path(self) -> Path:
        return self.vector_index_dir / "pdf_chunks.faiss"

    @property
    def manifest_path(self) -> Path:
        return self.vector_index_dir / "vector_index_manifest.json"

    def is_busy(self) -> bool:
        return self._active_job_id is not None

    def validate_filenames(self, filenames: list[str] | None) -> list[str]:
        if filenames is None or len(filenames) == 0:
            return list(self.catalog.keys())
        validated: list[str] = []
        seen: set[str] = set()
        for raw in filenames:
            fname = str(raw or "").strip()
            if "/" in fname or "\\" in fname or ".." in fname:
                raise ApiError(400, "INVALID_PDF_FILENAME", "Nama berkas PDF tidak valid.")
            if fname not in self.catalog:
                raise ApiError(
                    404,
                    "PDF_NOT_IN_ALLOWLIST",
                    f"Berkas {fname!r} tidak termasuk 5 dokumen resmi allowlist.",
                )
            if fname not in seen:
                seen.add(fname)
                validated.append(fname)
        return validated

    def get_job(self, job_id: str) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            raise ApiError(404, "INDEX_JOB_NOT_FOUND", f"Job indeks {job_id!r} tidak ditemukan.")
        return dict(job)

    def _faiss_consistent_with_db(self, conn: Any) -> bool:
        if not self.faiss_path.is_file():
            cnt = int(conn.execute("SELECT COUNT(*) AS c FROM vector_index_chunks").fetchone()["c"])
            return cnt == 0
        try:
            idx = faiss.deserialize_index(np.frombuffer(self.faiss_path.read_bytes(), dtype=np.uint8))
            cnt = int(conn.execute("SELECT COUNT(*) AS c FROM vector_index_chunks").fetchone()["c"])
            return int(idx.ntotal) == cnt
        except Exception:
            return False

    def get_status(self) -> dict[str, Any]:
        """Return status of all 5 allowlist PDFs, persistent FAISS statistics, and job state."""
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute("SELECT * FROM vector_index_documents").fetchall()
            db_docs = {str(r["filename"]): dict(r) for r in rows}
            chunk_totals_rows = conn.execute(
                "SELECT filename, COUNT(*) AS cnt, COALESCE(SUM(token_count), 0) AS toks FROM vector_index_chunks GROUP BY filename"
            ).fetchall()
            chunk_stats = {str(r["filename"]): dict(r) for r in chunk_totals_rows}
        finally:
            conn.close()

        active_job = dict(self._jobs[self._active_job_id]) if self._active_job_id and self._active_job_id in self._jobs else None
        active_file = active_job.get("current_file") if active_job and active_job.get("status") == "running" else None

        documents: list[dict[str, Any]] = []
        total_pages_indexed = 0
        total_text_pages_indexed = 0
        indexed_docs_count = 0

        for fname, meta in self.catalog.items():
            fpath = self.pdf_dir / fname
            exists = fpath.is_file()
            size_bytes = fpath.stat().st_size if exists else 0
            current_sha = compute_file_sha256(fpath) if exists else None
            row = db_docs.get(fname)

            status = str(row["status"]) if row else "not_indexed"
            if active_file == fname:
                status = "indexing"

            stored_sha = row.get("file_sha256") if row else None
            hash_changed = bool(
                row
                and row.get("status") == "indexed"
                and stored_sha
                and current_sha
                and stored_sha != current_sha
            )

            page_count = int(row["page_count"]) if row else 0
            text_page_count = int(row["text_page_count"]) if row else 0
            empty_page_count = int(row["empty_page_count"]) if row else 0
            chunk_count = int(chunk_stats.get(fname, {}).get("cnt", row["chunk_count"] if row else 0))
            total_tokens = int(chunk_stats.get(fname, {}).get("toks", 0))

            if status == "indexed":
                indexed_docs_count += 1
                total_pages_indexed += page_count
                total_text_pages_indexed += text_page_count

            documents.append(
                {
                    "filename": fname,
                    "doc_prefix": meta["doc_prefix"],
                    "short_label": meta["short_label"],
                    "title": meta["title"],
                    "source_type": meta["source_type"],
                    "year": meta["year"],
                    "exists": exists,
                    "size_bytes": size_bytes,
                    "pdf_url": f"/api/v1/policies/pdfs/{fname}",
                    "status": status,
                    "file_sha256": stored_sha or current_sha,
                    "current_sha256": current_sha,
                    "hash_changed": hash_changed,
                    "page_count": page_count,
                    "text_page_count": text_page_count,
                    "empty_page_count": empty_page_count,
                    "chunk_count": chunk_count,
                    "total_tokens": total_tokens,
                    "warning_message": str(row.get("warning_message") or "") if row else "",
                    "error_message": str(row.get("error_message") or "") if row else "",
                    "last_indexed_at_utc": row.get("last_indexed_at_utc") if row else None,
                    "updated_at_utc": row.get("updated_at_utc") if row else None,
                }
            )

        rag_summary = self.rag_service.get_index_summary()
        faiss_exists = self.faiss_path.is_file()
        faiss_size = self.faiss_path.stat().st_size if faiss_exists else 0

        return {
            "documents": documents,
            "stats": {
                "total_allowed_documents": len(self.catalog),
                "indexed_documents_count": indexed_docs_count,
                "total_pages_indexed": total_pages_indexed,
                "total_text_pages_indexed": total_text_pages_indexed,
                "pdf_chunk_count": rag_summary["pdf_chunk_count"],
                "pdf_faiss_ntotal": rag_summary["pdf_faiss_ntotal"],
                "policy_corpus_documents": rag_summary["policy_corpus_documents"],
                "total_vectors": rag_summary["faiss_ntotal"],
                "embedding_model": rag_summary["embedding_model"],
                "embedding_dim": rag_summary["embedding_dim"],
                "embedding_device": rag_summary["embedding_device"],
                "dense_backend": rag_summary["dense_backend"],
                "faiss_file_path": str(self.faiss_path),
                "faiss_file_exists": faiss_exists,
                "faiss_file_size_bytes": faiss_size,
                "contains_google_text": False,
            },
            "busy": self.is_busy(),
            "active_job": active_job,
            "latest_job": dict(self._jobs[self._latest_job_id])
            if self._latest_job_id and self._latest_job_id in self._jobs
            else None,
        }

    def _upsert_document_state(
        self,
        *,
        filename: str,
        status: str,
        file_sha256: str | None = None,
        file_size_bytes: int = 0,
        page_count: int = 0,
        text_page_count: int = 0,
        empty_page_count: int = 0,
        chunk_count: int = 0,
        warning_message: str = "",
        error_message: str = "",
        last_indexed_at_utc: str | None = None,
    ) -> None:
        meta = self.catalog[filename]
        now_utc = format_utc_iso()
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO vector_index_documents (
                    filename, doc_prefix, title, source_type, file_sha256, file_size_bytes,
                    status, page_count, text_page_count, empty_page_count, chunk_count,
                    warning_message, error_message, last_indexed_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(filename) DO UPDATE SET
                    file_sha256 = COALESCE(excluded.file_sha256, vector_index_documents.file_sha256),
                    file_size_bytes = excluded.file_size_bytes,
                    status = excluded.status,
                    page_count = excluded.page_count,
                    text_page_count = excluded.text_page_count,
                    empty_page_count = excluded.empty_page_count,
                    chunk_count = excluded.chunk_count,
                    warning_message = excluded.warning_message,
                    error_message = excluded.error_message,
                    last_indexed_at_utc = COALESCE(excluded.last_indexed_at_utc, vector_index_documents.last_indexed_at_utc),
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    filename,
                    meta["doc_prefix"],
                    meta["title"],
                    meta["source_type"],
                    file_sha256,
                    int(file_size_bytes),
                    status,
                    int(page_count),
                    int(text_page_count),
                    int(empty_page_count),
                    int(chunk_count),
                    warning_message,
                    error_message,
                    last_indexed_at_utc,
                    now_utc,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _remove_document_chunks_atomic(self, filename: str) -> None:
        """Remove chunks of a single failed/empty document while rebuilding remaining FAISS vectors atomically."""
        self.vector_index_dir.mkdir(parents=True, exist_ok=True)
        conn = get_connection(self.db_path)
        try:
            other_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT chunk_id, filename, text, faiss_pos
                    FROM vector_index_chunks
                    WHERE filename != ?
                    ORDER BY filename ASC, chunk_index_in_doc ASC
                    """,
                    (filename,),
                ).fetchall()
            ]
            if not other_rows:
                conn.execute("DELETE FROM vector_index_chunks WHERE filename = ?", (filename,))
                conn.commit()
                if self.faiss_path.is_file():
                    self.faiss_path.unlink()
                if self.manifest_path.is_file():
                    self.manifest_path.unlink()
                self.rag_service.reload_pdf_index()
                return

            vecs = self._load_or_encode_other_vectors(other_rows)
            dim = int(vecs.shape[1])
            new_index = faiss.IndexFlatIP(dim)
            new_index.add(vecs)

            tmp_faiss = self.vector_index_dir / "pdf_chunks.faiss.tmp"
            with tmp_faiss.open("wb") as fh:
                fh.write(bytes(faiss.serialize_index(new_index)))
                fh.flush()
                os.fsync(fh.fileno())

            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM vector_index_chunks WHERE filename = ?", (filename,))
            for pos, row in enumerate(other_rows):
                conn.execute(
                    "UPDATE vector_index_chunks SET faiss_pos = ? WHERE chunk_id = ?",
                    (pos, row["chunk_id"]),
                )
            conn.commit()
            os.replace(tmp_faiss, self.faiss_path)
        finally:
            conn.close()
        self.rag_service.reload_pdf_index()

    def _load_or_encode_other_vectors(self, other_rows: list[dict[str, Any]]) -> np.ndarray:
        if not other_rows:
            dim = int(self.rag_service.embedding_dim or 768)
            return np.zeros((0, dim), dtype=np.float32)

        existing_index = None
        if self.faiss_path.is_file():
            try:
                existing_index = faiss.deserialize_index(
                    np.frombuffer(self.faiss_path.read_bytes(), dtype=np.uint8)
                )
            except Exception:
                existing_index = None

        if existing_index is not None:
            ntotal = int(existing_index.ntotal)
            if all(0 <= int(r["faiss_pos"]) < ntotal for r in other_rows):
                vecs = np.vstack([existing_index.reconstruct(int(r["faiss_pos"])) for r in other_rows])
                return np.ascontiguousarray(vecs, dtype=np.float32)

        return self.rag_service.encode_texts_cpu([r["text"] for r in other_rows], is_query=False, batch_size=16)

    def _commit_document_chunks_atomic(
        self,
        *,
        filename: str,
        file_sha256: str,
        file_size_bytes: int,
        extract_info: dict[str, Any],
        new_chunks: list[dict[str, Any]],
        new_embeddings: np.ndarray,
    ) -> None:
        """Atomically persist FAISS index file, manifest, and SQLite chunk metadata."""
        self.vector_index_dir.mkdir(parents=True, exist_ok=True)
        meta = self.catalog[filename]
        now_utc = format_utc_iso()

        conn = get_connection(self.db_path)
        try:
            other_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT chunk_id, filename, chunk_index_in_doc, text, faiss_pos
                    FROM vector_index_chunks
                    WHERE filename != ?
                    ORDER BY filename ASC, chunk_index_in_doc ASC
                    """,
                    (filename,),
                ).fetchall()
            ]
            other_vecs = self._load_or_encode_other_vectors(other_rows)

            combined_parts: list[tuple[str, np.ndarray, dict[str, Any] | None]] = []
            for idx, r in enumerate(other_rows):
                combined_parts.append(("existing", other_vecs[idx : idx + 1], r))
            for idx, c in enumerate(new_chunks):
                combined_parts.append(("new", new_embeddings[idx : idx + 1], c))
            combined_parts.sort(
                key=lambda item: (
                    str(item[2]["filename"]),
                    int(item[2].get("chunk_index_in_doc") or 0),
                )
            )

            all_vecs = np.ascontiguousarray(np.vstack([item[1] for item in combined_parts]), dtype=np.float32)
            dim = int(all_vecs.shape[1])
            faiss_index = faiss.IndexFlatIP(dim)
            faiss_index.add(all_vecs)

            tmp_faiss = self.vector_index_dir / "pdf_chunks.faiss.tmp"
            with tmp_faiss.open("wb") as fh:
                fh.write(bytes(faiss.serialize_index(faiss_index)))
                fh.flush()
                os.fsync(fh.fileno())

            new_chunk_rows: list[tuple[Any, ...]] = []
            other_pos_updates: list[tuple[int, str]] = []
            for pos, (kind, _vec, payload) in enumerate(combined_parts):
                assert payload is not None
                if kind == "new":
                    new_chunk_rows.append(
                        (
                            payload["chunk_id"],
                            payload["filename"],
                            payload["doc_prefix"],
                            payload["document_ref"],
                            payload["source_type"],
                            int(payload["page_start"]),
                            int(payload["page_end"]),
                            str(payload.get("pasal_label") or ""),
                            int(payload["chunk_index_in_doc"]),
                            int(payload["token_count"]),
                            int(payload["char_count"]),
                            payload["text"],
                            int(pos),
                            now_utc,
                        )
                    )
                else:
                    other_pos_updates.append((int(pos), str(payload["chunk_id"])))

            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO vector_index_documents (
                    filename, doc_prefix, title, source_type, file_sha256, file_size_bytes,
                    status, page_count, text_page_count, empty_page_count, chunk_count,
                    warning_message, error_message, last_indexed_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(filename) DO UPDATE SET
                    file_sha256 = excluded.file_sha256,
                    file_size_bytes = excluded.file_size_bytes,
                    status = excluded.status,
                    page_count = excluded.page_count,
                    text_page_count = excluded.text_page_count,
                    empty_page_count = excluded.empty_page_count,
                    chunk_count = excluded.chunk_count,
                    warning_message = excluded.warning_message,
                    error_message = '',
                    last_indexed_at_utc = excluded.last_indexed_at_utc,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    filename,
                    meta["doc_prefix"],
                    meta["title"],
                    meta["source_type"],
                    file_sha256,
                    int(file_size_bytes),
                    "indexed",
                    int(extract_info["page_count"]),
                    int(extract_info["text_page_count"]),
                    int(extract_info["empty_page_count"]),
                    len(new_chunks),
                    str(extract_info.get("warning_message") or ""),
                    "",
                    now_utc,
                    now_utc,
                ),
            )
            conn.execute("DELETE FROM vector_index_chunks WHERE filename = ?", (filename,))
            conn.executemany(
                """
                INSERT INTO vector_index_chunks (
                    chunk_id, filename, doc_prefix, document_ref, source_type,
                    page_start, page_end, pasal_label, chunk_index_in_doc,
                    token_count, char_count, text, faiss_pos, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                new_chunk_rows,
            )
            if other_pos_updates:
                conn.executemany(
                    "UPDATE vector_index_chunks SET faiss_pos = ? WHERE chunk_id = ?",
                    other_pos_updates,
                )

            doc_summary_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT filename, status, page_count, text_page_count, chunk_count, file_sha256, last_indexed_at_utc FROM vector_index_documents ORDER BY filename ASC"
                ).fetchall()
            ]
            conn.commit()

            manifest_payload = {
                "generated_at_utc": now_utc,
                "embedding_model": self.rag_service.embedding_model_name,
                "embedding_device": "cpu",
                "embedding_dim": dim,
                "faiss_ntotal": int(faiss_index.ntotal),
                "contains_google_text": False,
                "documents": doc_summary_rows,
            }
            tmp_manifest = self.vector_index_dir / "vector_index_manifest.json.tmp"
            with tmp_manifest.open("w", encoding="utf-8") as mfh:
                mfh.write(json.dumps(manifest_payload, ensure_ascii=False, indent=2))
                mfh.flush()
                os.fsync(mfh.fileno())

            os.replace(tmp_faiss, self.faiss_path)
            os.replace(tmp_manifest, self.manifest_path)
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

        self.rag_service.reload_pdf_index()

    def build_documents_sync(
        self,
        filenames: list[str] | None = None,
        *,
        force: bool = False,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Extract, chunk, CPU-embed, and atomically index one or more allowlisted PDFs."""
        target_files = self.validate_filenames(filenames)
        results: list[dict[str, Any]] = []
        total = len(target_files)

        for idx, fname in enumerate(target_files):
            t0 = time.perf_counter()
            meta = self.catalog[fname]
            fpath = self.pdf_dir / fname

            def _emit(stage: str, pct_in_doc: float, msg: str) -> None:
                if progress_cb:
                    overall = round(((idx + max(0.0, min(1.0, pct_in_doc))) / max(1, total)) * 100.0, 1)
                    progress_cb(
                        {
                            "current_file": fname,
                            "current_index": idx + 1,
                            "total_files": total,
                            "stage": stage,
                            "progress_pct": overall,
                            "message": msg,
                        }
                    )

            if not fpath.is_file():
                err = f"Berkas {fname!r} belum tersedia di {self.pdf_dir}."
                self._upsert_document_state(filename=fname, status="failed", error_message=err)
                res = {
                    "filename": fname,
                    "action": "failed",
                    "status": "failed",
                    "page_count": 0,
                    "text_page_count": 0,
                    "chunk_count": 0,
                    "warning_message": "",
                    "error_message": err,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                results.append(res)
                _emit("failed", 1.0, err)
                continue

            file_size = fpath.stat().st_size
            file_sha = compute_file_sha256(fpath)

            conn = get_connection(self.db_path)
            try:
                existing_row = conn.execute(
                    "SELECT * FROM vector_index_documents WHERE filename = ?",
                    (fname,),
                ).fetchone()
                faiss_ok = self._faiss_consistent_with_db(conn)
            finally:
                conn.close()

            if (
                not force
                and existing_row is not None
                and str(existing_row["status"]) == "indexed"
                and str(existing_row["file_sha256"] or "") == file_sha
                and int(existing_row["chunk_count"] or 0) > 0
                and faiss_ok
            ):
                res = {
                    "filename": fname,
                    "action": "skipped_unchanged",
                    "status": "indexed",
                    "file_sha256": file_sha,
                    "page_count": int(existing_row["page_count"]),
                    "text_page_count": int(existing_row["text_page_count"]),
                    "chunk_count": int(existing_row["chunk_count"]),
                    "warning_message": str(existing_row["warning_message"] or ""),
                    "error_message": "",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                results.append(res)
                _emit("skipped", 1.0, f"Lewati {fname} (hash SHA-256 tidak berubah).")
                continue

            self._upsert_document_state(
                filename=fname,
                status="indexing",
                file_sha256=file_sha,
                file_size_bytes=file_size,
            )
            _emit("extracting", 0.15, f"Mengekstrak teks per halaman dari {fname}...")

            try:
                extract_info = extract_pdf_pages(fpath)
            except Exception as exc:
                err = f"Gagal membaca PDF {fname}: {exc}"
                self._upsert_document_state(
                    filename=fname,
                    status="failed",
                    file_sha256=file_sha,
                    file_size_bytes=file_size,
                    error_message=err,
                )
                results.append(
                    {
                        "filename": fname,
                        "action": "failed",
                        "status": "failed",
                        "file_sha256": file_sha,
                        "page_count": 0,
                        "text_page_count": 0,
                        "chunk_count": 0,
                        "warning_message": "",
                        "error_message": err,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                )
                _emit("failed", 1.0, err)
                continue

            if extract_info["is_scanned_without_text"]:
                warn = extract_info["warning_message"]
                self._upsert_document_state(
                    filename=fname,
                    status="failed",
                    file_sha256=file_sha,
                    file_size_bytes=file_size,
                    page_count=extract_info["page_count"],
                    text_page_count=0,
                    empty_page_count=extract_info["empty_page_count"],
                    chunk_count=0,
                    warning_message=warn,
                    error_message=warn,
                )
                self._remove_document_chunks_atomic(fname)
                results.append(
                    {
                        "filename": fname,
                        "action": "failed",
                        "status": "failed",
                        "file_sha256": file_sha,
                        "page_count": extract_info["page_count"],
                        "text_page_count": 0,
                        "chunk_count": 0,
                        "warning_message": warn,
                        "error_message": warn,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                )
                _emit("failed", 1.0, warn)
                continue

            _emit("chunking", 0.35, f"Memecah teks {extract_info['text_page_count']} halaman menjadi chunk...")
            new_chunks = chunk_pdf_pages(
                extract_info["pages"],
                doc_prefix=meta["doc_prefix"],
                filename=fname,
                document_ref=meta["short_label"],
                source_type=meta["source_type"],
            )
            if not new_chunks:
                warn = "Tidak ada chunk teks valid yang terbentuk dari PDF ini."
                self._upsert_document_state(
                    filename=fname,
                    status="failed",
                    file_sha256=file_sha,
                    file_size_bytes=file_size,
                    page_count=extract_info["page_count"],
                    text_page_count=extract_info["text_page_count"],
                    empty_page_count=extract_info["empty_page_count"],
                    chunk_count=0,
                    warning_message=warn,
                    error_message=warn,
                )
                self._remove_document_chunks_atomic(fname)
                results.append(
                    {
                        "filename": fname,
                        "action": "failed",
                        "status": "failed",
                        "file_sha256": file_sha,
                        "page_count": extract_info["page_count"],
                        "text_page_count": extract_info["text_page_count"],
                        "chunk_count": 0,
                        "warning_message": warn,
                        "error_message": warn,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                )
                _emit("failed", 1.0, warn)
                continue

            for c in new_chunks:
                assert_rag_document_compliant(
                    {
                        "doc_id": c["chunk_id"],
                        "destination_id": "POLICY_GLOBAL",
                        "destination_name": meta["short_label"],
                        "source_type": c["source_type"],
                        "text": c["text"],
                        "metadata": {
                            "filename": c["filename"],
                            "page_start": c["page_start"],
                            "page_end": c["page_end"],
                            "pasal_label": c["pasal_label"],
                        },
                    },
                    context=f"pdf_chunk:{c['chunk_id']}",
                )

            _emit("embedding", 0.50, f"Membuat vektor CPU (multilingual-e5-base) untuk {len(new_chunks)} chunk...")
            batch_sz = 16
            vec_batches: list[np.ndarray] = []
            texts = [c["text"] for c in new_chunks]
            with self.rag_service.inference_guard():
                for start in range(0, len(texts), batch_sz):
                    sub_texts = texts[start : start + batch_sz]
                    sub_vecs = self.rag_service.encode_texts_cpu(sub_texts, is_query=False, batch_size=batch_sz)
                    vec_batches.append(sub_vecs)
                    done_frac = min(1.0, (start + len(sub_texts)) / max(1, len(texts)))
                    _emit(
                        "embedding",
                        0.50 + 0.35 * done_frac,
                        f"Embedding CPU {start + len(sub_texts)}/{len(texts)} chunk ({fname})...",
                    )
            new_embeddings = np.ascontiguousarray(np.vstack(vec_batches), dtype=np.float32)

            _emit("committing", 0.90, f"Menyimpan indeks FAISS dan metadata SQLite untuk {fname}...")
            self._commit_document_chunks_atomic(
                filename=fname,
                file_sha256=file_sha,
                file_size_bytes=file_size,
                extract_info=extract_info,
                new_chunks=new_chunks,
                new_embeddings=new_embeddings,
            )

            res = {
                "filename": fname,
                "action": "indexed",
                "status": "indexed",
                "file_sha256": file_sha,
                "page_count": extract_info["page_count"],
                "text_page_count": extract_info["text_page_count"],
                "chunk_count": len(new_chunks),
                "warning_message": extract_info["warning_message"],
                "error_message": "",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            results.append(res)
            _emit("completed_file", 1.0, f"Selesai mengindeks {fname} ({len(new_chunks)} chunk).")

        return results

    async def start_build_job(
        self,
        *,
        filenames: list[str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Start an asynchronous indexing job protected by single-writer lock."""
        target_files = self.validate_filenames(filenames)
        if self._build_lock.locked() or self.is_busy():
            raise ApiError(
                409,
                "INDEX_BUSY",
                "Proses pembangunan indeks vektor dokumen sedang berjalan; tunggu hingga selesai.",
            )

        job_id = f"IDX_{uuid.uuid4().hex[:10].upper()}"
        job_record: dict[str, Any] = {
            "job_id": job_id,
            "status": "pending",
            "force": bool(force),
            "target_files": target_files,
            "total_files": len(target_files),
            "completed_files": 0,
            "current_file": None,
            "stage": "queued",
            "progress_pct": 0.0,
            "message": f"Antrean pembangunan indeks untuk {len(target_files)} dokumen...",
            "results": [],
            "error_message": None,
            "started_at_utc": format_utc_iso(),
            "finished_at_utc": None,
        }
        self._jobs[job_id] = job_record
        self._active_job_id = job_id
        self._latest_job_id = job_id

        def _on_progress(ev: dict[str, Any]) -> None:
            job_record["status"] = "running"
            job_record["current_file"] = ev.get("current_file")
            job_record["stage"] = ev.get("stage")
            job_record["progress_pct"] = float(ev.get("progress_pct") or 0.0)
            job_record["message"] = str(ev.get("message") or "")
            if ev.get("stage") in {"completed_file", "skipped", "failed"}:
                job_record["completed_files"] = int(ev.get("current_index") or job_record["completed_files"])

        async def _runner() -> None:
            async with self._build_lock:
                job_record["status"] = "running"
                try:
                    results = await asyncio.to_thread(
                        self.build_documents_sync,
                        target_files,
                        force=force,
                        progress_cb=_on_progress,
                    )
                    job_record["results"] = results
                    job_record["completed_files"] = len(results)
                    job_record["progress_pct"] = 100.0
                    job_record["current_file"] = None
                    job_record["stage"] = "done"
                    has_failures = any(r["status"] == "failed" for r in results)
                    job_record["status"] = "completed_with_warnings" if has_failures else "completed"
                    indexed_n = sum(1 for r in results if r["action"] == "indexed")
                    skipped_n = sum(1 for r in results if r["action"] == "skipped_unchanged")
                    failed_n = sum(1 for r in results if r["action"] == "failed")
                    job_record["message"] = (
                        f"Selesai: {indexed_n} diindeks, {skipped_n} dilewati (hash sama), {failed_n} gagal."
                    )
                except Exception as exc:
                    job_record["status"] = "failed"
                    job_record["stage"] = "error"
                    job_record["error_message"] = str(exc)
                    job_record["message"] = f"Pembangunan indeks gagal: {exc}"
                finally:
                    job_record["finished_at_utc"] = format_utc_iso()
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        asyncio.create_task(_runner())
        return dict(job_record)

    def search(
        self,
        *,
        query: str,
        top_k: int = 5,
        filename: str | None = None,
        retrieval_mode: str = "hybrid",
        include_policy_corpus: bool = False,
    ) -> dict[str, Any]:
        """Quick search against indexed PDF chunks (or optionally merged with curated policy corpus)."""
        fname_filter: str | None = None
        if filename and filename.strip():
            fname_filter = self.validate_filenames([filename.strip()])[0]

        if include_policy_corpus and fname_filter is None:
            hits, elapsed_ms = self.rag_service.retrieve(
                query,
                top_k=top_k,
                destination_id=None,
                retrieval_mode=retrieval_mode,
                include_pdf_chunks=True,
            )
        else:
            hits, elapsed_ms = self.rag_service.search_pdf_chunks(
                query,
                top_k=top_k,
                filename=fname_filter,
                retrieval_mode=retrieval_mode,
            )

        return {
            "query": query,
            "retrieval_mode": retrieval_mode,
            "filename_filter": fname_filter,
            "include_policy_corpus": include_policy_corpus,
            "elapsed_ms": elapsed_ms,
            "total_hits": len(hits),
            "hits": hits,
        }

    def list_document_chunks(self, filename: str, *, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        fname = self.validate_filenames([filename])[0]
        conn = get_connection(self.db_path)
        try:
            total = int(
                conn.execute(
                    "SELECT COUNT(*) AS cnt FROM vector_index_chunks WHERE filename = ?",
                    (fname,),
                ).fetchone()["cnt"]
            )
            rows = conn.execute(
                """
                SELECT chunk_id, filename, doc_prefix, document_ref, source_type,
                       page_start, page_end, pasal_label, chunk_index_in_doc,
                       token_count, char_count, text, faiss_pos, created_at_utc
                FROM vector_index_chunks
                WHERE filename = ?
                ORDER BY chunk_index_in_doc ASC
                LIMIT ? OFFSET ?
                """,
                (fname, max(1, min(200, int(limit))), max(0, int(offset))),
            ).fetchall()
            return {
                "filename": fname,
                "total": total,
                "limit": limit,
                "offset": offset,
                "chunks": [dict(r) for r in rows],
            }
        finally:
            conn.close()
