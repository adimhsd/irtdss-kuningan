"""CPU-pinned Hybrid RAG index (BM25 + FAISS multilingual-e5-base + optional CPU Cross-Encoder) & LLM prompts."""

from __future__ import annotations

import os
import time
from typing import Any

# Ensure Drive D offline cache before loading SentenceTransformer / CrossEncoder
os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from gmaps_research.primary_corpus import anonymize_pii
from gmaps_research.rag_dss import (
    HybridRagIndex,
    generate_grounded_dss_brief,
    load_policy_corpus,
)

from app.config import EMBEDDING_MODEL_NAME, RERANKER_MODEL_NAME

VALID_RETRIEVAL_MODES = frozenset({"hybrid", "hybrid_rerank", "bm25", "dense"})
PUBLIC_CORPUS_SOURCE_TYPES = frozenset(
    {"ripparda_policy_open", "government_regulation_open", "bps_statistics_open"}
)

SYS_PROMPT_IRTDSS = (
    "Anda adalah asisten resmi Sistem Pendukung Keputusan Pariwisata Daerah (IRTDSS/SIMPARDA) Kabupaten Kuningan. "
    "Jawab pertanyaan pengguna dalam Bahasa Indonesia yang jelas, ringkas, dan mudah dipahami pengambil kebijakan (3 sampai 5 kalimat atau poin terstruktur) "
    "HANYA berdasarkan [PROFIL_SPASIAL_MCDM] (jika disertakan) dan [DOKUMEN_KEBIJAKAN_RESMI] pada giliran pengguna terakhir. "
    "ATURAN WAJIB SITASI: setiap kalimat utama atau poin jawaban WAJIB mencantumkan minimal satu kode sumber persis di dalam tanda kurung siku [], "
    "misalnya [RTRW_011], [RIPPARKAB_006], atau [PROFIL_SPASIAL_MCDM]. Jangan menulis kode dokumen tanpa tanda kurung siku dan jangan mengarang kode baru atau angka baru. "
    "ATURAN ANTI-PENOLAKAN BERLEBIHAN: apabila tersedia potongan dokumen yang relevan pada konteks, Anda WAJIB menjawab berdasarkan bukti tersebut dan dilarang menolak. "
    "Hanya jika topik pertanyaan benar-benar berada di luar pariwisata, tata ruang, akomodasi, atau kebijakan Kabupaten Kuningan, jawab persis: "
    "'Informasi tidak ditemukan dalam korpus kebijakan maupun profil spasial yang tersedia.' "
    "Jangan pernah menyalin kode contoh [CONTOH_001] ke jawaban nyata."
)

SYS_PROMPT_IRTDSS_OPENAI = (
    "Anda adalah asisten resmi Sistem Pendukung Keputusan Pariwisata Daerah (IRTDSS/SIMPARDA) Kabupaten Kuningan. "
    "Jawab pertanyaan pengguna dalam Bahasa Indonesia yang jelas, ringkas, dan mudah dipahami pengambil kebijakan (3 sampai 5 kalimat atau poin terstruktur) "
    "HANYA berdasarkan potongan [DOKUMEN_KEBIJAKAN_RESMI] pada giliran pengguna terakhir. "
    "ATURAN WAJIB SITASI: setiap kalimat utama atau poin jawaban WAJIB mencantumkan minimal satu kode sumber persis di dalam tanda kurung siku [], "
    "seperti [RTRW_011], [RIPPARKAB_006], atau [BPS_001]. Jangan menulis kode dokumen tanpa tanda kurung siku dan jangan mengarang kode baru atau angka baru. "
    "ATURAN ANTI-PENOLAKAN BERLEBIHAN: selama tersedia kutipan kebijakan pada konteks yang menjawab sebagian atau seluruh pertanyaan, Anda WAJIB merangkum jawaban yang berguna dan dilarang menolak. "
    "Hanya jika topik pertanyaan benar-benar berada di luar pariwisata, tata ruang, akomodasi, atau kebijakan Kabupaten Kuningan, jawab persis: "
    "'Informasi tidak ditemukan dalam korpus kebijakan yang tersedia.' "
    "Jangan pernah menyalin kode contoh [CONTOH_001] ke jawaban nyata."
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


def _load_cpu_embedder(model_name: str) -> SentenceTransformer:
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except TypeError:
        return SentenceTransformer(model_name, device="cpu")


def _load_cpu_reranker(model_name: str) -> CrossEncoder:
    try:
        return CrossEncoder(model_name, device="cpu", max_length=512, local_files_only=True)
    except TypeError:
        return CrossEncoder(model_name, device="cpu", max_length=512)


class RagService:
    """CPU-pinned retrieval and structured prompt builder preserving 100% GPU VRAM for Ollama."""

    def __init__(self, data_store: DataStore, *, load_reranker_eager: bool = False) -> None:
        self.data_store = data_store
        self.embedding_model_name = EMBEDDING_MODEL_NAME
        self.reranker_model_name = RERANKER_MODEL_NAME
        self.embedding_device = "cpu"
        self.contains_google_text = False

        self.embedder = _load_cpu_embedder(self.embedding_model_name)
        self.reranker: CrossEncoder | None = (
            _load_cpu_reranker(self.reranker_model_name) if load_reranker_eager else None
        )

        docs = load_policy_corpus(self.data_store.policy_corpus_path)
        # Pass explicit CPU embedder so gmaps_research.HybridRagIndex never touches CUDA VRAM.
        self.index = HybridRagIndex(
            use_native_faiss=True,
            embedding_model_name=self.embedding_model_name,
            embedder=self.embedder,
            local_files_only=True,
        )
        self.index.add_documents(docs)

    def _get_reranker(self) -> CrossEncoder:
        if self.reranker is None:
            self.reranker = _load_cpu_reranker(self.reranker_model_name)
        return self.reranker

    def get_index_summary(self) -> dict[str, Any]:
        return {
            "total_documents": len(self.index.documents),
            "dense_backend": self.index.dense_backend,
            "embedding_device": self.embedding_device,
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.index.embedding_dim,
            "faiss_ntotal": self.index.faiss_ntotal,
            "indexed_sources": sorted(self.index.indexed_sources),
            "contains_google_text": self.contains_google_text,
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        destination_id: str | None = None,
        retrieval_mode: str = "hybrid",
    ) -> tuple[list[dict[str, Any]], float]:
        mode = str(retrieval_mode or "hybrid").strip().lower()
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"Mode retrieval tidak valid: {retrieval_mode!r}")

        dest_filter = destination_id.strip() if destination_id and destination_id.strip() else None
        t0 = time.perf_counter()

        if mode == "hybrid_rerank":
            pool_k = max(10, min(len(self.index.documents), top_k * 2))
            candidates = self.index.search(
                query,
                top_k=pool_k,
                destination_id=dest_filter,
                retrieval_mode="hybrid",
            )
            if candidates:
                reranker = self._get_reranker()
                pairs = [
                    (
                        query,
                        self.data_store.policy_by_doc_id.get(hit["doc_id"], {}).get("text", hit["text_snippet"]),
                    )
                    for hit in candidates
                ]
                scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
                paired = sorted(
                    zip(candidates, [float(s) for s in scores]),
                    key=lambda item: item[1],
                    reverse=True,
                )
                hits = []
                for hit, r_score in paired[:top_k]:
                    enriched = self._enrich_hit(hit, rerank_score=round(r_score, 4), mode="hybrid_rerank")
                    hits.append(enriched)
            else:
                hits = []
        else:
            raw_hits = self.index.search(
                query,
                top_k=top_k,
                destination_id=dest_filter,
                retrieval_mode=mode,
            )
            hits = [self._enrich_hit(h, rerank_score=None, mode=mode) for h in raw_hits]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, elapsed_ms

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
            "retrieval_mode": mode,
            "rrf_score": hit["rrf_score"],
            "bm25_score": hit["bm25_score"],
            "dense_score": hit["dense_score"],
            "rerank_score": rerank_score,
            "text": meta.get("text") or hit.get("text_snippet", ""),
            "text_snippet": hit.get("text_snippet", ""),
            "document_ref": meta.get("document_ref", ""),
            "article_section": meta.get("article_section", ""),
            "year": meta.get("year", ""),
            "license": meta.get("license", ""),
            "pdf_filename": meta.get("pdf_filename"),
            "secondary_pdfs": meta.get("secondary_pdfs", []),
            "pdf_url": meta.get("pdf_url"),
        }

    def build_strict_answer(
        self,
        question: str,
        hits: list[dict[str, Any]],
        destination_profile: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if destination_profile:
            brief = generate_grounded_dss_brief(destination_profile, hits)
            detail_lines = [brief["recommendation_summary"], ""]
            if destination_profile.get("is_landslide_art32"):
                detail_lines.append(
                    f"Catatan zonasi & akses: Kecamatan {destination_profile['kecamatan']} masuk koridor "
                    f"{destination_profile['corridor_id']}, rawan tanah longsor Pasal 32, jarak faskes terdekat "
                    f"{destination_profile['nearest_health_km']} km, akomodasi 3km={destination_profile['accommodation_3km']} [PROFIL_SPASIAL_MCDM]."
                )
            for idx, h in enumerate(hits, start=1):
                detail_lines.append(
                    f"{idx}. [{h['doc_id']}] ({h['document_ref']} | {h['article_section']}): {h['text']}"
                )
            return {
                "answer": "\n".join(detail_lines).strip(),
                "brief": brief,
            }

        cite_str = ", ".join(f"[{h['doc_id']}]" for h in hits)
        lines = [
            f"Ringkasan Rujukan Ketat (Zero-LLM) untuk pertanyaan: \"{question}\" didukung oleh dokumen {cite_str}.",
            "",
        ]
        for idx, h in enumerate(hits, start=1):
            lines.append(f"{idx}. [{h['doc_id']}] ({h['document_ref']} | {h['article_section']}): {h['text']}")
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
    ) -> list[dict[str, str]]:
        """Build chat messages with few-shot [DOC_ID] guidance and strict OpenAI privacy boundaries."""
        prov = str(provider or "ollama").strip().lower()
        blocks: list[str] = []
        valid_tags: list[str] = []

        if prov == "openai":
            safe_question, _ = anonymize_pii(str(question or "").strip())
            public_hits = [
                h
                for h in hits
                if str(h.get("source_type") or "").strip().lower() in PUBLIC_CORPUS_SOURCE_TYPES
            ]
            policy_lines = ["[DOKUMEN_KEBIJAKAN_RESMI]"]
            for idx, h in enumerate(public_hits, start=1):
                safe_text, _ = anonymize_pii(str(h.get("text") or ""))
                policy_lines.append(
                    f"Kutipan {idx} [{h['doc_id']}] ({h['document_ref']} | {h['article_section']}): {safe_text}"
                )
                valid_tags.append(f"[{h['doc_id']}]")
            blocks.append("\n".join(policy_lines))
            sys_prompt = SYS_PROMPT_IRTDSS_OPENAI
            final_question = safe_question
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
                policy_lines.append(
                    f"Kutipan {idx} [{h['doc_id']}] ({h['document_ref']} | {h['article_section']}): {h['text']}"
                )
                valid_tags.append(f"[{h['doc_id']}]")
            blocks.append("\n".join(policy_lines))
            sys_prompt = SYS_PROMPT_IRTDSS
            final_question = str(question or "").strip()

        tag_str = ", ".join(valid_tags) if valid_tags else "(tidak ada)"
        user_prompt = (
            "\n\n".join(blocks)
            + f"\n\nKode [DOC_ID] yang valid untuk dikutip: {tag_str}\n"
            + "Aturan wajib: Tulis jawaban 3 sampai 5 kalimat atau poin ringkas, dan setiap klaim WAJIB menyertakan tag [DOC_ID] persis dari daftar di atas.\n"
            + f"Pertanyaan Pengguna: {final_question}"
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": FEW_SHOT_USER},
            {"role": "assistant", "content": FEW_SHOT_ASSISTANT},
            {"role": "user", "content": user_prompt},
        ]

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
        vecs = self.embedder.encode(
            [f"query: {a}", f"passage: {b}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vecs, dtype=np.float32)
        sim = float(np.dot(arr[0], arr[1]))
        return round(max(0.0, min(1.0, sim)), 4)
