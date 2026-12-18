"""Standalone CLI builder and status inspector for the persistent 5-PDF FAISS vector index."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if os.name == "nt":
    os.environ.setdefault("UV_CACHE_DIR", r"D:\OpenBot-Cache\uv")
    os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")
    os.environ.setdefault("PIP_CACHE_DIR", r"D:\OpenBot-Cache\pip")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import AppSettings
from app.db import init_db, seed_baseline_snapshot
from app.services.data_loader import DataStore
from app.services.rag_service import RagService
from app.services.vector_index_service import VectorIndexService


def _print_status(svc: VectorIndexService) -> None:
    st = svc.get_status()
    stats = st["stats"]
    print("=== RINGKASAN INDEKS VEKTOR IRTDSS ===")
    print(f"Model Embedding : {stats['embedding_model']} (device={stats['embedding_device']}, dim={stats['embedding_dim']})")
    print(f"File FAISS      : {stats['faiss_file_path']} (exists={stats['faiss_file_exists']}, size={stats['faiss_file_size_bytes']} B)")
    print(
        f"Total Vektor    : {stats['total_vectors']} "
        f"(Korpus Kurasi={stats['policy_corpus_documents']}, Chunk PDF={stats['pdf_chunk_count']}, "
        f"PDF Terindeks={stats['indexed_documents_count']}/{stats['total_allowed_documents']})"
    )
    print("\nStatus per Dokumen Allowlist:")
    print("Filename | Status | Hal(Teks/Total) | Chunk | Token | Hash[:12] | Peringatan")
    for doc in st["documents"]:
        sha = (doc.get("file_sha256") or "-")[:12]
        warn = doc.get("warning_message") or "-"
        print(
            f"{doc['filename']} | {doc['status']} | "
            f"{doc['text_page_count']}/{doc['page_count']} | {doc['chunk_count']} | "
            f"{doc['total_tokens']} | {sha} | {warn}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build or inspect persistent CPU FAISS vector index for the 5 official IRTDSS policy PDFs."
    )
    parser.add_argument(
        "--files",
        type=str,
        default="",
        help="Daftar nama file PDF dipisahkan koma (kosong = seluruh 5 PDF allowlist).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Paksa bangun ulang walaupun hash SHA-256 berkas PDF tidak berubah.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Hanya tampilkan status indeks dan 5 dokumen PDF tanpa membangun.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Opsional: jalankan uji pencarian cepat setelah indeks siap.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Jumlah hasil untuk --query.")
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=("hybrid", "dense", "bm25"),
        help="Mode retrieval untuk --query.",
    )
    args = parser.parse_args()

    cfg = AppSettings()
    init_db(cfg.db_path)
    data_store = DataStore(cfg.toolkit_root)
    seed_baseline_snapshot(cfg.db_path, data_store)

    rag_service = RagService(
        data_store,
        load_reranker_eager=False,
        db_path=cfg.db_path,
        vector_index_dir=cfg.resolved_vector_index_dir,
    )
    svc = VectorIndexService(
        db_path=cfg.db_path,
        pdf_dir=data_store.pdf_dir,
        vector_index_dir=cfg.resolved_vector_index_dir,
        rag_service=rag_service,
    )

    if not args.status:
        target_files = [f.strip() for f in args.files.split(",") if f.strip()] or None
        results = svc.build_documents_sync(
            target_files,
            force=args.force,
            progress_cb=lambda ev: print(f"[{ev['progress_pct']:5.1f}%] {ev['message']}"),
        )
        print("\n=== HASIL PEMBANGUNAN INDEKS ===")
        print("Filename | Action | Status | Hal(Teks/Total) | Chunk | Hash[:12] | Waktu(ms) | Peringatan")
        for r in results:
            sha = (r.get("file_sha256") or "-")[:12]
            warn = r.get("warning_message") or r.get("error_message") or "-"
            print(
                f"{r['filename']} | {r['action']} | {r['status']} | "
                f"{r['text_page_count']}/{r['page_count']} | {r['chunk_count']} | "
                f"{sha} | {r['elapsed_ms']:.1f} | {warn}"
            )
        print()

    _print_status(svc)

    if args.query.strip():
        res = svc.search(
            query=args.query.strip(),
            top_k=args.top_k,
            retrieval_mode=args.mode,
            include_policy_corpus=False,
        )
        print(f"\n=== HASIL PENCARIAN CEPAT ({args.mode}, {res['elapsed_ms']} ms) ===")
        for idx, h in enumerate(res["hits"], start=1):
            print(
                f"{idx}. [{h['doc_id']}, {h['page_label']}] ({h['document_ref']} | {h['pasal_label'] or '-'}) "
                f"RRF={h['rrf_score']:.4f} Dense={h['dense_score']:.3f} BM25={h['bm25_score']:.2f}"
            )
            print(f"   {h['text_snippet']}...")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
