"""Tests for persistent 5-PDF vector indexing, chunking, idempotency, scanned-PDF warnings, search, and RAG integration."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfWriter

os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")

from app.config import AppSettings, GMAPS_TOOLKIT_ROOT, PROJECT_ROOT
from app.db import init_db
from app.main import create_app
from app.services.data_loader import DataStore
from app.services.rag_service import RagService
from app.services.vector_index_service import (
    VectorIndexService,
    chunk_pdf_pages,
    extract_pdf_pages,
)
from app.services.verifier import verify_response


def _make_isolated_client(tmp_path: Path) -> TestClient:
    admin_tok = "test-admin-token-vector"
    settings = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "isolated_vector.db",
        vector_index_dir=tmp_path / "vector_index",
        ollama_base_url="http://127.0.0.1:11434",
        llm_provider="ollama",
        openai_api_key="",
        admin_token=admin_tok,
        public_demo_mode=False,
        rate_limit_enabled=False,
    )
    app = create_app(settings=settings)
    tc = TestClient(app, headers={"X-Admin-Token": admin_tok})
    tc.__enter__()
    return tc


def _poll_index_job(tc: TestClient, job_id: str, timeout_s: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last_job = {}
    while time.monotonic() < deadline:
        resp = tc.get(f"/api/v1/index/jobs/{job_id}")
        assert resp.status_code == 200
        last_job = resp.json()
        if last_job["status"] in {"completed", "completed_with_warnings", "failed"}:
            return last_job
        time.sleep(0.15)
    raise AssertionError(f"Index job {job_id} did not finish within {timeout_s}s: {last_job}")


def test_scanned_pdf_detection_and_failure_warning(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    scan_pdf = pdf_dir / "scanned_empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.add_blank_page(width=595, height=842)
    with scan_pdf.open("wb") as fh:
        writer.write(fh)

    extracted = extract_pdf_pages(scan_pdf)
    assert extracted["page_count"] == 2
    assert extracted["text_page_count"] == 0
    assert extracted["is_scanned_without_text"] is True
    assert "pindai" in extracted["warning_message"].lower()

    db_path = tmp_path / "scan_test.db"
    init_db(db_path)
    ds = DataStore(GMAPS_TOOLKIT_ROOT)
    rag_svc = RagService(ds, load_reranker_eager=False, db_path=db_path, vector_index_dir=tmp_path / "vidx")
    svc = VectorIndexService(
        db_path=db_path,
        pdf_dir=pdf_dir,
        vector_index_dir=tmp_path / "vidx",
        rag_service=rag_svc,
        catalog={
            "scanned_empty.pdf": {
                "doc_prefix": "PDF_SCAN",
                "short_label": "Dokumen Scan Uji",
                "source_type": "government_regulation_open",
                "year": "2024",
                "license": "JDIH BPK",
                "title": "Dokumen Scan Uji",
            }
        },
    )
    results = svc.build_documents_sync(["scanned_empty.pdf"], force=True)
    assert len(results) == 1
    assert results[0]["action"] == "failed"
    assert results[0]["status"] == "failed"
    assert "pindai" in results[0]["warning_message"].lower()

    st = svc.get_status()
    assert st["documents"][0]["status"] == "failed"
    assert st["stats"]["pdf_chunk_count"] == 0


def test_chunk_pdf_pages_token_range_overlap_and_pasal() -> None:
    pages = []
    for pno in range(1, 5):
        para1 = (
            f"Pasal {pno * 10}\n"
            + " ".join(
                ["Pengembangan kawasan strategis pariwisata daerah Kabupaten Kuningan mengutamakan konservasi lingkungan."]
                * 28
            )
        )
        para2 = " ".join(
            ["Sarana prasarana aksesibilitas dan akomodasi masyarakat ditingkatkan di koridor timur selatan."] * 26
        )
        pages.append({"page_num": pno, "text": f"{para1}\n\n{para2}"})

    chunks = chunk_pdf_pages(
        pages,
        doc_prefix="PDF_TEST",
        filename="test.pdf",
        document_ref="Perda Uji",
        source_type="government_regulation_open",
    )
    assert len(chunks) >= 3
    for idx, ch in enumerate(chunks[:-1]):
        assert 500 <= ch["token_count"] <= 800, f"Unexpected token_count {ch['token_count']} on chunk {idx}"
        assert ch["page_start"] <= ch["page_end"]
        assert ch["chunk_id"].startswith("PDF_TEST_P")
    assert any("Pasal" in ch["pasal_label"] for ch in chunks)

    # Verify non-trivial overlap between chunk 0 tail and chunk 1 start
    tail_words = chunks[0]["text"].split()[-20:]
    head_words = chunks[1]["text"].split()[:80]
    assert set(tail_words) & set(head_words)


def test_vector_index_build_idempotency_search_rag_and_persistence(tmp_path: Path) -> None:
    target_pdf = "04_perbup_kuningan_31_2020_aplikasi_dtw.pdf"
    tc = _make_isolated_client(tmp_path)
    try:
        st0 = tc.get("/api/v1/index/status")
        assert st0.status_code == 200
        d0 = st0.json()
        assert len(d0["documents"]) == 5
        assert all(doc["status"] == "not_indexed" for doc in d0["documents"])
        assert d0["stats"]["pdf_chunk_count"] == 0
        assert d0["stats"]["embedding_device"] == "cpu"
        assert d0["stats"]["contains_google_text"] is False

        # Build single official 8-page PDF
        b1 = tc.post(f"/api/v1/index/build/{target_pdf}")
        assert b1.status_code == 202
        job1 = _poll_index_job(tc, b1.json()["job_id"])
        assert job1["status"] == "completed"
        assert job1["results"][0]["action"] == "indexed"
        assert job1["results"][0]["page_count"] == 8
        assert job1["results"][0]["text_page_count"] == 8
        chunk_count = job1["results"][0]["chunk_count"]
        assert chunk_count >= 2

        faiss_file = tmp_path / "vector_index" / "pdf_chunks.faiss"
        assert faiss_file.is_file()
        assert faiss_file.stat().st_size > 0

        # Idempotency check: second build without force must skip unchanged SHA-256
        b2 = tc.post(f"/api/v1/index/build/{target_pdf}")
        assert b2.status_code == 202
        job2 = _poll_index_job(tc, b2.json()["job_id"])
        assert job2["status"] == "completed"
        assert job2["results"][0]["action"] == "skipped_unchanged"
        assert job2["results"][0]["chunk_count"] == chunk_count

        # Forced rebuild must re-index
        b3 = tc.post(f"/api/v1/index/build/{target_pdf}?force=true")
        assert b3.status_code == 202
        job3 = _poll_index_job(tc, b3.json()["job_id"])
        assert job3["status"] == "completed"
        assert job3["results"][0]["action"] == "indexed"

        # Allowlist & path traversal guards
        for bad in ("nonexistent.pdf", "SOURCES_MANIFEST.md", "..%2F.env", "..\\.env"):
            r_bad = tc.post(f"/api/v1/index/build/{bad}")
            assert r_bad.status_code in {400, 404, 405}
        r_bad_body = tc.post("/api/v1/index/build", json={"filenames": ["../.env"]})
        assert r_bad_body.status_code == 400
        assert r_bad_body.json()["error"]["code"] == "INVALID_PDF_FILENAME"
        r_bad_search = tc.post(
            "/api/v1/index/search",
            json={"query": "aplikasi DTW", "filename": "nonexistent.pdf"},
        )
        assert r_bad_search.status_code == 404

        # Quick vector search across modes
        for rmode in ("hybrid", "dense", "bm25"):
            s_resp = tc.post(
                "/api/v1/index/search",
                json={
                    "query": "pengembangan pariwisata melalui aplikasi DTW elektronik",
                    "top_k": 3,
                    "filename": target_pdf,
                    "retrieval_mode": rmode,
                },
            )
            assert s_resp.status_code == 200
            s_data = s_resp.json()
            assert s_data["total_hits"] >= 1
            top_hit = s_data["hits"][0]
            assert top_hit["doc_id"].startswith("PDF_DTW_P")
            assert top_hit["page_start"] >= 1
            assert top_hit["page_label"].startswith("Hal. ")
            assert top_hit["pdf_filename"] == target_pdf

        # Inspect stored chunks endpoint
        ch_resp = tc.get(f"/api/v1/index/documents/{target_pdf}/chunks?limit=10")
        assert ch_resp.status_code == 200
        assert ch_resp.json()["total"] == chunk_count

        # Integrated RAG strict_retrieval must surface PDF chunks with page citations & VERIFIED status
        rag_resp = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "Bagaimana ketentuan pengembangan pariwisata melalui aplikasi DTW di Kabupaten Kuningan?",
                "mode": "strict_retrieval",
                "retrieval_mode": "hybrid",
                "top_k": 5,
            },
        )
        assert rag_resp.status_code == 200
        rag_data = rag_resp.json()
        rag_hits = rag_data["retrieval"]["retrieved_hits"]
        pdf_hits = [h for h in rag_hits if h.get("source_origin") == "pdf_chunk"]
        assert len(pdf_hits) >= 1
        assert pdf_hits[0]["doc_id"].startswith("PDF_DTW_P")
        assert rag_data["verification"]["verification_status"] == "VERIFIED"

        # Verifier explicit check with PDF chunk citation + page label and fake PDF ID rejection
        v_ok = verify_response(
            f"Pengaturan aplikasi DTW tercantum pada peraturan [{pdf_hits[0]['doc_id']}, {pdf_hits[0]['page_label']}].",
            rag_hits,
        )
        assert v_ok["verification_status"] == "VERIFIED"
        assert pdf_hits[0]["doc_id"] in v_ok["valid_citations"]

        v_bad = verify_response(
            "Aturan ini merujuk pada [PDF_FAKE_P99_C01].",
            rag_hits,
            fallback_summary="Ringkasan aman.",
        )
        assert v_bad["verification_status"] == "UNVERIFIED_FALLBACK"
        assert "PDF_FAKE_P99_C01" in v_bad["hallucinated_citations"]
    finally:
        tc.__exit__(None, None, None)

    # Restart simulation: new FastAPI app on same DB & vector_index_dir loads FAISS immediately
    tc_restarted = _make_isolated_client(tmp_path)
    try:
        h_resp = tc_restarted.get("/api/v1/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["rag_index"]["pdf_chunk_count"] == chunk_count
        assert h_data["rag_index"]["pdf_indexed_files"] == 1
        assert h_data["rag_index"]["total_documents"] == 32 + chunk_count
        assert h_data["rag_index"]["embedding_device"] == "cpu"

        s_after = tc_restarted.post(
            "/api/v1/index/search",
            json={"query": "aplikasi DTW", "top_k": 2, "retrieval_mode": "dense"},
        )
        assert s_after.status_code == 200
        assert s_after.json()["total_hits"] >= 1
    finally:
        tc_restarted.__exit__(None, None, None)
