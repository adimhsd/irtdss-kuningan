"""Tests for Dual-Mode RAG retrieval, Post-Generation Verifier, SSE streaming, and GPU busy guard."""

from __future__ import annotations

import json

from app.services.verifier import verify_response


def test_strict_retrieval_cibingbin_all_modes(client) -> None:
    for rmode in ("hybrid", "bm25", "dense", "hybrid_rerank"):
        resp = client.post(
            "/api/v1/rag/query",
            json={
                "question": "Mengapa Cibingbin perlu menjadi prioritas pemerataan pengembangan wisata?",
                "destination_id": "KEC_CIBINGBIN",
                "mode": "strict_retrieval",
                "retrieval_mode": rmode,
                "top_k": 5,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        hits = data["retrieval"]["retrieved_hits"]
        hit_ids = {h["doc_id"] for h in hits}
        assert "RTRW_011" in hit_ids
        assert data["verification"]["verification_status"] == "VERIFIED"
        rtrw_11 = next(h for h in hits if h["doc_id"] == "RTRW_011")
        assert rtrw_11["pdf_filename"] == "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf"
        assert rtrw_11["pdf_url"].endswith(rtrw_11["pdf_filename"])


def test_verifier_statuses() -> None:
    hits = [
        {
            "doc_id": "RTRW_011",
            "document_ref": "Perda 26/2011",
            "article_section": "Pasal 48 & 52",
            "year": "2011",
            "text": "KSK Cibingbin ditetapkan sebagai pusat pertumbuhan wilayah timur dengan Air Panas Ciangir.",
        }
    ]
    prof = {"marcos_rank": 21, "marcos_score": 0.259939, "nearest_health_km": 17.766}

    v_ok = verify_response(
        "Cibingbin peringkat #21 dengan jarak faskes 17.77 km ditetapkan sebagai KSK timur [RTRW_011] [PROFIL_SPASIAL_MCDM].",
        hits,
        destination_profile=prof,
    )
    assert v_ok["verification_status"] == "VERIFIED"
    assert v_ok["hallucinated_citations"] == []

    v_warn = verify_response(
        "Cibingbin memiliki potensi wisata Air Panas Ciangir namun belum menulis sitasi kurung siku.",
        hits,
        destination_profile=prof,
    )
    assert v_warn["verification_status"] == "PARTIAL_WARNING"

    v_bad = verify_response(
        "Menurut dokumen [FAKE_999], Cibingbin peringkat #21.",
        hits,
        destination_profile=prof,
        fallback_summary="Ringkasan aman [RTRW_011].",
    )
    assert v_bad["verification_status"] == "UNVERIFIED_FALLBACK"
    assert "FAKE_999" in v_bad["hallucinated_citations"]
    assert v_bad["fallback_summary"] == "Ringkasan aman [RTRW_011]."


def test_rag_stream_mocked_ollama_and_409_lock(client, monkeypatch) -> None:
    app = client.app
    ollama_mgr = app.state.ollama_manager

    async def fake_status():
        return {
            "reachable": True,
            "base_url": "http://127.0.0.1:11434",
            "available_models": ["llama3.2:3b"],
            "model_details": {},
            "loaded_models": [],
        }

    async def fake_stream_unlocked(*, model: str, messages, num_predict: int = 350):
        yield ("token", "Cibingbin (#21, jarak kesehatan 17.77 km) adalah KSK Timur ")
        yield ("token", "berdasarkan [RTRW_011] dan [PROFIL_SPASIAL_MCDM].")
        yield (
            "telemetry",
            {
                "model": model,
                "ttft_ms": 120.0,
                "gen_wall_ms": 450.0,
                "tokens_per_sec": 35.0,
                "prompt_eval_count": 300,
                "eval_count": 20,
                "peak_vram_mib": 4400.0,
            },
        )

    monkeypatch.setattr(ollama_mgr, "get_status", fake_status)
    monkeypatch.setattr(ollama_mgr, "stream_chat_unlocked", fake_stream_unlocked)

    resp = client.post(
        "/api/v1/rag/query/stream",
        json={
            "question": "Mengapa Cibingbin perlu diprioritaskan?",
            "destination_id": "KEC_CIBINGBIN",
            "mode": "slm_synthesis",
            "model": "llama3.2:3b",
            "retrieval_mode": "hybrid",
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    body = resp.text
    assert "event: retrieval" in body
    assert "event: token" in body
    assert "event: verification" in body
    assert "event: done" in body
    assert '"verification_status": "VERIFIED"' in body

    # Simulate GPU lock already held -> 409 Conflict
    monkeypatch.setattr(ollama_mgr, "is_busy", lambda: True)
    busy_resp = client.post(
        "/api/v1/rag/query",
        json={
            "question": "Mengapa Cibingbin perlu diprioritaskan?",
            "destination_id": "KEC_CIBINGBIN",
            "mode": "slm_synthesis",
            "model": "llama3.2:3b",
        },
    )
    assert busy_resp.status_code == 409
    assert busy_resp.json()["error"]["code"] == "VRAM_BUSY"
