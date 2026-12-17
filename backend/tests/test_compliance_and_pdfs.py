"""Tests for health, Google ToS / OSM ODbL compliance audit, and PDF allowlist."""

from __future__ import annotations

from gmaps_research.compliance import assert_no_forbidden_google_fields


def test_health_cpu_rag_and_toolkit(client) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["gmaps_toolkit_loaded"] is True
    assert data["rag_index"]["total_documents"] == 32
    assert data["rag_index"]["embedding_device"] == "cpu"
    assert data["rag_index"]["contains_google_text"] is False
    assert data["rag_index"]["dense_backend"] == "native_faiss_sentence_transformers"


def test_compliance_audit_passes_cleanly(client) -> None:
    resp = client.get("/api/v1/compliance/audit")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "PASS"
    assert data["violations"] == []
    tracker = data["place_id_refresh_tracker"]
    assert tracker["total_place_ids"] == 2945
    assert tracker["expired_count"] == 0


def test_pdf_allowlist_and_traversal_blocking(client) -> None:
    list_resp = client.get("/api/v1/policies/pdfs")
    assert list_resp.status_code == 200
    pdfs = list_resp.json()["pdfs"]
    assert len(pdfs) == 5
    assert all(item["exists"] for item in pdfs)

    valid_pdf = "02_perda_kuningan_26_2011_rtrw_2011_2031.pdf"
    r_ok = client.get(f"/api/v1/policies/pdfs/{valid_pdf}")
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "application/pdf"
    assert r_ok.content[:4] == b"%PDF"

    # Reject non-allowlist files and traversal patterns
    for bad in ("SOURCES_MANIFEST.md", "nonexistent.pdf", "..%2F.env", "..\\.env"):
        r_bad = client.get(f"/api/v1/policies/pdfs/{bad}")
        assert r_bad.status_code in {400, 404}


def test_no_forbidden_google_fields_in_public_endpoints(client) -> None:
    for endpoint in ("/api/v1/gis/kecamatan", "/api/v1/mcdm/rankings", "/api/v1/recommendations"):
        resp = client.get(endpoint)
        assert resp.status_code == 200
        assert_no_forbidden_google_fields(resp.json(), context=endpoint)
