"""Tests for public demo security hardening: admin token lock, strict default mode, rate limits, and in-memory What-If."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import AppSettings, GMAPS_TOOLKIT_ROOT, PROJECT_ROOT
from app.main import create_app
from app.services.openai_client import OpenAIClient
from app.services.security import SlidingWindowRateLimiter

TEST_ADMIN = "admin-secret-token-for-public-test-999"
DUMMY_OPENAI = "sk-test-public-rate-limit-key-000"


def _make_sse(chunks: list[str], usage: dict[str, int] | None = None) -> bytes:
    lines: list[str] = []
    for txt in chunks:
        lines.append(
            f"data: {json.dumps({'id': 'cmpl-sec', 'choices': [{'index': 0, 'delta': {'content': txt}}]})}\n\n"
        )
    if usage is not None:
        lines.append(f"data: {json.dumps({'id': 'cmpl-sec', 'choices': [], 'usage': usage})}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _build_public_app(
    tmp_path: Path,
    *,
    admin_token: str = TEST_ADMIN,
    public_demo_mode: bool = True,
    enable_openai_synthesis: bool | None = None,
    enable_ollama_synthesis: bool | None = None,
    openai_api_key: str = "",
    rate_limit_enabled: bool = True,
    rate_limit_window_seconds: int = 60,
    rate_limit_heavy_per_min: int = 15,
    rate_limit_llm_per_min: int = 6,
) -> TestClient:
    settings = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "public_sec.db",
        vector_index_dir=tmp_path / "vidx",
        ollama_base_url="http://127.0.0.1:11434",
        llm_provider="openai" if openai_api_key else "ollama",
        openai_api_key=openai_api_key,
        admin_token=admin_token,
        public_demo_mode=public_demo_mode,
        default_rag_mode="strict_retrieval",
        enable_openai_synthesis=enable_openai_synthesis,
        enable_ollama_synthesis=enable_ollama_synthesis,
        rate_limit_enabled=rate_limit_enabled,
        rate_limit_window_seconds=rate_limit_window_seconds,
        rate_limit_heavy_per_min=rate_limit_heavy_per_min,
        rate_limit_llm_per_min=rate_limit_llm_per_min,
        trust_proxy_headers=True,
    )
    app = create_app(settings=settings)
    tc = TestClient(app)
    tc.__enter__()
    return tc


def test_admin_endpoints_require_valid_x_admin_token(tmp_path: Path, monkeypatch) -> None:
    tc = _build_public_app(tmp_path / "with_tok", admin_token=TEST_ADMIN, rate_limit_enabled=False)
    try:
        assert TEST_ADMIN not in repr(tc.app.state.settings)
        h_resp = tc.get("/api/v1/health")
        assert h_resp.status_code == 200
        h_json = h_resp.json()
        assert h_json["admin_auth_configured"] is True
        assert TEST_ADMIN not in json.dumps(h_json)

        async def fake_start_build_job(*, filenames=None, force=False):
            return {
                "job_id": "JOB_TEST_OK",
                "status": "completed",
                "force": force,
                "target_files": filenames or [],
            }

        monkeypatch.setattr(tc.app.state.vector_index_service, "start_build_job", fake_start_build_job)

        target_pdf = "04_perbup_kuningan_31_2020_aplikasi_dtw.pdf"
        scenario_payload = {
            "name": "Skenario Admin Terproteksi",
            "description": "Tes penguncian admin",
            "alpha": 0.5,
            "overrides": [
                {"destination_id": "KEC_CIBINGBIN", "criteria": {"nearest_health_km": 5.0}}
            ],
        }
        snapshot_payload = {
            "label": "Snapshot Admin",
            "period_tag": "2027-Q1",
            "alpha": 0.5,
            "notes": "Uji kunci admin",
            "include_kunreview": True,
        }
        kunreview_payload = {
            "destination_id": "KEC_CIBINGBIN",
            "rating_1_5": 5,
            "review_text": "Pemandian Air Panas Ciangir sangat bersih dan nyaman.",
            "visit_date": "2026-12-17",
            "aspect_labels": "kebersihan",
            "consent_confirmed": True,
        }

        locked_calls = [
            ("POST", "/api/vector-index/rebuild", None),
            ("POST", "/api/v1/vector-index/rebuild", None),
            ("POST", "/api/v1/index/build", {"force": False}),
            ("POST", f"/api/v1/index/build/{target_pdf}", None),
            ("GET", "/api/v1/benchmark/queries", None),
            ("GET", "/api/v1/benchmark/runs", None),
            ("POST", "/api/v1/benchmark/runs", {"run_name": "Test", "models": ["llama3.2:3b"], "retrieval_modes": ["hybrid"], "smoke_limit": 1}),
            ("POST", "/api/v1/mcdm/scenarios", scenario_payload),
            ("DELETE", "/api/v1/mcdm/scenarios/SCN_NONEXISTENT", None),
            ("POST", "/api/v1/monitoring/snapshots", snapshot_payload),
            ("POST", "/api/v1/kunreview/submissions", kunreview_payload),
        ]

        # 1. No token -> 403
        for method, path, body in locked_calls:
            r = tc.request(method, path, json=body)
            assert r.status_code == 403, f"Expected 403 without token for {method} {path}, got {r.status_code}"
            assert r.json()["error"]["code"] == "ADMIN_FORBIDDEN"

        # 2. Wrong token -> 403
        wrong_hdr = {"X-Admin-Token": "wrong-token"}
        for method, path, body in locked_calls:
            r = tc.request(method, path, json=body, headers=wrong_hdr)
            assert r.status_code == 403, f"Expected 403 with wrong token for {method} {path}, got {r.status_code}"
            assert r.json()["error"]["code"] == "ADMIN_FORBIDDEN"

        # 3. Valid token -> passes auth gate and performs action
        ok_hdr = {"X-Admin-Token": TEST_ADMIN}
        assert tc.post("/api/vector-index/rebuild", headers=ok_hdr).status_code == 202
        assert tc.post("/api/v1/vector-index/rebuild", headers=ok_hdr).status_code == 202
        assert tc.post("/api/v1/index/build", json={"force": False}, headers=ok_hdr).status_code == 202
        assert tc.post(f"/api/v1/index/build/{target_pdf}", headers=ok_hdr).status_code == 202

        bq = tc.get("/api/v1/benchmark/queries", headers=ok_hdr)
        assert bq.status_code == 200
        assert bq.json()["total"] == 28
        assert tc.get("/api/v1/benchmark/runs", headers=ok_hdr).status_code == 200

        sc_create = tc.post("/api/v1/mcdm/scenarios", json=scenario_payload, headers=ok_hdr)
        assert sc_create.status_code == 201
        sid = sc_create.json()["scenario_id"]
        assert tc.delete(f"/api/v1/mcdm/scenarios/{sid}", headers=ok_hdr).status_code == 200

        snap_create = tc.post("/api/v1/monitoring/snapshots", json=snapshot_payload, headers=ok_hdr)
        assert snap_create.status_code == 201

        kr_create = tc.post("/api/v1/kunreview/submissions", json=kunreview_payload, headers=ok_hdr)
        assert kr_create.status_code == 201
    finally:
        tc.__exit__(None, None, None)

    # 4. Empty ADMIN_TOKEN -> locked even if header is sent
    tc_empty = _build_public_app(tmp_path / "empty_tok", admin_token="", rate_limit_enabled=False)
    try:
        r_empty = tc_empty.post("/api/vector-index/rebuild", headers={"X-Admin-Token": "anything"})
        assert r_empty.status_code == 403
        assert r_empty.json()["error"]["code"] == "ADMIN_TOKEN_NOT_CONFIGURED"
    finally:
        tc_empty.__exit__(None, None, None)


def test_public_demo_mode_defaults_strict_disables_llm_and_keeps_whatif_in_memory(tmp_path: Path) -> None:
    tc = _build_public_app(
        tmp_path,
        admin_token=TEST_ADMIN,
        public_demo_mode=True,
        openai_api_key=DUMMY_OPENAI,
        rate_limit_enabled=False,
    )
    try:
        # Health & models report strict default and LLM disabled
        h = tc.get("/api/v1/health").json()
        assert h["public_demo_mode"] is True
        assert h["default_rag_mode"] == "strict_retrieval"
        assert h["llm_controls"] == {
            "synthesis_enabled": False,
            "openai_enabled": False,
            "ollama_enabled": False,
        }

        # OpenAPI /docs disabled in public demo mode
        assert tc.get("/docs").status_code == 404
        assert tc.get("/openapi.json").status_code == 404

        m = tc.get("/api/v1/rag/models").json()
        assert m["public_demo_mode"] is True
        assert m["default_rag_mode"] == "strict_retrieval"
        assert m["llm_synthesis_enabled"] is False
        assert all(not p["available"] for p in m["providers"])

        # Strict Retrieval works publicly without admin token and writes 0 rows to rag_chat_logs
        r_strict = tc.post(
            "/api/v1/rag/query",
            json={
                "question": "Mengapa Cibingbin perlu menjadi prioritas pemerataan pengembangan wisata?",
                "destination_id": "KEC_CIBINGBIN",
                "mode": "strict_retrieval",
                "retrieval_mode": "hybrid_rerank",
                "top_k": 5,
            },
        )
        assert r_strict.status_code == 200
        d_strict = r_strict.json()
        assert d_strict["provider"] == "strict_retrieval"
        assert d_strict["verification"]["verification_status"] == "VERIFIED"

        # slm_synthesis rejected cleanly with 403 in default public demo mode
        for prov in ("ollama", "openai"):
            r_llm = tc.post(
                "/api/v1/rag/query",
                json={
                    "question": "Mengapa Cibingbin perlu prioritas?",
                    "mode": "slm_synthesis",
                    "provider": prov,
                },
            )
            assert r_llm.status_code == 403
            assert r_llm.json()["error"]["code"] == "LLM_MODE_DISABLED"

            r_stream = tc.post(
                "/api/v1/rag/query/stream",
                json={
                    "question": "Mengapa Cibingbin perlu prioritas?",
                    "mode": "slm_synthesis",
                    "provider": prov,
                },
            )
            assert r_stream.status_code == 403
            assert r_stream.json()["error"]["code"] == "LLM_MODE_DISABLED"

        # What-If simulator remains public & purely in-memory
        r_sim = tc.post(
            "/api/v1/mcdm/simulate",
            json={
                "alpha": 0.5,
                "overrides": [
                    {
                        "destination_id": "KEC_CIBINGBIN",
                        "criteria": {
                            "nearest_health_km": 5.0,
                            "accommodation_3km": 5,
                            "transport_access_3km": 2,
                        },
                    }
                ],
            },
        )
        assert r_sim.status_code == 200
        assert r_sim.json()["changed_destinations"][0]["delta"]["marcos_rank_change"] > 0

        # Vector index search remains public read-only
        r_idx = tc.post(
            "/api/v1/index/search",
            json={"query": "KSK Cibingbin", "include_policy_corpus": True},
        )
        assert r_idx.status_code == 200

        # Confirm zero DB writes to rag_chat_logs and simulation_scenarios during public demo traffic
        conn = sqlite3.connect(str(tc.app.state.settings.db_path))
        chat_cnt = conn.execute("SELECT COUNT(*) FROM rag_chat_logs").fetchone()[0]
        scn_cnt = conn.execute("SELECT COUNT(*) FROM simulation_scenarios").fetchone()[0]
        conn.close()
        assert chat_cnt == 0
        assert scn_cnt == 0
    finally:
        tc.__exit__(None, None, None)


def test_rate_limiter_sliding_window_and_per_ip_throttling(tmp_path: Path) -> None:
    # 1. Unit test sliding window clock expiration
    now = [100.0]
    limiter = SlidingWindowRateLimiter(clock=lambda: now[0])
    assert limiter.check("heavy_api", "203.0.113.10", limit=2, window_seconds=60).allowed is True
    assert limiter.check("heavy_api", "203.0.113.10", limit=2, window_seconds=60).allowed is True
    denied = limiter.check("heavy_api", "203.0.113.10", limit=2, window_seconds=60)
    assert denied.allowed is False
    assert denied.retry_after_seconds == 60
    assert limiter.check("heavy_api", "203.0.113.99", limit=2, window_seconds=60).allowed is True

    now[0] = 161.0
    assert limiter.check("heavy_api", "203.0.113.10", limit=2, window_seconds=60).allowed is True

    # 2. Integration test on heavy public endpoints (/mcdm/simulate & /rag/query) -> 429 + Retry-After
    tc = _build_public_app(
        tmp_path / "rl_heavy",
        public_demo_mode=True,
        rate_limit_enabled=True,
        rate_limit_window_seconds=60,
        rate_limit_heavy_per_min=3,
        rate_limit_llm_per_min=2,
    )
    try:
        ip_a = {"X-Real-IP": "198.51.100.10"}
        ip_b = {"X-Real-IP": "198.51.100.20"}
        sim_body = {
            "alpha": 0.5,
            "overrides": [{"destination_id": "KEC_CIBINGBIN", "criteria": {"nearest_health_km": 5.0}}],
        }
        for _ in range(2):
            assert tc.post("/api/v1/mcdm/simulate", json=sim_body, headers=ip_a).status_code == 200
        assert (
            tc.post(
                "/api/v1/rag/query",
                json={"question": "Kecamatan mana yang paling sedikit potensi wisatanya?", "mode": "strict_retrieval"},
                headers=ip_a,
            ).status_code
            == 200
        )

        # 4th heavy call from IP A must trigger 429
        r_429 = tc.post("/api/v1/mcdm/simulate", json=sim_body, headers=ip_a)
        assert r_429.status_code == 429
        assert r_429.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert int(r_429.headers["Retry-After"]) >= 1
        assert r_429.headers["X-RateLimit-Limit"] == "3"
        assert r_429.headers["X-RateLimit-Remaining"] == "0"

        # Different client IP B is unaffected and succeeds
        assert tc.post("/api/v1/mcdm/simulate", json=sim_body, headers=ip_b).status_code == 200
    finally:
        tc.__exit__(None, None, None)

    # 3. OpenAI enabled explicitly via env flag still obeys strict per-IP LLM rate limit
    def oai_handler(_req: httpx.Request) -> httpx.Response:
        sse = _make_sse(
            ["Cibingbin adalah KSK prioritas wilayah timur [RTRW_011]."],
            usage={"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112},
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    tc_llm = _build_public_app(
        tmp_path / "rl_llm",
        public_demo_mode=True,
        enable_openai_synthesis=True,
        enable_ollama_synthesis=False,
        openai_api_key=DUMMY_OPENAI,
        rate_limit_enabled=True,
        rate_limit_window_seconds=60,
        rate_limit_heavy_per_min=10,
        rate_limit_llm_per_min=2,
    )
    try:
        tc_llm.app.state.openai_client = OpenAIClient(
            api_key=DUMMY_OPENAI,
            base_url="https://api.openai.com/v1",
            default_model="gpt-4o-mini",
            transport=httpx.MockTransport(oai_handler),
        )
        ip_c = {"X-Real-IP": "198.51.100.30"}
        req_payload = {
            "question": "Mengapa Cibingbin diprioritaskan?",
            "destination_id": "KEC_CIBINGBIN",
            "mode": "slm_synthesis",
            "provider": "openai",
            "model": "gpt-4o-mini",
        }
        assert tc_llm.post("/api/v1/rag/query", json=req_payload, headers=ip_c).status_code == 200
        assert tc_llm.post("/api/v1/rag/query", json=req_payload, headers=ip_c).status_code == 200
        r_llm_429 = tc_llm.post("/api/v1/rag/query", json=req_payload, headers=ip_c)
        assert r_llm_429.status_code == 429
        assert r_llm_429.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    finally:
        tc_llm.__exit__(None, None, None)


def test_spa_routes_serve_index_html_without_breaking_api_and_security(tmp_path: Path) -> None:
    proj_root = tmp_path / "spa_proj"
    dist_dir = proj_root / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body><div id=\"root\"></div></body></html>",
        encoding="utf-8",
    )
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    settings = AppSettings(
        project_root=proj_root,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "spa_sec.db",
        vector_index_dir=tmp_path / "spa_vidx",
        ollama_base_url="http://127.0.0.1:11434",
        admin_token=TEST_ADMIN,
        public_demo_mode=True,
        default_rag_mode="strict_retrieval",
        rate_limit_enabled=False,
    )
    app = create_app(settings=settings)
    with TestClient(app) as tc:
        for path in ("/", "/?lang=en", "/?tab=rag", "/dashboard", "/dashboard?tab=mcdm"):
            r = tc.get(path)
            assert r.status_code == 200, f"Expected 200 for SPA route {path}, got {r.status_code}"
            assert "text/html" in r.headers.get("content-type", "")
            assert '<div id="root"></div>' in r.text

        r_asset = tc.get("/assets/app.js")
        assert r_asset.status_code == 200
        assert "console.log('ok');" in r_asset.text

        r_health = tc.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["public_demo_mode"] is True

        r_missing_api = tc.get("/api/v1/does-not-exist")
        assert r_missing_api.status_code == 404
        assert r_missing_api.json()["error"]["code"] == "NOT_FOUND"

        assert tc.get("/docs").status_code == 404
        assert tc.post("/api/vector-index/rebuild").status_code == 403
        assert tc.get("/api/v1/benchmark/runs").status_code == 403

    real_index = PROJECT_ROOT / "frontend" / "dist" / "index.html"
    if real_index.is_file():
        tc_real = _build_public_app(tmp_path / "real_spa", admin_token=TEST_ADMIN, rate_limit_enabled=False)
        try:
            for path in ("/", "/dashboard"):
                r = tc_real.get(path)
                assert r.status_code == 200
                assert "text/html" in r.headers.get("content-type", "")
                assert '<div id="root"></div>' in r.text
            assert tc_real.get("/api/v1/health").status_code == 200
            assert tc_real.post("/api/vector-index/rebuild").status_code == 403
        finally:
            tc_real.__exit__(None, None, None)
