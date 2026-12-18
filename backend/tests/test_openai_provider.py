"""Offline mock tests for OpenAI (ChatGPT API) provider, SSE streaming, privacy guard, fallback, and benchmark lab."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import AppSettings, GMAPS_TOOLKIT_ROOT, PROJECT_ROOT, resolve_llm_provider
from app.main import create_app
from app.services.openai_client import OpenAIClient
from app.services.rag_service import FEW_SHOT_ASSISTANT, SYS_PROMPT_IRTDSS, SYS_PROMPT_IRTDSS_OPENAI


DUMMY_TEST_KEY = "sk-test-mock-key-never-use-real-99999"
DUMMY_ADMIN_TOKEN = "test-admin-token-openai"


def _make_sse_bytes(chunks: list[str], usage: dict[str, int] | None = None) -> bytes:
    lines: list[str] = []
    for text in chunks:
        payload = {"id": "chatcmpl-mock", "choices": [{"index": 0, "delta": {"content": text}}]}
        lines.append(f"data: {json.dumps(payload)}\n\n")
    if usage is not None:
        lines.append(f"data: {json.dumps({'id': 'chatcmpl-mock', 'choices': [], 'usage': usage})}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _build_mock_app(
    tmp_path: Path,
    *,
    llm_provider: str = "openai",
    api_key: str = DUMMY_TEST_KEY,
    transport: httpx.AsyncBaseTransport | None = None,
) -> TestClient:
    db_path = tmp_path / "openai_test.db"
    settings = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=db_path,
        ollama_base_url="http://127.0.0.1:11434",
        llm_provider=llm_provider,
        openai_api_key=api_key,
        openai_model="gpt-4o-mini",
        openai_base_url="https://api.openai.com/v1",
        openai_timeout_s=15.0,
        admin_token=DUMMY_ADMIN_TOKEN,
        public_demo_mode=False,
        rate_limit_enabled=False,
    )
    app = create_app(settings=settings)
    tc = TestClient(app, headers={"X-Admin-Token": DUMMY_ADMIN_TOKEN})
    tc.__enter__()
    if transport is not None:
        mock_client = OpenAIClient(
            api_key=api_key,
            base_url="https://api.openai.com/v1",
            default_model="gpt-4o-mini",
            timeout_s=15.0,
            transport=transport,
        )
        app.state.openai_client = mock_client
        app.state.benchmark_runner.openai_client = mock_client
    return tc


def test_provider_resolution_and_secret_non_exposure(tmp_path: Path) -> None:
    assert resolve_llm_provider("openai", "") == "ollama"
    assert resolve_llm_provider("", "") == "ollama"
    assert resolve_llm_provider("ollama", DUMMY_TEST_KEY) == "ollama"
    assert resolve_llm_provider("openai", DUMMY_TEST_KEY) == "openai"

    # Unconfigured OpenAI -> /health and /rag/models report disabled status cleanly
    tc_empty = _build_mock_app(tmp_path / "empty", llm_provider="openai", api_key="")
    try:
        h = tc_empty.get("/api/v1/health").json()
        assert h["llm_provider"] == "ollama"
        assert h["openai_configured"] is False
        assert "openai_api_key" not in json.dumps(h).lower()

        m = tc_empty.get("/api/v1/rag/models").json()
        assert m["openai_configured"] is False
        assert m["openai_disabled_reason"]
        oai_provider = next(p for p in m["providers"] if p["id"] == "openai")
        assert oai_provider["available"] is False

        r_503 = tc_empty.post(
            "/api/v1/rag/query",
            json={
                "question": "Mengapa Cibingbin diprioritaskan?",
                "destination_id": "KEC_CIBINGBIN",
                "mode": "slm_synthesis",
                "provider": "openai",
                "model": "gpt-4o-mini",
            },
        )
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "OPENAI_NOT_CONFIGURED"
    finally:
        tc_empty.__exit__(None, None, None)

    # Configured OpenAI -> key must never leak in repr or API JSON
    tc_set = _build_mock_app(tmp_path / "set", llm_provider="openai", api_key=DUMMY_TEST_KEY)
    try:
        assert DUMMY_TEST_KEY not in repr(tc_set.app.state.settings)
        assert DUMMY_TEST_KEY not in repr(tc_set.app.state.openai_client)

        h = tc_set.get("/api/v1/health").json()
        assert h["llm_provider"] == "openai"
        assert h["openai_configured"] is True
        assert DUMMY_TEST_KEY not in json.dumps(h)

        m = tc_set.get("/api/v1/rag/models").json()
        assert m["active_provider"] == "openai"
        assert m["openai_configured"] is True
        assert DUMMY_TEST_KEY not in json.dumps(m)
    finally:
        tc_set.__exit__(None, None, None)


def test_openai_stream_privacy_and_ollama_independence(tmp_path: Path, monkeypatch) -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {DUMMY_TEST_KEY}"
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        sse = _make_sse_bytes(
            [
                "Cibingbin ditetapkan sebagai KSK pusat pertumbuhan wilayah timur [RTRW_011]. ",
                "Penetapan kawasan strategis memperhatikan potensi wisata dan keterpaduan wilayah [RIPPARKAB_005].",
            ],
            usage={"prompt_tokens": 210, "completion_tokens": 28, "total_tokens": 238},
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    tc = _build_mock_app(tmp_path, transport=httpx.MockTransport(handler))
    try:
        # Simulate server without GPU/Ollama: Ollama unreachable AND busy flag True
        async def dead_ollama():
            return {
                "reachable": False,
                "base_url": "http://127.0.0.1:11434",
                "available_models": [],
                "model_details": {},
                "loaded_models": [],
            }

        monkeypatch.setattr(tc.app.state.ollama_manager, "get_status", dead_ollama)
        monkeypatch.setattr(tc.app.state.ollama_manager, "is_busy", lambda: True)

        resp = tc.post(
            "/api/v1/rag/query/stream",
            json={
                "question": "Mengapa Cibingbin perlu prioritas wisata? Hubungi user@example.com atau 081234567890.",
                "destination_id": "KEC_CIBINGBIN",
                "mode": "slm_synthesis",
                "provider": "openai",
                "model": "gpt-4o-mini",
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
        assert '"peak_vram_mib": null' in body
        assert '"vram_skipped": true' in body
        assert '"total_tokens": 238' in body
        assert DUMMY_TEST_KEY not in body

        # Privacy check on outbound OpenAI request
        assert len(captured_payloads) == 1
        sent_text = json.dumps(captured_payloads[0], ensure_ascii=False)
        assert "user@example.com" not in sent_text
        assert "081234567890" not in sent_text
        assert "[EMAIL]" in sent_text
        assert "[PHONE]" in sent_text
        assert "zone_google" not in sent_text
        assert "PROFIL_SPASIAL_MCDM" not in sent_text
        assert "RTRW_011" in sent_text

        # Verify SQLite persistence includes provider and tokens
        conn = sqlite3.connect(str(tc.app.state.settings.db_path))
        row = conn.execute(
            "SELECT provider, model_name, prompt_tokens, completion_tokens, total_tokens, peak_vram_mib "
            "FROM rag_chat_logs ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        conn.close()
        assert row == ("openai", "gpt-4o-mini", 210, 28, 238, None)
    finally:
        tc.__exit__(None, None, None)


def test_openai_errors_fallback_to_strict_retrieval(tmp_path: Path) -> None:
    def run_case(sub_name: str, handler):
        tc = _build_mock_app(tmp_path / sub_name, transport=httpx.MockTransport(handler))
        try:
            r_json = tc.post(
                "/api/v1/rag/query",
                json={
                    "question": "Mengapa Cibingbin perlu prioritas pemerataan wisata?",
                    "destination_id": "KEC_CIBINGBIN",
                    "mode": "slm_synthesis",
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                },
            )
            assert r_json.status_code == 200
            d = r_json.json()
            assert d["fallback_used"] is True
            assert d["mode"] == "strict_retrieval"
            assert d["provider"] == "strict_fallback"
            assert d["verification"]["verification_status"] == "VERIFIED"
            assert "RTRW_011" in d["answer"]
            assert DUMMY_TEST_KEY not in json.dumps(d)

            r_sse = tc.post(
                "/api/v1/rag/query/stream",
                json={
                    "question": "Mengapa Cibingbin perlu prioritas pemerataan wisata?",
                    "destination_id": "KEC_CIBINGBIN",
                    "mode": "slm_synthesis",
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                },
            )
            assert r_sse.status_code == 200
            sse_txt = r_sse.text
            assert "event: error" in sse_txt
            assert '"fallback_mode": "strict_retrieval"' in sse_txt
            assert "event: token" in sse_txt
            assert "event: verification" in sse_txt
            assert '"verification_status": "VERIFIED"' in sse_txt
            assert DUMMY_TEST_KEY not in sse_txt
            return d["fallback_reason"], d["warning"]
        finally:
            tc.__exit__(None, None, None)

    code_401, msg_401 = run_case(
        "err401",
        lambda _req: httpx.Response(401, json={"error": {"message": "Invalid key"}}),
    )
    assert code_401 == "OPENAI_AUTH_ERROR"
    assert "OPENAI_API_KEY" in msg_401

    code_429, msg_429 = run_case(
        "err429",
        lambda _req: httpx.Response(429, json={"error": {"message": "Rate limit"}}),
    )
    assert code_429 == "OPENAI_RATE_LIMIT"
    assert "429" in msg_429

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    code_to, msg_to = run_case("err_timeout", timeout_handler)
    assert code_to == "OPENAI_TIMEOUT"
    assert "Strict Retrieval" in msg_to


def test_openai_benchmark_runner_and_prompt_rules(tmp_path: Path, monkeypatch) -> None:
    assert "[CONTOH_001]" in FEW_SHOT_ASSISTANT
    assert "\u2014" not in SYS_PROMPT_IRTDSS
    assert "\u2014" not in SYS_PROMPT_IRTDSS_OPENAI
    assert "PROFIL_SPASIAL_MCDM" not in SYS_PROMPT_IRTDSS_OPENAI

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        # Pick the first cited doc id from the retrieved context dynamically
        marker = "Kutipan 1 ["
        doc_id = "RTRW_011"
        if marker in user_msg:
            doc_id = user_msg.split(marker, 1)[1].split("]", 1)[0]
        sse = _make_sse_bytes(
            [f"Kebijakan pariwisata Kuningan menegaskan prioritas ini [{doc_id}]."],
            usage={"prompt_tokens": 150, "completion_tokens": 15, "total_tokens": 165},
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    tc = _build_mock_app(tmp_path, transport=httpx.MockTransport(handler))
    try:
        # Ensure benchmark works for OpenAI even if Ollama is completely offline
        async def dead_ollama():
            return {
                "reachable": False,
                "base_url": "http://127.0.0.1:11434",
                "available_models": [],
                "model_details": {},
                "loaded_models": [],
            }

        monkeypatch.setattr(tc.app.state.ollama_manager, "get_status", dead_ollama)

        start = tc.post(
            "/api/v1/benchmark/runs",
            json={
                "run_name": "Mock OpenAI Eval",
                "models": ["gpt-4o-mini"],
                "retrieval_modes": ["hybrid"],
                "smoke_limit": 2,
            },
        )
        assert start.status_code == 202
        run_id = start.json()["run_id"]
        assert start.json()["total_items"] == 2

        detail = None
        for _ in range(30):
            r = tc.get(f"/api/v1/benchmark/runs/{run_id}")
            assert r.status_code == 200
            detail = r.json()
            if detail["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)

        assert detail is not None
        assert detail["status"] == "completed"
        assert detail["recommended_model"] == "gpt-4o-mini"
        row = detail["summary"]["leaderboard"][0]
        assert row["provider"] == "openai"
        assert row["model"] == "gpt-4o-mini"
        assert row["max_peak_vram_mib"] is None
        assert row["total_tokens"] == 330
        assert row["bracket_adherence"] == 100.0
    finally:
        tc.__exit__(None, None, None)
