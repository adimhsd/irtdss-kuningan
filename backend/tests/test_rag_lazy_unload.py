"""Deterministic unit tests for RAG model lazy-loading, idle auto-unload, and OpenAI-only demo defaults."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import AppSettings, GMAPS_TOOLKIT_ROOT, PROJECT_ROOT
from app.main import create_app
import app.services.rag_service as rag_service_mod


class _DummyEmbedder:
    """Fast deterministic CPU embedder producing unit vectors with realistic positive similarity."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del normalize_embeddings, convert_to_numpy, batch_size, show_progress_bar
        rows = []
        for item in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            vec[0] = 3.0
            for tok in str(item or "").lower().split():
                h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
                vec[1 + (h % (self.dim - 1))] += 0.35
            norm = float(np.linalg.norm(vec)) or 1.0
            rows.append(vec / norm)
        return np.asarray(rows, dtype=np.float32)


class _DummyReranker:
    """Fast deterministic Cross-Encoder returning scores above relevance thresholds."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> list[float]:
        del batch_size, show_progress_bar
        scores: list[float] = []
        for idx, (q, doc) in enumerate(pairs):
            q_words = set(str(q or "").lower().split())
            d_words = set(str(doc or "").lower().split())
            overlap = len(q_words & d_words)
            scores.append(2.2 + min(1.5, 0.25 * overlap) - (idx * 0.01))
        return scores


def _build_lazy_app(
    tmp_path: Path,
    *,
    lazy_load: bool = True,
    idle_minutes: float = 20.0,
) -> TestClient:
    settings = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "lazy_rag.db",
        vector_index_dir=tmp_path / "lazy_vidx",
        ollama_base_url="http://127.0.0.1:11434",
        llm_provider="openai",
        openai_api_key="",
        admin_token="lazy-test-admin-token",
        public_demo_mode=True,
        default_rag_mode="strict_retrieval",
        enable_openai_synthesis=False,
        enable_ollama_synthesis=False,
        rate_limit_enabled=False,
        rag_lazy_load_models=lazy_load,
        rag_idle_unload_minutes=idle_minutes,
    )
    app = create_app(settings=settings)
    tc = TestClient(app)
    tc.__enter__()
    return tc


def test_lazy_startup_and_non_rag_endpoints_do_not_load_models(tmp_path: Path, monkeypatch) -> None:
    counts = {"embedder": 0, "reranker": 0}

    def fake_load_embedder(_name: str) -> _DummyEmbedder:
        counts["embedder"] += 1
        return _DummyEmbedder()

    def fake_load_reranker(_name: str) -> _DummyReranker:
        counts["reranker"] += 1
        return _DummyReranker()

    monkeypatch.setattr(rag_service_mod, "_load_cpu_embedder", fake_load_embedder)
    monkeypatch.setattr(rag_service_mod, "_load_cpu_reranker", fake_load_reranker)

    tc = _build_lazy_app(tmp_path, lazy_load=True, idle_minutes=15.0)
    reaper_task = None
    try:
        assert counts == {"embedder": 0, "reranker": 0}
        rag_svc = tc.app.state.rag_service
        assert rag_svc.embedder is None
        assert rag_svc.reranker is None
        assert rag_svc.index is None

        reaper_task = tc.app.state.idle_reaper_task
        assert reaper_task is not None
        assert not reaper_task.done()

        h_resp = tc.get("/api/v1/health")
        assert h_resp.status_code == 200
        rag_meta = h_resp.json()["rag_index"]
        assert rag_meta["total_documents"] == 32
        assert rag_meta["policy_corpus_documents"] == 32
        assert rag_meta["models_loaded"] == {"embedder": False, "reranker": False}
        assert rag_meta["lazy_load_enabled"] is True
        assert rag_meta["idle_unload_minutes"] == 15.0
        assert rag_svc.index_stats()["total_documents"] == 32

        for endpoint in (
            "/api/v1/compliance/audit",
            "/api/v1/gis/kecamatan",
            "/api/v1/analytics/overview",
            "/api/v1/mcdm/rankings",
            "/api/v1/monitoring/snapshots",
            "/api/v1/index/status",
        ):
            r = tc.get(endpoint)
            assert r.status_code == 200, f"Unexpected status {r.status_code} for {endpoint}"

        assert counts == {"embedder": 0, "reranker": 0}
        assert rag_svc.models_loaded_status() == {"embedder": False, "reranker": False}
    finally:
        tc.__exit__(None, None, None)

    assert reaper_task is not None
    assert reaper_task.done()


def test_on_demand_load_idle_unload_active_guard_and_reload(tmp_path: Path, monkeypatch) -> None:
    counts = {"embedder": 0, "reranker": 0}

    def fake_load_embedder(_name: str) -> _DummyEmbedder:
        counts["embedder"] += 1
        return _DummyEmbedder()

    def fake_load_reranker(_name: str) -> _DummyReranker:
        counts["reranker"] += 1
        return _DummyReranker()

    monkeypatch.setattr(rag_service_mod, "_load_cpu_embedder", fake_load_embedder)
    monkeypatch.setattr(rag_service_mod, "_load_cpu_reranker", fake_load_reranker)

    tc = _build_lazy_app(tmp_path, lazy_load=True, idle_minutes=20.0)
    try:
        rag_svc = tc.app.state.rag_service
        assert counts == {"embedder": 0, "reranker": 0}

        # 1. First RAG query loads embedder and reranker on demand
        q_payload = {
            "question": "Mengapa Cibingbin perlu menjadi prioritas pemerataan pengembangan wisata?",
            "destination_id": "KEC_CIBINGBIN",
            "mode": "strict_retrieval",
            "retrieval_mode": "hybrid_rerank",
            "top_k": 5,
        }
        r1 = tc.post("/api/v1/rag/query", json=q_payload)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["provider"] == "strict_retrieval"
        assert d1["verification"]["verification_status"] == "VERIFIED"

        assert counts == {"embedder": 1, "reranker": 1}
        assert rag_svc.embedder is not None
        assert rag_svc.reranker is not None
        assert rag_svc.index is not None

        h1 = tc.get("/api/v1/health").json()
        assert h1["rag_index"]["models_loaded"] == {"embedder": True, "reranker": True}

        # 2. cosine_similarity_cpu uses loaded embedder without reloading
        sim1 = rag_svc.cosine_similarity_cpu("wisata alam cibingbin", "prioritas wisata cibingbin")
        assert 0.0 <= sim1 <= 1.0
        assert counts == {"embedder": 1, "reranker": 1}

        # 3. Active inference guard blocks unloading even when idle timestamp looks expired
        with rag_svc.inference_guard():
            blocked = rag_svc.unload_models_if_idle(
                idle_minutes=0.001,
                now_monotonic=time.monotonic() + 3600.0,
            )
            assert blocked["unloaded"] is False
            assert blocked["reason"] == "inference_active"
            assert rag_svc.embedder is not None

        # 4. Before idle threshold -> keeps models loaded
        assert rag_svc._last_model_activity is not None
        too_early = rag_svc.unload_models_if_idle(
            idle_minutes=20.0,
            now_monotonic=rag_svc._last_model_activity + 60.0,
        )
        assert too_early["unloaded"] is False
        assert too_early["reason"] == "not_idle_yet"

        # 5. Past idle threshold -> releases embedder, reranker, and corpus index
        unloaded = rag_svc.unload_models_if_idle(
            idle_minutes=20.0,
            now_monotonic=rag_svc._last_model_activity + 1205.0,
        )
        assert unloaded["unloaded"] is True
        assert unloaded["reason"] == "idle_timeout"
        assert unloaded["models_loaded"] == {"embedder": False, "reranker": False}
        assert rag_svc.embedder is None
        assert rag_svc.reranker is None
        assert rag_svc.index is None

        h2 = tc.get("/api/v1/health").json()
        assert h2["rag_index"]["models_loaded"] == {"embedder": False, "reranker": False}
        assert h2["rag_index"]["total_documents"] == 32
        assert counts == {"embedder": 1, "reranker": 1}

        # 6. Subsequent RAG query reloads both models seamlessly and succeeds
        r2 = tc.post("/api/v1/rag/query", json=q_payload)
        assert r2.status_code == 200
        assert r2.json()["verification"]["verification_status"] == "VERIFIED"
        assert counts == {"embedder": 2, "reranker": 2}
        assert rag_svc.models_loaded_status() == {"embedder": True, "reranker": True}

        sim2 = rag_svc.cosine_similarity_cpu("perda rtrw kuningan", "perda tata ruang kuningan")
        assert 0.0 <= sim2 <= 1.0
    finally:
        tc.__exit__(None, None, None)


def test_openai_only_public_demo_default_rag_mode_resolution(tmp_path: Path) -> None:
    cfg_openai_ready = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "m1.db",
        public_demo_mode=True,
        enable_openai_synthesis=True,
        enable_ollama_synthesis=False,
        default_rag_mode="slm_synthesis",
        openai_api_key="sk-test-openai-only-mode",
    )
    assert cfg_openai_ready.resolved_default_rag_mode == "slm_synthesis"

    cfg_openai_missing_key = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "m2.db",
        public_demo_mode=True,
        enable_openai_synthesis=True,
        enable_ollama_synthesis=False,
        default_rag_mode="slm_synthesis",
        openai_api_key="",
    )
    assert cfg_openai_missing_key.resolved_default_rag_mode == "strict_retrieval"

    cfg_strict_default = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=tmp_path / "m3.db",
        public_demo_mode=True,
        enable_openai_synthesis=None,
        enable_ollama_synthesis=None,
        default_rag_mode="slm_synthesis",
        openai_api_key="sk-test-openai-only-mode",
    )
    assert cfg_strict_default.resolved_default_rag_mode == "strict_retrieval"
