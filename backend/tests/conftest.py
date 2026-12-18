"""Shared pytest fixtures for IRTDSS Kuningan backend tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")

from app.config import AppSettings, GMAPS_TOOLKIT_ROOT, PROJECT_ROOT
from app.main import create_app


TEST_ADMIN_TOKEN = "test-admin-token-irtdss"


@pytest.fixture(scope="session")
def test_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("irtdss_db") / "test_irtdss.db"


@pytest.fixture(scope="session")
def client(test_db_path: Path):
    settings = AppSettings(
        project_root=PROJECT_ROOT,
        toolkit_root=GMAPS_TOOLKIT_ROOT,
        db_path=test_db_path,
        ollama_base_url="http://127.0.0.1:11434",
        llm_provider="ollama",
        openai_api_key="",
        admin_token=TEST_ADMIN_TOKEN,
        public_demo_mode=False,
        rate_limit_enabled=False,
    )
    app = create_app(settings=settings)
    with TestClient(app, headers={"X-Admin-Token": TEST_ADMIN_TOKEN}) as tc:
        yield tc
