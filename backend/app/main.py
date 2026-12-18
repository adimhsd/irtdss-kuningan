"""FastAPI application entrypoint for IRTDSS Kuningan MVP."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import AppSettings
from app.db import init_db, seed_baseline_snapshot
from app.routers import analytics, benchmark, gis, mcdm, monitoring, rag, system, vector_index
from app.schemas import ApiError
from app.services.benchmark_runner import BenchmarkRunner
from app.services.data_loader import DataStore
from app.services.mcdm_service import McdmService
from app.services.ollama_client import OllamaManager
from app.services.openai_client import OpenAIClient
from app.services.rag_service import RagService
from app.services.security import SlidingWindowRateLimiter
from app.services.vector_index_service import VectorIndexService

logger = logging.getLogger(__name__)


def create_app(settings: AppSettings | None = None) -> FastAPI:
    cfg = settings or AppSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db(cfg.db_path)
        data_store = DataStore(cfg.toolkit_root)
        seed_baseline_snapshot(cfg.db_path, data_store)

        mcdm_service = McdmService(data_store)
        rag_service = RagService(
            data_store,
            load_reranker_eager=False,
            db_path=cfg.db_path,
            vector_index_dir=cfg.resolved_vector_index_dir,
            lazy_load_models=cfg.rag_lazy_load_models,
            idle_unload_minutes=cfg.rag_idle_unload_minutes,
        )
        vector_index_service = VectorIndexService(
            db_path=cfg.db_path,
            pdf_dir=data_store.pdf_dir,
            vector_index_dir=cfg.resolved_vector_index_dir,
            rag_service=rag_service,
        )
        ollama_manager = OllamaManager(cfg.ollama_base_url)
        openai_client = OpenAIClient(
            api_key=cfg.openai_api_key,
            base_url=cfg.openai_base_url,
            default_model=cfg.openai_model,
            timeout_s=cfg.openai_timeout_s,
        )
        benchmark_runner = BenchmarkRunner(
            db_path=cfg.db_path,
            data_store=data_store,
            rag_service=rag_service,
            ollama_manager=ollama_manager,
            openai_client=openai_client,
            settings=cfg,
        )

        app.state.settings = cfg
        app.state.data_store = data_store
        app.state.mcdm_service = mcdm_service
        app.state.rag_service = rag_service
        app.state.vector_index_service = vector_index_service
        app.state.ollama_manager = ollama_manager
        app.state.openai_client = openai_client
        app.state.benchmark_runner = benchmark_runner
        app.state.benchmark_tasks = {}
        app.state.rate_limiter = SlidingWindowRateLimiter()

        idle_reaper_task: asyncio.Task[None] | None = None
        if cfg.rag_idle_unload_minutes > 0:
            check_interval_s = min(60.0, max(5.0, (cfg.rag_idle_unload_minutes * 60.0) / 2.0))

            async def _idle_model_reaper() -> None:
                while True:
                    await asyncio.sleep(check_interval_s)
                    try:
                        await asyncio.to_thread(rag_service.unload_models_if_idle)
                    except Exception:
                        logger.exception("Idle RAG model reaper check failed.")

            idle_reaper_task = asyncio.create_task(_idle_model_reaper(), name="rag-idle-model-reaper")

        app.state.idle_reaper_task = idle_reaper_task
        try:
            yield
        finally:
            if idle_reaper_task is not None:
                idle_reaper_task.cancel()
                try:
                    await idle_reaper_task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(
        title="IRTDSS Kuningan MVP API",
        version="1.0.0",
        description="Intelligent Regional Tourism Decision Support System (IRTDSS) Kuningan backend.",
        docs_url="/docs" if cfg.api_docs_enabled else None,
        redoc_url="/redoc" if cfg.api_docs_enabled else None,
        openapi_url="/openapi.json" if cfg.api_docs_enabled else None,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allow_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ApiError)
    async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "detail": exc.detail,
                }
            },
            headers=exc.headers,
        )

    prefix = "/api/v1"
    app.include_router(system.router, prefix=prefix)
    app.include_router(gis.router, prefix=prefix)
    app.include_router(analytics.router, prefix=prefix)
    app.include_router(mcdm.router, prefix=prefix)
    app.include_router(rag.router, prefix=prefix)
    app.include_router(vector_index.router, prefix=prefix)
    app.include_router(vector_index.rebuild_router)
    app.include_router(monitoring.router, prefix=prefix)
    app.include_router(benchmark.router, prefix=prefix)

    dist_dir = Path(cfg.project_root) / "frontend" / "dist"
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path in {"docs", "redoc", "openapi.json"}:
                raise ApiError(404, "NOT_FOUND", "Endpoint tidak ditemukan.")
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
