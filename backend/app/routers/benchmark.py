"""Module 6: SLM & OpenAI Model Evaluation Lab endpoints (28 queries + background benchmark runner)."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, Request

from app.config import SUPPORTED_SLM_MODELS, is_openai_model
from app.db import get_connection
from app.schemas import ApiError, BenchmarkRunRequest
from app.services.security import require_admin_token

router = APIRouter(
    prefix="/benchmark",
    tags=["benchmark"],
    dependencies=[Depends(require_admin_token)],
)


@router.get("/queries")
async def get_benchmark_queries(request: Request) -> dict:
    queries = request.app.state.data_store.benchmark_queries
    return {"total": len(queries), "queries": queries}


@router.post("/runs", status_code=202)
async def start_benchmark_run(payload: BenchmarkRunRequest, request: Request) -> dict:
    cfg = request.app.state.settings
    supported_all = set(SUPPORTED_SLM_MODELS) | set(cfg.supported_openai_models)

    for m in payload.models:
        if m not in supported_all:
            raise ApiError(
                400,
                "UNSUPPORTED_SLM_MODEL",
                f"Model {m!r} tidak didukung. Pilihan: {sorted(supported_all)}.",
            )

    needs_openai = any(is_openai_model(m, cfg) for m in payload.models)
    needs_ollama = any(not is_openai_model(m, cfg) for m in payload.models)

    openai_client = request.app.state.openai_client
    if needs_openai and not openai_client.configured:
        raise ApiError(
            503,
            "OPENAI_NOT_CONFIGURED",
            "OPENAI_API_KEY belum diisi pada berkas .env untuk menjalankan benchmark pembanding OpenAI.",
        )

    ollama_mgr = request.app.state.ollama_manager
    if needs_ollama:
        if ollama_mgr.is_busy():
            raise ApiError(
                409,
                "VRAM_BUSY",
                "GPU sedang memproses permintaan SLM atau benchmark lain; coba lagi setelah selesai.",
            )
        status = await ollama_mgr.get_status()
        if not status["reachable"]:
            raise ApiError(
                503,
                "OLLAMA_UNAVAILABLE",
                f"Layanan Ollama lokal di {cfg.ollama_base_url} tidak aktif untuk menjalankan benchmark SLM.",
            )

    runner = request.app.state.benchmark_runner
    run_id, total_items = runner.create_run_record(
        run_name=payload.run_name,
        models=payload.models,
        retrieval_modes=list(payload.retrieval_modes),
        smoke_limit=payload.smoke_limit,
    )

    task = asyncio.create_task(
        runner.execute_run(
            run_id,
            models=payload.models,
            retrieval_modes=list(payload.retrieval_modes),
            smoke_limit=payload.smoke_limit,
        )
    )
    request.app.state.benchmark_tasks[run_id] = task
    task.add_done_callback(lambda _t: request.app.state.benchmark_tasks.pop(run_id, None))

    return {
        "run_id": run_id,
        "run_name": payload.run_name,
        "status": "pending",
        "total_items": total_items,
    }


@router.get("/runs")
async def list_benchmark_runs(request: Request) -> dict:
    conn = get_connection(request.app.state.settings.db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM slm_benchmark_runs ORDER BY started_at_utc DESC LIMIT 30"
        ).fetchall()
        runs = []
        for r in rows:
            d = dict(r)
            runs.append(
                {
                    "run_id": d["run_id"],
                    "run_name": d["run_name"],
                    "status": d["status"],
                    "models": json.loads(d["models_json"]),
                    "retrieval_modes": json.loads(d["retrieval_modes_json"]),
                    "smoke_limit": d["smoke_limit"],
                    "total_items": d["total_items"],
                    "completed_items": d["completed_items"],
                    "recommended_model": d["recommended_model"],
                    "summary": json.loads(d["summary_json"] or "{}"),
                    "error_message": d["error_message"],
                    "started_at_utc": d["started_at_utc"],
                    "finished_at_utc": d["finished_at_utc"],
                }
            )
        return {"runs": runs}
    finally:
        conn.close()


@router.get("/runs/{run_id}")
async def get_benchmark_run_detail(run_id: str, request: Request) -> dict:
    conn = get_connection(request.app.state.settings.db_path)
    try:
        row = conn.execute(
            "SELECT * FROM slm_benchmark_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise ApiError(404, "BENCHMARK_RUN_NOT_FOUND", f"Run {run_id!r} tidak ditemukan.")
        item_rows = conn.execute(
            "SELECT * FROM slm_benchmark_items WHERE run_id = ? ORDER BY item_id ASC",
            (run_id,),
        ).fetchall()
    finally:
        conn.close()

    d = dict(row)
    items = []
    for ir in item_rows:
        idict = dict(ir)
        items.append(
            {
                "item_id": idict["item_id"],
                "query_id": idict["query_id"],
                "provider": idict.get("provider") or "ollama",
                "model_name": idict["model_name"],
                "retrieval_mode": idict["retrieval_mode"],
                "retrieved_doc_ids": json.loads(idict["retrieved_doc_ids_json"]),
                "response_text": idict["response_text"],
                "cited_doc_ids": json.loads(idict["cited_doc_ids_json"]),
                "raw_cited_doc_ids": json.loads(idict.get("raw_cited_doc_ids_json") or "[]"),
                "recall_at_3": idict["recall_at_3"],
                "mrr": idict["mrr"],
                "citation_f1": idict["citation_f1"],
                "exact_citation_f1": idict.get("exact_citation_f1") or 0.0,
                "raw_bracket_adherence": idict.get("raw_bracket_adherence") or 0,
                "bracket_adherence": idict["bracket_adherence"],
                "hallucinated_docid": idict["hallucinated_docid"],
                "false_abstention": idict["false_abstention"],
                "semantic_sim": idict["semantic_sim"],
                "ttft_ms": idict["ttft_ms"],
                "tokens_per_sec": idict["tokens_per_sec"],
                "e2e_ms": idict["e2e_ms"],
                "prompt_tokens": idict.get("prompt_tokens") or 0,
                "completion_tokens": idict.get("completion_tokens") or 0,
                "total_tokens": idict.get("total_tokens") or 0,
                "peak_vram_mib": idict["peak_vram_mib"],
            }
        )

    return {
        "run_id": d["run_id"],
        "run_name": d["run_name"],
        "status": d["status"],
        "models": json.loads(d["models_json"]),
        "retrieval_modes": json.loads(d["retrieval_modes_json"]),
        "smoke_limit": d["smoke_limit"],
        "total_items": d["total_items"],
        "completed_items": d["completed_items"],
        "recommended_model": d["recommended_model"],
        "summary": json.loads(d["summary_json"] or "{}"),
        "error_message": d["error_message"],
        "started_at_utc": d["started_at_utc"],
        "finished_at_utc": d["finished_at_utc"],
        "items": items,
    }
