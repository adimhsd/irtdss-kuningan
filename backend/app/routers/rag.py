"""Module 4: Policy RAG Assistant (Strict Citation + Ollama SSE Streaming) & PDF Allowlist Viewer."""

from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from gmaps_research.compliance import format_utc_iso

from app.config import ALLOWED_PDF_FILENAMES, MODEL_PROFILES, SUPPORTED_SLM_MODELS
from app.db import get_connection
from app.schemas import ApiError, RagQueryRequest
from app.services.verifier import verify_response

router = APIRouter(tags=["rag_policies"])


@router.get("/policies/corpus")
async def get_policies_corpus(
    request: Request,
    destination_id: str | None = Query(default=None),
    source_type: str | None = Query(default=None),
) -> dict:
    ds = request.app.state.data_store
    docs = ds.policy_docs_enriched
    if destination_id:
        did = destination_id.strip().upper()
        docs = [d for d in docs if d["destination_id"] in {did, "POLICY_GLOBAL"}]
    if source_type:
        src = source_type.strip().lower()
        docs = [d for d in docs if d["source_type"].lower() == src]
    return {"total": len(docs), "documents": docs}


@router.get("/policies/pdfs")
async def list_allowed_pdfs(request: Request) -> dict:
    pdf_dir = request.app.state.data_store.pdf_dir
    items = []
    for fname, title in ALLOWED_PDF_FILENAMES.items():
        fpath = pdf_dir / fname
        items.append(
            {
                "filename": fname,
                "title": title,
                "exists": fpath.is_file(),
                "size_bytes": fpath.stat().st_size if fpath.is_file() else 0,
                "pdf_url": f"/api/v1/policies/pdfs/{fname}",
            }
        )
    return {"pdfs": items}


@router.get("/policies/pdfs/{filename}")
async def get_allowed_pdf(filename: str, request: Request) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise ApiError(400, "INVALID_PDF_FILENAME", "Nama berkas PDF tidak valid.")
    if filename not in ALLOWED_PDF_FILENAMES:
        raise ApiError(404, "PDF_NOT_IN_ALLOWLIST", f"Berkas {filename!r} tidak termasuk 5 dokumen resmi.")
    fpath = (request.app.state.data_store.pdf_dir / filename).resolve()
    if not fpath.is_file():
        raise ApiError(404, "PDF_FILE_MISSING", f"Berkas {filename!r} belum tersedia di server.")
    return FileResponse(
        path=str(fpath),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@router.get("/rag/models")
async def get_rag_models(request: Request) -> dict:
    ollama_mgr = request.app.state.ollama_manager
    status = await ollama_mgr.get_status()
    avail = set(status["available_models"])
    details = status.get("model_details") or {}

    conn = get_connection(request.app.state.settings.db_path)
    latest_scores: dict[str, dict[str, Any]] = {}
    try:
        run_row = conn.execute(
            "SELECT summary_json FROM slm_benchmark_runs WHERE status = 'completed' ORDER BY finished_at_utc DESC LIMIT 1"
        ).fetchone()
        if run_row and run_row["summary_json"]:
            summary = json.loads(run_row["summary_json"])
            for entry in summary.get("leaderboard", []):
                mname = entry.get("model")
                if mname and mname not in latest_scores:
                    latest_scores[mname] = entry
    finally:
        conn.close()

    models = []
    for name in SUPPORTED_SLM_MODELS:
        prof = MODEL_PROFILES.get(name, {})
        det = details.get(name, {})
        models.append(
            {
                "name": name,
                "available": name in avail,
                "parameter_size": prof.get("parameter_size", ""),
                "approx_size": prof.get("approx_size", ""),
                "vram_note": prof.get("vram_note", ""),
                "size_bytes": det.get("size"),
                "latest_benchmark": latest_scores.get(name),
            }
        )

    return {
        "ollama_reachable": status["reachable"],
        "gpu_busy": ollama_mgr.is_busy(),
        "models": models,
    }


def _log_rag_chat(
    db_path: Any,
    *,
    payload: RagQueryRequest,
    answer: str,
    hits: list[dict[str, Any]],
    verification: dict[str, Any],
    telemetry: dict[str, Any],
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO rag_chat_logs (
                log_id, destination_id, mode, model_name, retrieval_mode,
                question, answer, retrieved_doc_ids_json, verification_status,
                hallucinated_citations_json, ttft_ms, e2e_ms, tokens_per_sec,
                peak_vram_mib, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"CHAT_{uuid.uuid4().hex[:10].upper()}",
                payload.destination_id,
                payload.mode,
                payload.model if payload.mode == "slm_synthesis" else None,
                payload.retrieval_mode,
                payload.question,
                answer,
                json.dumps([h["doc_id"] for h in hits]),
                verification["verification_status"],
                json.dumps(verification["hallucinated_citations"]),
                telemetry.get("ttft_ms"),
                telemetry.get("e2e_ms"),
                telemetry.get("tokens_per_sec"),
                telemetry.get("peak_vram_mib"),
                format_utc_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _prepare_rag_context(payload: RagQueryRequest, request: Request) -> tuple[dict | None, list[dict], float, dict]:
    ds = request.app.state.data_store
    rag_svc = request.app.state.rag_service
    dest_profile = None
    dest_id = None
    if payload.destination_id and payload.destination_id.strip():
        dest_id = payload.destination_id.strip().upper()
        dest_profile = ds.kecamatan_by_id.get(dest_id)
        if dest_profile is None:
            raise ApiError(404, "DESTINATION_NOT_FOUND", f"Kecamatan {payload.destination_id!r} tidak ditemukan.")

    hits, ret_ms = rag_svc.retrieve(
        payload.question,
        top_k=payload.top_k,
        destination_id=dest_id,
        retrieval_mode=payload.retrieval_mode,
    )
    strict = rag_svc.build_strict_answer(payload.question, hits, dest_profile)
    return dest_profile, hits, ret_ms, strict


@router.post("/rag/query")
async def post_rag_query(payload: RagQueryRequest, request: Request) -> dict:
    dest_profile, hits, ret_ms, strict = _prepare_rag_context(payload, request)

    if payload.mode == "strict_retrieval":
        verification = verify_response(
            strict["answer"],
            hits,
            destination_profile=dest_profile,
            fallback_summary=strict["answer"],
        )
        telemetry = {
            "ttft_ms": ret_ms,
            "gen_wall_ms": 0.0,
            "e2e_ms": ret_ms,
            "tokens_per_sec": 0.0,
            "prompt_eval_count": 0,
            "eval_count": 0,
            "peak_vram_mib": None,
            "model": None,
        }
        _log_rag_chat(
            request.app.state.settings.db_path,
            payload=payload,
            answer=strict["answer"],
            hits=hits,
            verification=verification,
            telemetry=telemetry,
        )
        return {
            "mode": payload.mode,
            "retrieval": {
                "destination_profile": dest_profile,
                "retrieved_hits": hits,
                "retrieval_ms": ret_ms,
            },
            "answer": strict["answer"],
            "verification": verification,
            "telemetry": telemetry,
        }

    model_name = payload.model or ""
    if model_name not in SUPPORTED_SLM_MODELS:
        raise ApiError(
            400,
            "UNSUPPORTED_SLM_MODEL",
            f"Model {model_name!r} tidak termasuk daftar yang didukung: {list(SUPPORTED_SLM_MODELS)}.",
        )

    ollama_mgr = request.app.state.ollama_manager
    if ollama_mgr.is_busy():
        raise ApiError(
            409,
            "VRAM_BUSY",
            "GPU sedang memproses permintaan SLM atau benchmark lain; coba lagi sesaat lagi.",
        )

    status = await ollama_mgr.get_status()
    if not status["reachable"]:
        raise ApiError(
            503,
            "OLLAMA_UNAVAILABLE",
            "Layanan Ollama lokal tidak aktif; gunakan mode Strict Citation (Zero-LLM).",
            detail={"strict_fallback": strict["answer"]},
        )

    messages = request.app.state.rag_service.build_slm_messages(payload.question, hits, dest_profile)
    chunks: list[str] = []
    telemetry: dict[str, Any] = {}
    async with ollama_mgr.gpu_lock:
        ollama_mgr.busy_reason = "rag_query"
        try:
            async for ev_type, ev_val in ollama_mgr.stream_chat_unlocked(
                model=model_name,
                messages=messages,
                num_predict=350,
            ):
                if ev_type == "token":
                    chunks.append(ev_val)
                elif ev_type == "telemetry":
                    telemetry = ev_val
        finally:
            ollama_mgr.busy_reason = None

    answer = "".join(chunks).strip()
    telemetry["e2e_ms"] = round(ret_ms + float(telemetry.get("gen_wall_ms") or 0.0), 2)
    verification = verify_response(
        answer,
        hits,
        destination_profile=dest_profile,
        fallback_summary=strict["answer"],
    )
    _log_rag_chat(
        request.app.state.settings.db_path,
        payload=payload,
        answer=answer,
        hits=hits,
        verification=verification,
        telemetry=telemetry,
    )
    return {
        "mode": payload.mode,
        "retrieval": {
            "destination_profile": dest_profile,
            "retrieved_hits": hits,
            "retrieval_ms": ret_ms,
        },
        "answer": answer,
        "verification": verification,
        "telemetry": telemetry,
    }


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/rag/query/stream")
async def post_rag_query_stream(payload: RagQueryRequest, request: Request) -> StreamingResponse:
    dest_profile, hits, ret_ms, strict = _prepare_rag_context(payload, request)
    ollama_mgr = request.app.state.ollama_manager

    if payload.mode == "slm_synthesis":
        model_name = payload.model or ""
        if model_name not in SUPPORTED_SLM_MODELS:
            raise ApiError(
                400,
                "UNSUPPORTED_SLM_MODEL",
                f"Model {model_name!r} tidak termasuk daftar yang didukung: {list(SUPPORTED_SLM_MODELS)}.",
            )
        if ollama_mgr.is_busy():
            raise ApiError(
                409,
                "VRAM_BUSY",
                "GPU sedang memproses permintaan SLM atau benchmark lain; coba lagi sesaat lagi.",
            )
        status = await ollama_mgr.get_status()
        if not status["reachable"]:
            raise ApiError(
                503,
                "OLLAMA_UNAVAILABLE",
                "Layanan Ollama lokal tidak aktif; gunakan mode Strict Citation (Zero-LLM).",
            )

    async def event_stream():
        yield _sse_event(
            "retrieval",
            {
                "destination_profile": dest_profile,
                "retrieved_hits": hits,
                "retrieval_ms": ret_ms,
            },
        )

        if payload.mode == "strict_retrieval":
            answer = strict["answer"]
            yield _sse_event("token", {"delta": answer})
            verification = verify_response(
                answer,
                hits,
                destination_profile=dest_profile,
                fallback_summary=answer,
            )
            yield _sse_event("verification", verification)
            telemetry = {
                "ttft_ms": ret_ms,
                "gen_wall_ms": 0.0,
                "e2e_ms": ret_ms,
                "tokens_per_sec": 0.0,
                "prompt_eval_count": 0,
                "eval_count": 0,
                "peak_vram_mib": None,
                "model": None,
            }
            yield _sse_event("done", {"telemetry": telemetry})
            _log_rag_chat(
                request.app.state.settings.db_path,
                payload=payload,
                answer=answer,
                hits=hits,
                verification=verification,
                telemetry=telemetry,
            )
            return

        model_name = payload.model or "llama3.2:3b"
        messages = request.app.state.rag_service.build_slm_messages(payload.question, hits, dest_profile)
        chunks: list[str] = []
        telemetry: dict[str, Any] = {}
        try:
            async with ollama_mgr.gpu_lock:
                ollama_mgr.busy_reason = "rag_stream"
                try:
                    async for ev_type, ev_val in ollama_mgr.stream_chat_unlocked(
                        model=model_name,
                        messages=messages,
                        num_predict=350,
                    ):
                        if ev_type == "token":
                            chunks.append(ev_val)
                            yield _sse_event("token", {"delta": ev_val})
                        elif ev_type == "telemetry":
                            telemetry = ev_val
                finally:
                    ollama_mgr.busy_reason = None

            answer = "".join(chunks).strip()
            telemetry["e2e_ms"] = round(ret_ms + float(telemetry.get("gen_wall_ms") or 0.0), 2)
            verification = verify_response(
                answer,
                hits,
                destination_profile=dest_profile,
                fallback_summary=strict["answer"],
            )
            yield _sse_event("verification", verification)
            yield _sse_event("done", {"telemetry": telemetry})
            _log_rag_chat(
                request.app.state.settings.db_path,
                payload=payload,
                answer=answer,
                hits=hits,
                verification=verification,
                telemetry=telemetry,
            )
        except Exception as exc:
            yield _sse_event(
                "error",
                {
                    "code": "OLLAMA_STREAM_ERROR",
                    "message": str(exc),
                    "fallback_summary": strict["answer"],
                },
            )

    return StreamingResponse(event_stream(), media_type="text/event-stream")
