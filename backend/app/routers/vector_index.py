"""Module 7: Persistent 5-PDF Vector Index Manager endpoints (/api/v1/index/*)."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Body, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.schemas import IndexBuildRequest, IndexSearchRequest
from app.services.security import rate_limit_heavy, require_admin_token

router = APIRouter(prefix="/index", tags=["vector_index"])
rebuild_router = APIRouter(tags=["vector_index"])


@router.get("/status")
async def get_index_status(request: Request) -> dict:
    svc = request.app.state.vector_index_service
    return svc.get_status()


@router.post("/build", status_code=202, dependencies=[Depends(require_admin_token)])
async def build_index_batch(payload: IndexBuildRequest, request: Request) -> dict:
    svc = request.app.state.vector_index_service
    return await svc.start_build_job(filenames=payload.filenames, force=payload.force)


@router.post("/build/{filename}", status_code=202, dependencies=[Depends(require_admin_token)])
async def build_index_single(
    filename: str,
    request: Request,
    force: bool = Query(default=False),
) -> dict:
    svc = request.app.state.vector_index_service
    return await svc.start_build_job(filenames=[filename], force=force)


@rebuild_router.post("/api/vector-index/rebuild", status_code=202, dependencies=[Depends(require_admin_token)])
@rebuild_router.post("/api/v1/vector-index/rebuild", status_code=202, dependencies=[Depends(require_admin_token)])
async def rebuild_vector_index_admin(
    request: Request,
    payload: IndexBuildRequest | None = Body(default=None),
) -> dict:
    svc = request.app.state.vector_index_service
    filenames = payload.filenames if payload is not None else None
    force = payload.force if payload is not None else True
    return await svc.start_build_job(filenames=filenames, force=force)


@router.get("/jobs/{job_id}", dependencies=[Depends(require_admin_token)])
async def get_index_job(job_id: str, request: Request) -> dict:
    svc = request.app.state.vector_index_service
    return svc.get_job(job_id)


@router.get("/jobs/{job_id}/stream", dependencies=[Depends(require_admin_token)])
async def stream_index_job(job_id: str, request: Request) -> StreamingResponse:
    svc = request.app.state.vector_index_service
    # Validate job existence before opening stream
    svc.get_job(job_id)

    async def event_stream():
        last_key: tuple[str, float, str] | None = None
        while True:
            job = svc.get_job(job_id)
            cur_key = (str(job["status"]), float(job.get("progress_pct") or 0.0), str(job.get("message") or ""))
            if cur_key != last_key:
                yield f"event: progress\ndata: {json.dumps(job, ensure_ascii=False)}\n\n"
                last_key = cur_key
            if job["status"] in {"completed", "completed_with_warnings", "failed"}:
                yield f"event: done\ndata: {json.dumps(job, ensure_ascii=False)}\n\n"
                break
            await asyncio.sleep(0.35)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/search", dependencies=[Depends(rate_limit_heavy)])
async def search_index_chunks(payload: IndexSearchRequest, request: Request) -> dict:
    svc = request.app.state.vector_index_service
    return svc.search(
        query=payload.query,
        top_k=payload.top_k,
        filename=payload.filename,
        retrieval_mode=payload.retrieval_mode,
        include_policy_corpus=payload.include_policy_corpus,
    )


@router.get("/documents/{filename}/chunks")
async def list_document_chunks(
    filename: str,
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict:
    svc = request.app.state.vector_index_service
    return svc.list_document_chunks(filename, limit=limit, offset=offset)
