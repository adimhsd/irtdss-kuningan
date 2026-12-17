"""System health and live ToS/ODbL compliance audit endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from gmaps_research.compliance import audit_publishable_outputs

router = APIRouter(tags=["system"])


@router.get("/health")
async def get_health(request: Request) -> dict:
    ollama_mgr = request.app.state.ollama_manager
    rag_svc = request.app.state.rag_service
    ollama_status = await ollama_mgr.get_status()
    gpu_snap = ollama_mgr.gpu_monitor.snapshot()

    return {
        "status": "ok",
        "app": "IRTDSS Kuningan MVP",
        "gmaps_toolkit_loaded": True,
        "rag_index": rag_svc.get_index_summary(),
        "ollama": {
            "reachable": ollama_status["reachable"],
            "base_url": ollama_status["base_url"],
            "available_models": ollama_status["available_models"],
            "loaded_models": ollama_status["loaded_models"],
        },
        "gpu": gpu_snap,
    }


@router.get("/compliance/audit")
async def get_compliance_audit(request: Request) -> dict:
    data_store = request.app.state.data_store
    audit = audit_publishable_outputs(data_store.toolkit_root)
    audit["place_id_refresh_tracker"] = data_store.compute_place_id_refresh_tracker()
    return audit
