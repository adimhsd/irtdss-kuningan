"""System health and live ToS/ODbL compliance audit endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from gmaps_research.compliance import audit_publishable_outputs

from app.config import DEFAULT_SLM_MODEL

router = APIRouter(tags=["system"])


@router.get("/health")
async def get_health(request: Request) -> dict:
    cfg = request.app.state.settings
    ollama_mgr = request.app.state.ollama_manager
    openai_client = request.app.state.openai_client
    rag_svc = request.app.state.rag_service
    if cfg.ollama_synthesis_enabled:
        ollama_status = await ollama_mgr.get_status()
    else:
        ollama_status = {
            "reachable": False,
            "base_url": cfg.ollama_base_url,
            "available_models": [],
            "loaded_models": [],
        }
    gpu_snap = ollama_mgr.gpu_monitor.snapshot()

    openai_configured = bool(openai_client.configured)
    active_provider = cfg.active_llm_provider

    return {
        "status": "ok",
        "app": "IRTDSS Kuningan MVP",
        "gmaps_toolkit_loaded": True,
        "public_demo_mode": cfg.public_demo_mode,
        "default_rag_mode": cfg.resolved_default_rag_mode,
        "admin_auth_configured": cfg.admin_token_configured,
        "llm_provider": active_provider,
        "openai_configured": openai_configured,
        "llm_controls": {
            "synthesis_enabled": cfg.llm_synthesis_enabled,
            "openai_enabled": cfg.openai_synthesis_enabled,
            "ollama_enabled": cfg.ollama_synthesis_enabled,
        },
        "rate_limit": {
            "enabled": cfg.rate_limit_enabled,
            "window_seconds": cfg.rate_limit_window_seconds,
            "heavy_per_min": cfg.rate_limit_heavy_per_min,
            "llm_per_min": cfg.rate_limit_llm_per_min,
        },
        "llm": {
            "configured_provider": cfg.llm_provider or "auto",
            "active_provider": active_provider,
            "openai_configured": openai_configured,
            "openai_model": cfg.openai_model,
            "openai_base_url": cfg.openai_base_url,
            "openai_timeout_s": cfg.openai_timeout_s,
            "ollama_default_model": DEFAULT_SLM_MODEL,
        },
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
