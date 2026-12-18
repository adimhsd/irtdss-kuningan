"""Module 4: Policy RAG Assistant (Strict Citation + Ollama/OpenAI SSE Streaming) & PDF Allowlist Viewer."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from gmaps_research.compliance import format_utc_iso

from app.config import (
    ALLOWED_PDF_FILENAMES,
    DEFAULT_SLM_MODEL,
    MODEL_PROFILES,
    OPENAI_MODEL_PROFILES,
    SUPPORTED_SLM_MODELS,
    resolve_provider_and_model,
)
from app.db import get_connection
from app.schemas import ApiError, RagQueryRequest
from app.services.openai_client import OpenAIError
from app.services.query_router import (
    build_analytic_answer,
    build_hybrid_analytic_prefix,
    classify_query,
)
from app.services.rag_service import ABSTENTION_RESPONSE_TEXT, build_subtype_methodology_note
from app.services.security import enforce_rate_limit, rate_limit_heavy
from app.services.verifier import normalize_bracket_citations, verify_response

router = APIRouter(tags=["rag_policies"])


def _ensure_subtype_disclosure(answer: str, subtype_labels: list[str] | None) -> tuple[str, str]:
    note = build_subtype_methodology_note(subtype_labels)
    if not note:
        return answer, ""
    low = str(answer or "").lower()
    if "inventaris" in low and "mcdm" in low:
        return answer, ""
    suffix = f"\n\n{note}"
    return f"{answer}{suffix}".strip(), suffix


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
    cfg = request.app.state.settings
    ollama_mgr = request.app.state.ollama_manager
    openai_client = request.app.state.openai_client
    if cfg.ollama_synthesis_enabled:
        status = await ollama_mgr.get_status()
    else:
        status = {
            "reachable": False,
            "base_url": cfg.ollama_base_url,
            "available_models": [],
            "model_details": {},
            "loaded_models": [],
        }
    avail = set(status["available_models"])
    details = status.get("model_details") or {}

    conn = get_connection(cfg.db_path)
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

    openai_configured = bool(openai_client.configured)
    openai_effective = bool(cfg.openai_synthesis_enabled and openai_configured)
    ollama_effective = bool(cfg.ollama_synthesis_enabled and status["reachable"])

    if not cfg.openai_synthesis_enabled:
        openai_disabled_reason: str | None = (
            "Sintesis OpenAI dinonaktifkan pada konfigurasi server (ENABLE_OPENAI_SYNTHESIS=false). "
            "Gunakan Mode Strict Retrieval (Zero-LLM)."
        )
    elif not openai_configured:
        openai_disabled_reason = "OPENAI_API_KEY belum diisi di berkas .env. Isi kunci API untuk mengaktifkan opsi OpenAI."
    else:
        openai_disabled_reason = None

    models: list[dict[str, Any]] = []
    for name in SUPPORTED_SLM_MODELS:
        prof = MODEL_PROFILES.get(name, {})
        det = details.get(name, {})
        models.append(
            {
                "name": name,
                "provider": "ollama",
                "available": bool(cfg.ollama_synthesis_enabled and name in avail),
                "parameter_size": prof.get("parameter_size", ""),
                "approx_size": prof.get("approx_size", ""),
                "vram_note": prof.get("vram_note", ""),
                "cost_note": "Gratis (berjalan lokal melalui Ollama).",
                "size_bytes": det.get("size"),
                "latest_benchmark": latest_scores.get(name),
            }
        )

    for name in cfg.supported_openai_models:
        prof = OPENAI_MODEL_PROFILES.get(
            name,
            {
                "parameter_size": "Cloud API",
                "approx_size": "OpenAI Managed",
                "vram_note": "Tanpa VRAM lokal (inferensi cloud OpenAI).",
                "cost_note": "Berbayar per token (OpenAI API).",
            },
        )
        models.append(
            {
                "name": name,
                "provider": "openai",
                "available": openai_effective,
                "parameter_size": prof.get("parameter_size", "Cloud API"),
                "approx_size": prof.get("approx_size", "OpenAI Managed"),
                "vram_note": prof.get("vram_note", ""),
                "cost_note": prof.get("cost_note", "Berbayar per token."),
                "size_bytes": None,
                "latest_benchmark": latest_scores.get(name),
            }
        )

    ollama_disabled_reason = (
        None
        if ollama_effective
        else (
            "Sintesis Ollama dinonaktifkan pada konfigurasi server (ENABLE_OLLAMA_SYNTHESIS=false). "
            "Gunakan Mode Strict Retrieval (Zero-LLM)."
            if not cfg.ollama_synthesis_enabled
            else "Layanan Ollama lokal tidak aktif; gunakan OpenAI atau Mode Strict Retrieval (Zero-LLM)."
        )
    )

    providers = [
        {
            "id": "ollama",
            "label": "Ollama Lokal (SLM 1.5B-7B)",
            "available": ollama_effective,
            "default_model": DEFAULT_SLM_MODEL,
            "requires_vram": True,
            "cost_warning": False,
            "disabled_reason": ollama_disabled_reason,
        },
        {
            "id": "openai",
            "label": "OpenAI (ChatGPT API)",
            "available": openai_effective,
            "default_model": cfg.openai_model,
            "requires_vram": False,
            "cost_warning": True,
            "disabled_reason": openai_disabled_reason,
        },
    ]

    return {
        "public_demo_mode": cfg.public_demo_mode,
        "default_rag_mode": cfg.resolved_default_rag_mode,
        "llm_synthesis_enabled": cfg.llm_synthesis_enabled,
        "openai_enabled": cfg.openai_synthesis_enabled,
        "ollama_enabled": cfg.ollama_synthesis_enabled,
        "rate_limit_heavy_per_min": cfg.rate_limit_heavy_per_min,
        "rate_limit_llm_per_min": cfg.rate_limit_llm_per_min,
        "active_provider": cfg.active_llm_provider if openai_effective else "ollama",
        "configured_provider": cfg.llm_provider or "auto",
        "openai_configured": openai_configured,
        "openai_default_model": cfg.openai_model,
        "openai_disabled_reason": openai_disabled_reason,
        "ollama_reachable": ollama_effective,
        "ollama_default_model": DEFAULT_SLM_MODEL,
        "gpu_busy": ollama_mgr.is_busy(),
        "providers": providers,
        "models": models,
    }


def _log_rag_chat(
    db_path: Any,
    *,
    payload: RagQueryRequest,
    provider: str,
    model_name: str | None,
    answer: str,
    hits: list[dict[str, Any]],
    verification: dict[str, Any],
    telemetry: dict[str, Any],
    effective_destination_id: str | None = None,
    enabled: bool = True,
) -> None:
    if not enabled:
        return
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO rag_chat_logs (
                log_id, destination_id, mode, provider, model_name, retrieval_mode,
                question, answer, retrieved_doc_ids_json, verification_status,
                hallucinated_citations_json, ttft_ms, e2e_ms, tokens_per_sec,
                prompt_tokens, completion_tokens, total_tokens,
                peak_vram_mib, route, citation_status, relevance_status, abstained, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"CHAT_{uuid.uuid4().hex[:10].upper()}",
                effective_destination_id or payload.destination_id,
                payload.mode,
                provider,
                model_name,
                payload.retrieval_mode,
                payload.question,
                answer,
                json.dumps([h["doc_id"] for h in hits]),
                verification["verification_status"],
                json.dumps(verification["hallucinated_citations"]),
                telemetry.get("ttft_ms"),
                telemetry.get("e2e_ms"),
                telemetry.get("tokens_per_sec"),
                int(telemetry.get("prompt_tokens") or telemetry.get("prompt_eval_count") or 0),
                int(telemetry.get("completion_tokens") or telemetry.get("eval_count") or 0),
                int(telemetry.get("total_tokens") or 0),
                telemetry.get("peak_vram_mib"),
                str(verification.get("route") or "policy_rag"),
                str(verification.get("citation_status") or ""),
                str(verification.get("relevance_status") or ""),
                1 if verification.get("abstained") else 0,
                format_utc_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _prepare_rag_context(payload: RagQueryRequest, request: Request) -> dict[str, Any]:
    ds = request.app.state.data_store
    rag_svc = request.app.state.rag_service
    explicit_dest_id = None
    if payload.destination_id and payload.destination_id.strip():
        explicit_dest_id = payload.destination_id.strip().upper()
        if explicit_dest_id not in ds.kecamatan_by_id:
            raise ApiError(404, "DESTINATION_NOT_FOUND", f"Kecamatan {payload.destination_id!r} tidak ditemukan.")

    decision = classify_query(payload.question, ds, explicit_destination_id=explicit_dest_id)
    effective_dest_id = decision.primary_destination_id
    dest_profile = ds.kecamatan_by_id.get(effective_dest_id) if effective_dest_id else None

    extra_valid_ids: list[str] = []
    if decision.route == "out_of_scope":
        hits: list[dict[str, Any]] = []
        ret_ms = 0.0
        rel_info = rag_svc.assess_retrieval_relevance(
            payload.question,
            hits,
            retrieval_mode=payload.retrieval_mode,
            route="out_of_scope",
        )
        strict = {
            "answer": ABSTENTION_RESPONSE_TEXT,
            "brief": {
                "destination_id": effective_dest_id or "POLICY_GLOBAL",
                "cited_doc_ids": [],
                "recommendation_summary": ABSTENTION_RESPONSE_TEXT,
            },
        }
    elif decision.route == "analytic_mcdm":
        t0 = time.perf_counter()
        analytic = build_analytic_answer(payload.question, ds, decision)
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits = analytic["hits"]
        extra_valid_ids = list(analytic["extra_valid_doc_ids"])
        rel_info = rag_svc.assess_retrieval_relevance(
            payload.question,
            hits,
            retrieval_mode=payload.retrieval_mode,
            route="analytic_mcdm",
        )
        strict = {
            "answer": analytic["answer"],
            "brief": {
                "destination_id": effective_dest_id or "POLICY_GLOBAL",
                "cited_doc_ids": extra_valid_ids,
                "recommendation_summary": analytic["answer"],
            },
        }
    else:
        hits, ret_ms = rag_svc.retrieve(
            payload.question,
            top_k=payload.top_k,
            destination_id=effective_dest_id,
            retrieval_mode=payload.retrieval_mode,
            include_pdf_chunks=True,
            expansion_terms=decision.retrieval_expansion_terms,
        )
        rel_info = rag_svc.assess_retrieval_relevance(
            payload.question,
            hits,
            retrieval_mode=payload.retrieval_mode,
            route=decision.route,
            expansion_terms=decision.retrieval_expansion_terms,
        )
        if rel_info["abstained"]:
            hits = []
            strict = {
                "answer": ABSTENTION_RESPONSE_TEXT,
                "brief": {
                    "destination_id": effective_dest_id or "POLICY_GLOBAL",
                    "cited_doc_ids": [],
                    "recommendation_summary": ABSTENTION_RESPONSE_TEXT,
                },
            }
        else:
            strict = rag_svc.build_strict_answer(
                payload.question,
                hits,
                dest_profile,
                subtype_labels=decision.subtype_labels,
                expansion_terms=decision.retrieval_expansion_terms,
            )

    return {
        "decision": decision,
        "dest_profile": dest_profile,
        "effective_dest_id": effective_dest_id,
        "hits": hits,
        "ret_ms": ret_ms,
        "rel_info": rel_info,
        "abstained": bool(rel_info["abstained"]),
        "strict": strict,
        "extra_valid_ids": extra_valid_ids,
    }


def _build_retrieval_payload(
    ctx: dict[str, Any],
    *,
    provider: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    dec = ctx["decision"]
    out: dict[str, Any] = {
        "destination_profile": ctx["dest_profile"],
        "retrieved_hits": ctx["hits"],
        "retrieval_ms": ctx["ret_ms"],
        "route": dec.route,
        "route_reason": dec.route_reason,
        "abstained": ctx["abstained"],
        "relevance_status": ctx["rel_info"]["relevance_status"],
        "detected_destination_id": dec.primary_destination_id,
        "detected_corridors": dec.detected_corridors,
        "detected_subtypes": dec.detected_subtypes,
        "subtype_labels": dec.subtype_labels,
    }
    if provider is not None:
        out["provider"] = provider
        out["model"] = model_name
    return out


_ZERO_LLM_EXECUTION_LABELS: dict[str, str] = {
    "local_analytic_engine": "Deterministik MCDM (Zero-LLM)",
    "strict_retrieval": "Strict Citation (Zero-LLM)",
    "strict_fallback": "Strict Fallback (Zero-LLM)",
    "relevance_gate": "Gerbang Relevansi (Zero-LLM)",
}


def _build_strict_telemetry(
    ret_ms: float,
    *,
    provider: str = "strict_retrieval",
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "model": None,
        "execution_label": _ZERO_LLM_EXECUTION_LABELS.get(provider, "Strict Citation (Zero-LLM)"),
        "ttft_ms": ret_ms,
        "gen_wall_ms": 0.0,
        "e2e_ms": ret_ms,
        "tokens_per_sec": 0.0,
        "prompt_eval_count": 0,
        "eval_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "peak_vram_mib": 0.0,
        "vram_skipped": False,
        "vram_mode": "zero_llm_deterministic",
        "vram_label": "0 MiB (Zero-LLM / Deterministik)",
        **({"fallback_reason": fallback_reason} if fallback_reason else {}),
    }


@router.post("/rag/query", dependencies=[Depends(rate_limit_heavy)])
async def post_rag_query(payload: RagQueryRequest, request: Request) -> dict:
    cfg = request.app.state.settings
    if payload.mode == "slm_synthesis" and not cfg.llm_synthesis_enabled:
        raise ApiError(
            403,
            "LLM_MODE_DISABLED",
            "Mode sintesis LLM dinonaktifkan pada mode demo publik. Gunakan Mode Strict Retrieval (Zero-LLM).",
        )
    ctx = _prepare_rag_context(payload, request)
    ds = request.app.state.data_store
    dec = ctx["decision"]
    dest_profile = ctx["dest_profile"]
    hits = ctx["hits"]
    ret_ms = ctx["ret_ms"]
    strict = ctx["strict"]

    if ctx["abstained"]:
        answer = ABSTENTION_RESPONSE_TEXT
        verification = verify_response(
            answer,
            [],
            destination_profile=None,
            fallback_summary=None,
            question=payload.question,
            route=dec.route,
            route_reason=dec.route_reason,
            abstained=True,
            retrieval_relevance=ctx["rel_info"],
        )
        telemetry = _build_strict_telemetry(ret_ms, provider="relevance_gate")
        _log_rag_chat(
            cfg.db_path,
            payload=payload,
            provider="relevance_gate",
            model_name=None,
            answer=answer,
            hits=[],
            verification=verification,
            telemetry=telemetry,
            effective_destination_id=ctx["effective_dest_id"],
            enabled=cfg.should_log_rag_chats,
        )
        return {
            "mode": payload.mode,
            "provider": "relevance_gate",
            "route": dec.route,
            "route_reason": dec.route_reason,
            "abstained": True,
            "relevance_status": verification["relevance_status"],
            "retrieval": _build_retrieval_payload(ctx),
            "answer": answer,
            "verification": verification,
            "telemetry": telemetry,
        }

    if dec.route == "analytic_mcdm":
        answer = strict["answer"]
        active_prov = "local_analytic_engine"
        verification = verify_response(
            answer,
            hits,
            destination_profile=dest_profile,
            fallback_summary=answer,
            question=payload.question,
            route="analytic_mcdm",
            route_reason=dec.route_reason,
            abstained=False,
            retrieval_relevance=ctx["rel_info"],
            extra_valid_doc_ids=ctx["extra_valid_ids"],
        )
        telemetry = _build_strict_telemetry(ret_ms, provider=active_prov)
        _log_rag_chat(
            cfg.db_path,
            payload=payload,
            provider=active_prov,
            model_name=None,
            answer=answer,
            hits=hits,
            verification=verification,
            telemetry=telemetry,
            effective_destination_id=ctx["effective_dest_id"],
            enabled=cfg.should_log_rag_chats,
        )
        return {
            "mode": payload.mode,
            "provider": active_prov,
            "route": dec.route,
            "route_reason": dec.route_reason,
            "abstained": False,
            "relevance_status": verification["relevance_status"],
            "retrieval": _build_retrieval_payload(ctx),
            "answer": answer,
            "verification": verification,
            "telemetry": telemetry,
        }

    if payload.mode == "strict_retrieval":
        verification = verify_response(
            strict["answer"],
            hits,
            destination_profile=dest_profile,
            fallback_summary=strict["answer"],
            question=payload.question,
            route=dec.route,
            route_reason=dec.route_reason,
            abstained=False,
            retrieval_relevance=ctx["rel_info"],
            extra_valid_doc_ids=ctx["extra_valid_ids"],
        )
        telemetry = _build_strict_telemetry(ret_ms)
        _log_rag_chat(
            cfg.db_path,
            payload=payload,
            provider="strict_retrieval",
            model_name=None,
            answer=strict["answer"],
            hits=hits,
            verification=verification,
            telemetry=telemetry,
            effective_destination_id=ctx["effective_dest_id"],
            enabled=cfg.should_log_rag_chats,
        )
        return {
            "mode": payload.mode,
            "provider": "strict_retrieval",
            "route": dec.route,
            "route_reason": dec.route_reason,
            "abstained": False,
            "relevance_status": verification["relevance_status"],
            "retrieval": _build_retrieval_payload(ctx),
            "answer": strict["answer"],
            "verification": verification,
            "telemetry": telemetry,
        }

    try:
        provider, model_name = resolve_provider_and_model(cfg, payload.provider, payload.model)
    except ValueError as exc:
        raise ApiError(400, "UNSUPPORTED_SLM_MODEL", str(exc)) from exc

    rag_svc = request.app.state.rag_service

    if provider == "openai":
        if not cfg.openai_synthesis_enabled:
            raise ApiError(
                403,
                "LLM_MODE_DISABLED",
                "Mode sintesis OpenAI dinonaktifkan lewat konfigurasi server (ENABLE_OPENAI_SYNTHESIS=false). Gunakan Mode Strict Retrieval (Zero-LLM).",
                detail={"strict_fallback": strict["answer"]},
            )
        openai_client = request.app.state.openai_client
        if not openai_client.configured:
            raise ApiError(
                503,
                "OPENAI_NOT_CONFIGURED",
                "OPENAI_API_KEY belum diisi pada berkas .env. Isi kunci API atau gunakan Ollama lokal / Mode Strict Retrieval (Zero-LLM).",
                detail={"strict_fallback": strict["answer"]},
            )
        enforce_rate_limit(request, bucket="llm_synthesis", limit=cfg.rate_limit_llm_per_min)
        messages = rag_svc.build_llm_messages(
            payload.question,
            hits,
            None,
            provider="openai",
            subtype_labels=dec.subtype_labels,
            expansion_terms=dec.retrieval_expansion_terms,
        )
        chunks: list[str] = []
        telemetry: dict[str, Any] = {}
        try:
            async for ev_type, ev_val in openai_client.stream_chat(
                model=model_name,
                messages=messages,
                max_tokens=450,
            ):
                if ev_type == "token":
                    chunks.append(ev_val)
                elif ev_type == "telemetry":
                    telemetry = ev_val
        except OpenAIError as exc:
            fb_answer = strict["answer"]
            verification = verify_response(
                fb_answer,
                hits,
                destination_profile=dest_profile,
                fallback_summary=fb_answer,
                question=payload.question,
                route=dec.route,
                route_reason=dec.route_reason,
                abstained=False,
                retrieval_relevance=ctx["rel_info"],
            )
            fb_telemetry = _build_strict_telemetry(
                ret_ms,
                provider="strict_fallback",
                fallback_reason=exc.code,
            )
            _log_rag_chat(
                cfg.db_path,
                payload=payload,
                provider="strict_fallback",
                model_name=model_name,
                answer=fb_answer,
                hits=hits,
                verification=verification,
                telemetry=fb_telemetry,
                effective_destination_id=ctx["effective_dest_id"],
                enabled=cfg.should_log_rag_chats,
            )
            return {
                "mode": "strict_retrieval",
                "requested_mode": payload.mode,
                "provider": "strict_fallback",
                "route": dec.route,
                "route_reason": dec.route_reason,
                "abstained": False,
                "relevance_status": verification["relevance_status"],
                "fallback_used": True,
                "fallback_reason": exc.code,
                "warning": exc.friendly_message,
                "retrieval": _build_retrieval_payload(ctx),
                "answer": fb_answer,
                "verification": verification,
                "telemetry": fb_telemetry,
            }

        raw_answer = "".join(chunks).strip()
        norm_answer, norm_meta = normalize_bracket_citations(raw_answer, hits)
        local_prefix = (
            build_hybrid_analytic_prefix(dest_profile, ds)
            if (dec.route == "hybrid_analytic_policy" and dest_profile is not None)
            else ""
        )
        answer = f"{local_prefix}{norm_answer}".strip()
        answer, _ = _ensure_subtype_disclosure(answer, dec.subtype_labels)
        ver_profile = dest_profile if local_prefix else None
        telemetry["e2e_ms"] = round(ret_ms + float(telemetry.get("gen_wall_ms") or 0.0), 2)
        verification = verify_response(
            answer,
            hits,
            destination_profile=ver_profile,
            fallback_summary=strict["answer"],
            question=payload.question,
            route=dec.route,
            route_reason=dec.route_reason,
            abstained=False,
            retrieval_relevance=ctx["rel_info"],
            raw_cited_doc_ids=norm_meta["raw_cited_doc_ids"],
            citations_normalized_count=norm_meta["citations_normalized_count"],
        )
        _log_rag_chat(
            cfg.db_path,
            payload=payload,
            provider="openai",
            model_name=model_name,
            answer=answer,
            hits=hits,
            verification=verification,
            telemetry=telemetry,
            effective_destination_id=ctx["effective_dest_id"],
            enabled=cfg.should_log_rag_chats,
        )
        return {
            "mode": payload.mode,
            "provider": "openai",
            "route": dec.route,
            "route_reason": dec.route_reason,
            "abstained": bool(verification["abstained"]),
            "relevance_status": verification["relevance_status"],
            "retrieval": _build_retrieval_payload(ctx),
            "answer": answer,
            "verification": verification,
            "telemetry": telemetry,
        }

    if not cfg.ollama_synthesis_enabled:
        raise ApiError(
            403,
            "LLM_MODE_DISABLED",
            "Mode sintesis Ollama dinonaktifkan lewat konfigurasi server (ENABLE_OLLAMA_SYNTHESIS=false). Gunakan Mode Strict Retrieval (Zero-LLM).",
            detail={"strict_fallback": strict["answer"]},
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
            "Layanan Ollama lokal tidak aktif; gunakan mode Strict Citation (Zero-LLM) atau penyedia OpenAI.",
            detail={"strict_fallback": strict["answer"]},
        )
    enforce_rate_limit(request, bucket="llm_synthesis", limit=cfg.rate_limit_llm_per_min)

    messages = rag_svc.build_llm_messages(
        payload.question,
        hits,
        dest_profile,
        provider="ollama",
        subtype_labels=dec.subtype_labels,
        expansion_terms=dec.retrieval_expansion_terms,
    )
    chunks = []
    telemetry = {}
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

    raw_answer = "".join(chunks).strip()
    answer, norm_meta = normalize_bracket_citations(raw_answer, hits, destination_profile=dest_profile)
    answer, _ = _ensure_subtype_disclosure(answer, dec.subtype_labels)
    telemetry["e2e_ms"] = round(ret_ms + float(telemetry.get("gen_wall_ms") or 0.0), 2)
    verification = verify_response(
        answer,
        hits,
        destination_profile=dest_profile,
        fallback_summary=strict["answer"],
        question=payload.question,
        route=dec.route,
        route_reason=dec.route_reason,
        abstained=False,
        retrieval_relevance=ctx["rel_info"],
        raw_cited_doc_ids=norm_meta["raw_cited_doc_ids"],
        citations_normalized_count=norm_meta["citations_normalized_count"],
    )
    _log_rag_chat(
        cfg.db_path,
        payload=payload,
        provider="ollama",
        model_name=model_name,
        answer=answer,
        hits=hits,
        verification=verification,
        telemetry=telemetry,
        effective_destination_id=ctx["effective_dest_id"],
        enabled=cfg.should_log_rag_chats,
    )
    return {
        "mode": payload.mode,
        "provider": "ollama",
        "route": dec.route,
        "route_reason": dec.route_reason,
        "abstained": bool(verification["abstained"]),
        "relevance_status": verification["relevance_status"],
        "retrieval": _build_retrieval_payload(ctx),
        "answer": answer,
        "verification": verification,
        "telemetry": telemetry,
    }


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/rag/query/stream", dependencies=[Depends(rate_limit_heavy)])
async def post_rag_query_stream(payload: RagQueryRequest, request: Request) -> StreamingResponse:
    cfg = request.app.state.settings
    if payload.mode == "slm_synthesis" and not cfg.llm_synthesis_enabled:
        raise ApiError(
            403,
            "LLM_MODE_DISABLED",
            "Mode sintesis LLM dinonaktifkan pada mode demo publik. Gunakan Mode Strict Retrieval (Zero-LLM).",
        )
    ctx = _prepare_rag_context(payload, request)
    ds = request.app.state.data_store
    ollama_mgr = request.app.state.ollama_manager
    openai_client = request.app.state.openai_client
    rag_svc = request.app.state.rag_service

    dec = ctx["decision"]
    dest_profile = ctx["dest_profile"]
    hits = ctx["hits"]
    ret_ms = ctx["ret_ms"]
    strict = ctx["strict"]

    provider = "strict_retrieval"
    model_name: str | None = None

    if ctx["abstained"]:
        provider = "relevance_gate"
    elif dec.route == "analytic_mcdm":
        provider = "local_analytic_engine"
    elif payload.mode == "slm_synthesis":
        try:
            provider, model_name = resolve_provider_and_model(cfg, payload.provider, payload.model)
        except ValueError as exc:
            raise ApiError(400, "UNSUPPORTED_SLM_MODEL", str(exc)) from exc

        if provider == "openai":
            if not cfg.openai_synthesis_enabled:
                raise ApiError(
                    403,
                    "LLM_MODE_DISABLED",
                    "Mode sintesis OpenAI dinonaktifkan lewat konfigurasi server (ENABLE_OPENAI_SYNTHESIS=false). Gunakan Mode Strict Retrieval (Zero-LLM).",
                    detail={"strict_fallback": strict["answer"]},
                )
            if not openai_client.configured:
                raise ApiError(
                    503,
                    "OPENAI_NOT_CONFIGURED",
                    "OPENAI_API_KEY belum diisi pada berkas .env. Isi kunci API atau gunakan Ollama lokal / Mode Strict Retrieval (Zero-LLM).",
                    detail={"strict_fallback": strict["answer"]},
                )
            enforce_rate_limit(request, bucket="llm_synthesis", limit=cfg.rate_limit_llm_per_min)
        else:
            if not cfg.ollama_synthesis_enabled:
                raise ApiError(
                    403,
                    "LLM_MODE_DISABLED",
                    "Mode sintesis Ollama dinonaktifkan lewat konfigurasi server (ENABLE_OLLAMA_SYNTHESIS=false). Gunakan Mode Strict Retrieval (Zero-LLM).",
                    detail={"strict_fallback": strict["answer"]},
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
                    "Layanan Ollama lokal tidak aktif; gunakan mode Strict Citation (Zero-LLM) atau penyedia OpenAI.",
                    detail={"strict_fallback": strict["answer"]},
                )
            enforce_rate_limit(request, bucket="llm_synthesis", limit=cfg.rate_limit_llm_per_min)

    async def event_stream():
        yield _sse_event(
            "retrieval",
            _build_retrieval_payload(ctx, provider=provider, model_name=model_name),
        )

        if ctx["abstained"]:
            answer = ABSTENTION_RESPONSE_TEXT
            yield _sse_event("token", {"delta": answer})
            verification = verify_response(
                answer,
                [],
                destination_profile=None,
                fallback_summary=None,
                question=payload.question,
                route=dec.route,
                route_reason=dec.route_reason,
                abstained=True,
                retrieval_relevance=ctx["rel_info"],
            )
            yield _sse_event("verification", verification)
            telemetry = _build_strict_telemetry(ret_ms, provider="relevance_gate")
            yield _sse_event("done", {"telemetry": telemetry})
            _log_rag_chat(
                cfg.db_path,
                payload=payload,
                provider="relevance_gate",
                model_name=None,
                answer=answer,
                hits=[],
                verification=verification,
                telemetry=telemetry,
                effective_destination_id=ctx["effective_dest_id"],
                enabled=cfg.should_log_rag_chats,
            )
            return

        if dec.route == "analytic_mcdm" or payload.mode == "strict_retrieval":
            answer = strict["answer"]
            yield _sse_event("token", {"delta": answer})
            verification = verify_response(
                answer,
                hits,
                destination_profile=dest_profile,
                fallback_summary=answer,
                question=payload.question,
                route=dec.route,
                route_reason=dec.route_reason,
                abstained=False,
                retrieval_relevance=ctx["rel_info"],
                extra_valid_doc_ids=ctx["extra_valid_ids"],
            )
            yield _sse_event("verification", verification)
            telemetry = _build_strict_telemetry(ret_ms, provider=provider)
            yield _sse_event("done", {"telemetry": telemetry})
            _log_rag_chat(
                cfg.db_path,
                payload=payload,
                provider=provider,
                model_name=None,
                answer=answer,
                hits=hits,
                verification=verification,
                telemetry=telemetry,
                effective_destination_id=ctx["effective_dest_id"],
                enabled=cfg.should_log_rag_chats,
            )
            return

        if provider == "openai":
            assert model_name is not None
            messages = rag_svc.build_llm_messages(
                payload.question,
                hits,
                None,
                provider="openai",
                subtype_labels=dec.subtype_labels,
                expansion_terms=dec.retrieval_expansion_terms,
            )
            local_prefix = (
                build_hybrid_analytic_prefix(dest_profile, ds)
                if (dec.route == "hybrid_analytic_policy" and dest_profile is not None)
                else ""
            )
            prefix_emitted = False
            chunks: list[str] = []
            telemetry: dict[str, Any] = {}
            try:
                async for ev_type, ev_val in openai_client.stream_chat(
                    model=model_name,
                    messages=messages,
                    max_tokens=450,
                ):
                    if ev_type == "token":
                        if local_prefix and not prefix_emitted:
                            prefix_emitted = True
                            yield _sse_event("token", {"delta": local_prefix})
                        chunks.append(ev_val)
                        yield _sse_event("token", {"delta": ev_val})
                    elif ev_type == "telemetry":
                        telemetry = ev_val

                raw_answer = "".join(chunks).strip()
                norm_answer, norm_meta = normalize_bracket_citations(raw_answer, hits)
                answer = f"{local_prefix}{norm_answer}".strip()
                answer, sub_suffix = _ensure_subtype_disclosure(answer, dec.subtype_labels)
                if sub_suffix:
                    yield _sse_event("token", {"delta": sub_suffix})
                ver_profile = dest_profile if local_prefix else None
                telemetry["e2e_ms"] = round(ret_ms + float(telemetry.get("gen_wall_ms") or 0.0), 2)
                verification = verify_response(
                    answer,
                    hits,
                    destination_profile=ver_profile,
                    fallback_summary=strict["answer"],
                    question=payload.question,
                    route=dec.route,
                    route_reason=dec.route_reason,
                    abstained=False,
                    retrieval_relevance=ctx["rel_info"],
                    raw_cited_doc_ids=norm_meta["raw_cited_doc_ids"],
                    citations_normalized_count=norm_meta["citations_normalized_count"],
                )
                if norm_meta["citations_normalized_count"] > 0:
                    verification["normalized_answer"] = answer
                yield _sse_event("verification", verification)
                yield _sse_event("done", {"telemetry": telemetry})
                _log_rag_chat(
                    cfg.db_path,
                    payload=payload,
                    provider="openai",
                    model_name=model_name,
                    answer=answer,
                    hits=hits,
                    verification=verification,
                    telemetry=telemetry,
                    effective_destination_id=ctx["effective_dest_id"],
                    enabled=cfg.should_log_rag_chats,
                )
            except OpenAIError as exc:
                fb_answer = strict["answer"]
                stream_fb = len(chunks) == 0
                yield _sse_event(
                    "error",
                    {
                        "code": exc.code,
                        "message": exc.friendly_message,
                        "fallback_mode": "strict_retrieval",
                        "fallback_summary": fb_answer,
                        "fallback_streamed": stream_fb,
                    },
                )
                if stream_fb:
                    yield _sse_event("token", {"delta": fb_answer})
                fb_ver = verify_response(
                    fb_answer,
                    hits,
                    destination_profile=dest_profile,
                    fallback_summary=fb_answer,
                    question=payload.question,
                    route=dec.route,
                    route_reason=dec.route_reason,
                    abstained=False,
                    retrieval_relevance=ctx["rel_info"],
                )
                yield _sse_event("verification", fb_ver)
                fb_tel = _build_strict_telemetry(
                    ret_ms,
                    provider="strict_fallback",
                    fallback_reason=exc.code,
                )
                yield _sse_event("done", {"telemetry": fb_tel})
                _log_rag_chat(
                    cfg.db_path,
                    payload=payload,
                    provider="strict_fallback",
                    model_name=model_name,
                    answer=fb_answer,
                    hits=hits,
                    verification=fb_ver,
                    telemetry=fb_tel,
                    effective_destination_id=ctx["effective_dest_id"],
                    enabled=cfg.should_log_rag_chats,
                )
            except Exception as exc:
                fb_answer = strict["answer"]
                yield _sse_event(
                    "error",
                    {
                        "code": "OPENAI_STREAM_ERROR",
                        "message": f"Gangguan stream OpenAI ({exc.__class__.__name__}). Beralih ke Mode Strict Retrieval.",
                        "fallback_mode": "strict_retrieval",
                        "fallback_summary": fb_answer,
                        "fallback_streamed": False,
                    },
                )
            return

        assert model_name is not None
        messages = rag_svc.build_llm_messages(
            payload.question,
            hits,
            dest_profile,
            provider="ollama",
            subtype_labels=dec.subtype_labels,
            expansion_terms=dec.retrieval_expansion_terms,
        )
        chunks = []
        telemetry = {}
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

            raw_answer = "".join(chunks).strip()
            answer, norm_meta = normalize_bracket_citations(raw_answer, hits, destination_profile=dest_profile)
            answer, sub_suffix = _ensure_subtype_disclosure(answer, dec.subtype_labels)
            if sub_suffix:
                yield _sse_event("token", {"delta": sub_suffix})
            telemetry["e2e_ms"] = round(ret_ms + float(telemetry.get("gen_wall_ms") or 0.0), 2)
            verification = verify_response(
                answer,
                hits,
                destination_profile=dest_profile,
                fallback_summary=strict["answer"],
                question=payload.question,
                route=dec.route,
                route_reason=dec.route_reason,
                abstained=False,
                retrieval_relevance=ctx["rel_info"],
                raw_cited_doc_ids=norm_meta["raw_cited_doc_ids"],
                citations_normalized_count=norm_meta["citations_normalized_count"],
            )
            if norm_meta["citations_normalized_count"] > 0:
                verification["normalized_answer"] = answer
            yield _sse_event("verification", verification)
            yield _sse_event("done", {"telemetry": telemetry})
            _log_rag_chat(
                cfg.db_path,
                payload=payload,
                provider="ollama",
                model_name=model_name,
                answer=answer,
                hits=hits,
                verification=verification,
                telemetry=telemetry,
                effective_destination_id=ctx["effective_dest_id"],
                enabled=cfg.should_log_rag_chats,
            )
        except Exception as exc:
            yield _sse_event(
                "error",
                {
                    "code": "OLLAMA_STREAM_ERROR",
                    "message": str(exc),
                    "fallback_summary": strict["answer"],
                    "fallback_streamed": False,
                },
            )

    return StreamingResponse(event_stream(), media_type="text/event-stream")
