"""Automated 28-query Kuningan SLM/OpenAI evaluation runner and scoring harness (Module 6)."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from gmaps_research.compliance import format_utc_iso

from app.config import AppSettings, is_openai_model
from app.db import get_connection
from app.services.data_loader import DataStore
from app.services.ollama_client import OllamaManager
from app.services.openai_client import OpenAIClient
from app.services.rag_service import RagService
from app.services.verifier import verify_response

ABSTENTION_PHRASES = (
    "informasi tidak ditemukan",
    "tidak ditemukan dalam korpus",
    "tidak tersedia dalam konteks",
    "tidak ada informasi yang relevan",
)


def select_benchmark_queries(all_queries: list[dict[str, Any]], smoke_limit: int) -> list[dict[str, Any]]:
    """Select all 28 queries or a stratified subset across theme_group A-D when smoke_limit > 0."""
    if smoke_limit <= 0 or smoke_limit >= len(all_queries):
        return list(all_queries)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for q in all_queries:
        buckets.setdefault(str(q.get("theme_group") or "A"), []).append(q)
    selected: list[dict[str, Any]] = []
    idx = 0
    order = sorted(buckets.keys())
    while len(selected) < smoke_limit:
        progressed = False
        for grp in order:
            if idx < len(buckets[grp]):
                selected.append(buckets[grp][idx])
                progressed = True
                if len(selected) >= smoke_limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _is_abstention(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in ABSTENTION_PHRASES)


def _compute_composite_score(agg: dict[str, Any]) -> float:
    cit_f1 = float(agg["citation_f1"])
    sem = float(agg["mean_semantic_sim"])
    adh = float(agg["bracket_adherence_rate"])
    e2e_sec = max(0.5, float(agg["mean_e2e_ms"]) / 1000.0)
    speed_score = min(1.0, 5.0 / e2e_sec)

    base = 100.0 * (0.35 * cit_f1 + 0.30 * sem + 0.15 * adh + 0.20 * speed_score)
    if float(agg["hallucinated_docid_rate"]) > 0.05:
        base -= 25.0
    if agg["max_peak_vram_mib"] is not None and float(agg["max_peak_vram_mib"]) >= 7600.0:
        base -= 25.0
    if float(agg["false_abstention_rate"]) > 0.20:
        base -= 20.0
    return round(max(0.0, min(100.0, base)), 2)


class BenchmarkRunner:
    """Executes sequential multi-model Ollama and optional OpenAI evaluation across Kuningan DMO queries."""

    def __init__(
        self,
        *,
        db_path: Path,
        data_store: DataStore,
        rag_service: RagService,
        ollama_manager: OllamaManager,
        openai_client: OpenAIClient | None = None,
        settings: AppSettings | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.data_store = data_store
        self.rag_service = rag_service
        self.ollama_manager = ollama_manager
        self.openai_client = openai_client
        self.settings = settings or AppSettings(db_path=self.db_path)

    def create_run_record(
        self,
        *,
        run_name: str,
        models: list[str],
        retrieval_modes: list[str],
        smoke_limit: int,
    ) -> tuple[str, int]:
        queries = select_benchmark_queries(self.data_store.benchmark_queries, smoke_limit)
        total_items = len(models) * len(retrieval_modes) * len(queries)
        run_id = f"RUN_{uuid.uuid4().hex[:10].upper()}"
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO slm_benchmark_runs (
                    run_id, run_name, status, models_json, retrieval_modes_json,
                    smoke_limit, total_items, completed_items, started_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    run_name,
                    "pending",
                    json.dumps(models),
                    json.dumps(retrieval_modes),
                    int(smoke_limit),
                    int(total_items),
                    0,
                    format_utc_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return run_id, total_items

    async def _run_single_query(
        self,
        *,
        run_id: str,
        model: str,
        provider: str,
        rmode: str,
        q: dict[str, Any],
    ) -> None:
        dest_id = q.get("spatial_destination_id")
        dest_profile = self.data_store.kecamatan_by_id.get(dest_id) if dest_id else None
        hits, ret_ms = self.rag_service.retrieve(
            q["query"],
            top_k=5,
            destination_id=dest_id,
            retrieval_mode=rmode,
            include_pdf_chunks=False,
        )
        hit_ids = [h["doc_id"] for h in hits]
        rel_ids = list(q.get("relevant_doc_ids") or [])
        rel_set = set(rel_ids)

        recall_at_3 = (len(set(hit_ids[:3]) & rel_set) / max(1, len(rel_set))) if rel_set else 0.0
        mrr = 0.0
        for r_idx, hid in enumerate(hit_ids[:5], start=1):
            if hid in rel_set:
                mrr = 1.0 / r_idx
                break

        messages = self.rag_service.build_llm_messages(q["query"], hits, dest_profile, provider=provider)
        chunks: list[str] = []
        telemetry: dict[str, Any] = {}

        if provider == "openai":
            if self.openai_client is None or not self.openai_client.configured:
                raise RuntimeError("OPENAI_API_KEY belum diisi untuk menjalankan benchmark OpenAI.")
            async for ev_type, ev_val in self.openai_client.stream_chat(
                model=model,
                messages=messages,
                max_tokens=450,
            ):
                if ev_type == "token":
                    chunks.append(ev_val)
                elif ev_type == "telemetry":
                    telemetry = ev_val
            ver_profile = None
        else:
            async for ev_type, ev_val in self.ollama_manager.stream_chat_unlocked(
                model=model,
                messages=messages,
                num_predict=350,
            ):
                if ev_type == "token":
                    chunks.append(ev_val)
                elif ev_type == "telemetry":
                    telemetry = ev_val
            ver_profile = dest_profile

        answer = "".join(chunks).strip()
        ver = verify_response(
            answer,
            hits,
            destination_profile=ver_profile,
        )
        cited = [c for c in ver["cited_doc_ids"] if c != "PROFIL_SPASIAL_MCDM"]
        cited_set = set(cited)
        if cited_set and rel_set:
            prec = len(cited_set & rel_set) / len(cited_set)
            rec = len(cited_set & rel_set) / len(rel_set)
            cit_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            cit_f1 = 0.0

        bracket_adh = 1 if len(ver["cited_doc_ids"]) > 0 else 0
        halluc_flag = 1 if len(ver["hallucinated_citations"]) > 0 else 0
        false_abst = 1 if (_is_abstention(answer) and bool(set(hit_ids) & rel_set)) else 0

        ref_texts = " ".join(
            self.data_store.policy_by_doc_id.get(rid, {}).get("text", "")
            for rid in rel_ids
        )
        sem_sim = self.rag_service.cosine_similarity_cpu(answer, ref_texts)

        ttft_ms = float(telemetry.get("ttft_ms") or 0.0)
        tps = float(telemetry.get("tokens_per_sec") or 0.0)
        gen_wall = float(telemetry.get("gen_wall_ms") or 0.0)
        e2e_ms = round(ret_ms + gen_wall, 2)
        peak_vram = None if provider == "openai" else telemetry.get("peak_vram_mib")
        prompt_tokens = int(telemetry.get("prompt_tokens") or telemetry.get("prompt_eval_count") or 0)
        completion_tokens = int(telemetry.get("completion_tokens") or telemetry.get("eval_count") or 0)
        total_tokens = int(telemetry.get("total_tokens") or (prompt_tokens + completion_tokens))

        self._insert_item(
            run_id=run_id,
            query_id=q["query_id"],
            provider=provider,
            model_name=model,
            retrieval_mode=rmode,
            retrieved_doc_ids=hit_ids,
            response_text=answer,
            cited_doc_ids=ver["cited_doc_ids"],
            recall_at_3=round(recall_at_3, 4),
            mrr=round(mrr, 4),
            citation_f1=round(cit_f1, 4),
            bracket_adherence=bracket_adh,
            hallucinated_docid=halluc_flag,
            false_abstention=false_abst,
            semantic_sim=sem_sim,
            ttft_ms=ttft_ms,
            tokens_per_sec=tps,
            e2e_ms=e2e_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            peak_vram_mib=peak_vram,
        )

    async def execute_run(
        self,
        run_id: str,
        *,
        models: list[str],
        retrieval_modes: list[str],
        smoke_limit: int,
    ) -> dict[str, Any]:
        queries = select_benchmark_queries(self.data_store.benchmark_queries, smoke_limit)
        self._update_run_status(run_id, status="running")
        completed = 0
        try:
            for model in models:
                provider = "openai" if is_openai_model(model, self.settings) else "ollama"
                if provider == "openai":
                    for rmode in retrieval_modes:
                        for q in queries:
                            await self._run_single_query(
                                run_id=run_id,
                                model=model,
                                provider="openai",
                                rmode=rmode,
                                q=q,
                            )
                            completed += 1
                            self._update_completed(run_id, completed)
                else:
                    async with self.ollama_manager.gpu_lock:
                        self.ollama_manager.busy_reason = f"benchmark:{run_id}"
                        try:
                            warmup_msgs = [{"role": "user", "content": "Balas satu kata: siap."}]
                            async for _ev, _val in self.ollama_manager.stream_chat_unlocked(
                                model=model,
                                messages=warmup_msgs,
                                num_predict=16,
                            ):
                                pass

                            for rmode in retrieval_modes:
                                for q in queries:
                                    await self._run_single_query(
                                        run_id=run_id,
                                        model=model,
                                        provider="ollama",
                                        rmode=rmode,
                                        q=q,
                                    )
                                    completed += 1
                                    self._update_completed(run_id, completed)

                            await self.ollama_manager.unload_model(model)
                            await asyncio.sleep(1.0)
                        finally:
                            self.ollama_manager.busy_reason = None

            summary, rec_model = self._build_summary(run_id)
            self._finish_run(run_id, status="completed", recommended_model=rec_model, summary=summary)
            return {"run_id": run_id, "status": "completed", "recommended_model": rec_model, "summary": summary}
        except Exception as exc:
            self._finish_run(run_id, status="failed", recommended_model=None, summary={}, error=str(exc))
            raise

    def _update_run_status(self, run_id: str, *, status: str) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute("UPDATE slm_benchmark_runs SET status = ? WHERE run_id = ?", (status, run_id))
            conn.commit()
        finally:
            conn.close()

    def _update_completed(self, run_id: str, completed: int) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute("UPDATE slm_benchmark_runs SET completed_items = ? WHERE run_id = ?", (completed, run_id))
            conn.commit()
        finally:
            conn.close()

    def _insert_item(self, **kwargs: Any) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO slm_benchmark_items (
                    run_id, query_id, provider, model_name, retrieval_mode, retrieved_doc_ids_json,
                    response_text, cited_doc_ids_json, recall_at_3, mrr, citation_f1,
                    bracket_adherence, hallucinated_docid, false_abstention, semantic_sim,
                    ttft_ms, tokens_per_sec, e2e_ms, prompt_tokens, completion_tokens,
                    total_tokens, peak_vram_mib, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kwargs["run_id"],
                    kwargs["query_id"],
                    kwargs["provider"],
                    kwargs["model_name"],
                    kwargs["retrieval_mode"],
                    json.dumps(kwargs["retrieved_doc_ids"]),
                    kwargs["response_text"],
                    json.dumps(kwargs["cited_doc_ids"]),
                    kwargs["recall_at_3"],
                    kwargs["mrr"],
                    kwargs["citation_f1"],
                    kwargs["bracket_adherence"],
                    kwargs["hallucinated_docid"],
                    kwargs["false_abstention"],
                    kwargs["semantic_sim"],
                    kwargs["ttft_ms"],
                    kwargs["tokens_per_sec"],
                    kwargs["e2e_ms"],
                    kwargs["prompt_tokens"],
                    kwargs["completion_tokens"],
                    kwargs["total_tokens"],
                    kwargs["peak_vram_mib"],
                    format_utc_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _build_summary(self, run_id: str) -> tuple[dict[str, Any], str | None]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM slm_benchmark_items WHERE run_id = ? ORDER BY item_id ASC",
                (run_id,),
            ).fetchall()
        finally:
            conn.close()

        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            groups.setdefault((d["model_name"], d["retrieval_mode"]), []).append(d)

        leaderboard: list[dict[str, Any]] = []
        for (model, rmode), items in groups.items():
            n = max(1, len(items))
            vrams = [float(it["peak_vram_mib"]) for it in items if it["peak_vram_mib"] is not None]
            prov = str(items[0].get("provider") or "ollama")
            agg = {
                "provider": prov,
                "model": model,
                "retrieval_mode": rmode,
                "n_queries": len(items),
                "recall_at_3": round(sum(float(it["recall_at_3"]) for it in items) / n, 4),
                "mrr": round(sum(float(it["mrr"]) for it in items) / n, 4),
                "citation_f1": round(sum(float(it["citation_f1"]) for it in items) / n, 4),
                "bracket_adherence": round(100.0 * sum(int(it["bracket_adherence"]) for it in items) / n, 2),
                "bracket_adherence_rate": sum(int(it["bracket_adherence"]) for it in items) / n,
                "hallucinated_docid_rate": round(sum(int(it["hallucinated_docid"]) for it in items) / n, 4),
                "false_abstention_rate": round(sum(int(it["false_abstention"]) for it in items) / n, 4),
                "mean_semantic_sim": round(sum(float(it["semantic_sim"]) for it in items) / n, 4),
                "mean_ttft_ms": round(sum(float(it["ttft_ms"]) for it in items) / n, 2),
                "mean_tok_s": round(sum(float(it["tokens_per_sec"]) for it in items) / n, 2),
                "mean_e2e_ms": round(sum(float(it["e2e_ms"]) for it in items) / n, 2),
                "total_prompt_tokens": sum(int(it.get("prompt_tokens") or 0) for it in items),
                "total_completion_tokens": sum(int(it.get("completion_tokens") or 0) for it in items),
                "total_tokens": sum(int(it.get("total_tokens") or 0) for it in items),
                "max_peak_vram_mib": None if prov == "openai" else (round(max(vrams), 1) if vrams else None),
            }
            agg["composite_score"] = _compute_composite_score(agg)
            leaderboard.append(agg)

        leaderboard.sort(key=lambda x: (-x["composite_score"], x["mean_e2e_ms"]))
        rec_model = leaderboard[0]["model"] if leaderboard else None
        return {"leaderboard": leaderboard}, rec_model

    def _finish_run(
        self,
        run_id: str,
        *,
        status: str,
        recommended_model: str | None,
        summary: dict[str, Any],
        error: str | None = None,
    ) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                UPDATE slm_benchmark_runs
                SET status = ?, recommended_model = ?, summary_json = ?, error_message = ?, finished_at_utc = ?
                WHERE run_id = ?
                """,
                (
                    status,
                    recommended_model,
                    json.dumps(summary, ensure_ascii=False),
                    error,
                    format_utc_iso(),
                    run_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()
