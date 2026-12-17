"""Standalone CLI runner for Module 6 SLM & OpenAI benchmark on Kuningan 28 DMO queries."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

os.environ.setdefault("UV_CACHE_DIR", r"D:\OpenBot-Cache\uv")
os.environ.setdefault("HF_HOME", r"D:\OpenBot-Cache\huggingface")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\OpenBot-Cache\huggingface\hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", r"D:\OpenBot-Cache\torch")
os.environ.setdefault("OLLAMA_MODELS", r"D:\OpenBot-Cache\ollama")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import AppSettings, is_openai_model
from app.db import init_db, seed_baseline_snapshot
from app.services.benchmark_runner import BenchmarkRunner
from app.services.data_loader import DataStore
from app.services.ollama_client import OllamaManager
from app.services.openai_client import OpenAIClient
from app.services.rag_service import RagService


async def _run_async(args: argparse.Namespace) -> int:
    cfg = AppSettings()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    needs_openai = any(is_openai_model(m, cfg) for m in models)
    needs_ollama = any(not is_openai_model(m, cfg) for m in models)

    init_db(cfg.db_path)
    data_store = DataStore(cfg.toolkit_root)
    seed_baseline_snapshot(cfg.db_path, data_store)

    load_rerank = "hybrid_rerank" in modes
    rag_service = RagService(
        data_store,
        load_reranker_eager=load_rerank,
        db_path=cfg.db_path,
        vector_index_dir=cfg.resolved_vector_index_dir,
    )
    ollama = OllamaManager(cfg.ollama_base_url)
    openai_client = OpenAIClient(
        api_key=cfg.openai_api_key,
        base_url=cfg.openai_base_url,
        default_model=cfg.openai_model,
        timeout_s=cfg.openai_timeout_s,
    )

    if needs_ollama:
        status = await ollama.get_status()
        if not status["reachable"]:
            print(f"ERROR: Ollama tidak dapat diakses di {cfg.ollama_base_url}")
            return 2

    if needs_openai:
        if not openai_client.configured:
            print("ERROR: OPENAI_API_KEY belum diisi pada berkas .env untuk model pembanding OpenAI.")
            return 3
        print("PERINGATAN BIAYA: Model OpenAI menggunakan panggilan API berbayar per token (hanya korpus publik dikirim).")

    runner = BenchmarkRunner(
        db_path=cfg.db_path,
        data_store=data_store,
        rag_service=rag_service,
        ollama_manager=ollama,
        openai_client=openai_client,
        settings=cfg,
    )
    run_id, total_items = runner.create_run_record(
        run_name=args.run_name,
        models=models,
        retrieval_modes=modes,
        smoke_limit=args.smoke,
    )
    print(f"Memulai benchmark {run_id}: {total_items} item (models={models}, modes={modes}, smoke={args.smoke})")
    res = await runner.execute_run(
        run_id,
        models=models,
        retrieval_modes=modes,
        smoke_limit=args.smoke,
    )
    print(f"\nSelesai: {res['run_id']} | Rekomendasi MVP: {res['recommended_model']}")
    print("Provider | Model | Mode | N | R@3 | CitF1 | ExactF1 | RawAdh% | Adh% | Halluc | FalseAbst | TTFT(ms) | tok/s | E2E(ms) | Tokens | VRAM(MiB) | Score")
    for row in res["summary"].get("leaderboard", []):
        vram_txt = "Dilewati" if row.get("provider") == "openai" else str(row["max_peak_vram_mib"])
        print(
            f"{row.get('provider', 'ollama')} | {row['model']} | {row['retrieval_mode']} | {row['n_queries']} | "
            f"{row['recall_at_3']:.3f} | {row['citation_f1']:.3f} | {row.get('exact_citation_f1', 0.0):.3f} | "
            f"{row.get('raw_bracket_adherence', row['bracket_adherence']):.1f}% ({row.get('raw_bracket_adherence_rate', 0.0):.3f}) | "
            f"{row['bracket_adherence']:.1f}% ({row.get('bracket_adherence_rate', 0.0):.3f}) | "
            f"{row['hallucinated_docid_rate']:.3f} | {row['false_abstention_rate']:.3f} | "
            f"{row['mean_ttft_ms']:.1f} | {row['mean_tok_s']:.1f} | "
            f"{row['mean_e2e_ms']:.1f} | {row.get('total_tokens', 0)} | {vram_txt} | {row['composite_score']:.2f}"
        )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IRTDSS Kuningan SLM & OpenAI Benchmark.")
    parser.add_argument("--smoke", type=int, default=0, help="Batas jumlah kueri uji asap (0 = semua 28 kueri)")
    parser.add_argument("--models", type=str, default="qwen2.5:1.5b,qwen2.5:3b,llama3.2:3b,qwen2.5:7b")
    parser.add_argument("--modes", type=str, default="hybrid,hybrid_rerank")
    parser.add_argument("--run-name", type=str, default="Kuningan SLM Eval")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_async(args)))


if __name__ == "__main__":
    main()
