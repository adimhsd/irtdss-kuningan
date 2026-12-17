"""Async Ollama client with single-GPU asyncio.Lock, forced model unload (keep_alive=0), and NVML VRAM telemetry."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

try:
    import pynvml

    HAS_PYNVML = True
except Exception:
    HAS_PYNVML = False


class GpuMonitor:
    """Lightweight NVML / nvidia-smi monitor for NVIDIA T1000 VRAM telemetry."""

    def __init__(self) -> None:
        self.handle = None
        self.gpu_name = "Unknown GPU"
        self.vram_total_mib = 0.0
        if HAS_PYNVML:
            try:
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                raw_name = pynvml.nvmlDeviceGetName(self.handle)
                self.gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
                self.vram_total_mib = round(mem.total / (1024 * 1024), 1)
            except Exception:
                self.handle = None

    def snapshot(self) -> dict[str, Any]:
        if self.handle is not None:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
                return {
                    "name": self.gpu_name,
                    "vram_total_mib": round(mem.total / (1024 * 1024), 1),
                    "vram_used_mib": round(mem.used / (1024 * 1024), 1),
                    "vram_free_mib": round(mem.free / (1024 * 1024), 1),
                }
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return {
                "name": parts[0],
                "vram_total_mib": float(parts[1]),
                "vram_used_mib": float(parts[2]),
                "vram_free_mib": float(parts[3]),
            }
        except Exception:
            return {
                "name": self.gpu_name,
                "vram_total_mib": self.vram_total_mib,
                "vram_used_mib": None,
                "vram_free_mib": None,
            }

    def sample_used_mib(self) -> float | None:
        return self.snapshot().get("vram_used_mib")


class OllamaManager:
    """Manages serialized access to local Ollama runtime on a single 8 GB VRAM GPU."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.gpu_lock = asyncio.Lock()
        self.gpu_monitor = GpuMonitor()
        self.active_model: str | None = None
        self.busy_reason: str | None = None

    def is_busy(self) -> bool:
        return self.gpu_lock.locked()

    async def get_status(self) -> dict[str, Any]:
        tags_url = f"{self.base_url}/api/tags"
        ps_url = f"{self.base_url}/api/ps"
        available_models: list[str] = []
        model_details: dict[str, dict[str, Any]] = {}
        loaded_models: list[str] = []
        reachable = False

        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                r_tags = await client.get(tags_url)
                r_tags.raise_for_status()
                reachable = True
                for item in r_tags.json().get("models", []):
                    name = str(item.get("name") or "")
                    if name:
                        available_models.append(name)
                        model_details[name] = item

                r_ps = await client.get(ps_url)
                if r_ps.status_code == 200:
                    loaded_models = [str(m.get("name") or "") for m in r_ps.json().get("models", []) if m.get("name")]
                    if loaded_models:
                        self.active_model = loaded_models[0]
        except Exception:
            reachable = False

        return {
            "reachable": reachable,
            "base_url": self.base_url,
            "available_models": available_models,
            "model_details": model_details,
            "loaded_models": loaded_models,
        }

    async def unload_model(self, model: str) -> None:
        """Explicitly release model VRAM via keep_alive=0 before switching."""
        if not model:
            return
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                await client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": model, "prompt": "", "keep_alive": 0},
                )
        except Exception:
            pass
        if self.active_model == model:
            self.active_model = None

    async def ensure_model_ready(self, model: str) -> None:
        status = await self.get_status()
        loaded = status.get("loaded_models", [])
        unloaded_any = False
        for lm in loaded:
            if lm != model:
                await self.unload_model(lm)
                unloaded_any = True
        if self.active_model and self.active_model != model and self.active_model not in loaded:
            await self.unload_model(self.active_model)
            unloaded_any = True
        if unloaded_any:
            await asyncio.sleep(0.6)

    async def stream_chat_unlocked(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        num_predict: int = 350,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Stream Ollama /api/chat while caller holds self.gpu_lock."""
        await self.ensure_model_ready(model)
        vram_before = self.gpu_monitor.sample_used_mib()
        peak_vram = float(vram_before or 0.0)

        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_ctx": 4096,
                "num_predict": num_predict,
            },
        }

        t0 = time.perf_counter()
        first_token_time: float | None = None
        last_gpu_poll = t0
        final_meta: dict[str, Any] = {}

        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for raw_line in resp.aiter_lines():
                    if not raw_line:
                        continue
                    obj = json.loads(raw_line)
                    msg = obj.get("message") or {}
                    content = msg.get("content") or ""
                    if content:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        yield ("token", content)

                    now = time.perf_counter()
                    if now - last_gpu_poll >= 0.15:
                        v_cur = self.gpu_monitor.sample_used_mib()
                        if v_cur is not None and v_cur > peak_vram:
                            peak_vram = v_cur
                        last_gpu_poll = now

                    if obj.get("done"):
                        final_meta = obj
                        break

        self.active_model = model
        t_end = time.perf_counter()
        v_after = self.gpu_monitor.sample_used_mib()
        if v_after is not None and v_after > peak_vram:
            peak_vram = v_after

        gen_wall_ms = (t_end - t0) * 1000.0
        ttft_ms = ((first_token_time - t0) * 1000.0) if first_token_time is not None else gen_wall_ms
        eval_count = int(final_meta.get("eval_count") or 0)
        prompt_eval_count = int(final_meta.get("prompt_eval_count") or 0)
        eval_duration_ns = int(final_meta.get("eval_duration") or 0)

        if eval_duration_ns > 0 and eval_count > 0:
            tokens_per_sec = eval_count / (eval_duration_ns / 1e9)
        elif eval_count > 0:
            decode_sec = max((gen_wall_ms - ttft_ms) / 1000.0, 1e-4)
            tokens_per_sec = eval_count / decode_sec
        else:
            tokens_per_sec = 0.0

        yield (
            "telemetry",
            {
                "provider": "ollama",
                "model": model,
                "ttft_ms": round(ttft_ms, 2),
                "gen_wall_ms": round(gen_wall_ms, 2),
                "tokens_per_sec": round(tokens_per_sec, 2),
                "prompt_eval_count": prompt_eval_count,
                "eval_count": eval_count,
                "prompt_tokens": prompt_eval_count,
                "completion_tokens": eval_count,
                "total_tokens": prompt_eval_count + eval_count,
                "peak_vram_mib": round(peak_vram, 1) if peak_vram > 0 else None,
                "vram_skipped": False,
                "vram_mode": "local_gpu",
                "vram_label": f"{round(peak_vram, 1)} MiB" if peak_vram > 0 else "-",
            },
        )
