"""Async OpenAI (ChatGPT API) SSE streaming client with safe error handling and token telemetry."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx


class OpenAIError(Exception):
    """Sanitized upstream OpenAI error carrying an Indonesian user-friendly message."""

    def __init__(
        self,
        code: str,
        status_code: int | None,
        friendly_message: str,
    ) -> None:
        super().__init__(friendly_message)
        self.code = code
        self.status_code = status_code
        self.friendly_message = friendly_message


class OpenAIClient:
    """Streams Chat Completions SSE from OpenAI-compatible endpoints without exposing API keys."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini",
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.base_url = (base_url or "https://api.openai.com/v1").strip().rstrip("/")
        self.default_model = (default_model or "gpt-4o-mini").strip()
        self.timeout_s = max(5.0, float(timeout_s or 60.0))
        self.transport = transport

    def __repr__(self) -> str:
        return (
            f"OpenAIClient(base_url={self.base_url!r}, "
            f"default_model={self.default_model!r}, configured={self.configured})"
        )

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def _map_http_error(self, status_code: int) -> OpenAIError:
        if status_code in {401, 403}:
            return OpenAIError(
                code="OPENAI_AUTH_ERROR",
                status_code=status_code,
                friendly_message=(
                    f"Autentikasi OpenAI ditolak (HTTP {status_code}). "
                    "Periksa kembali OPENAI_API_KEY di berkas .env. "
                    "Sistem otomatis beralih ke Mode Strict Retrieval (Zero-LLM)."
                ),
            )
        if status_code == 429:
            return OpenAIError(
                code="OPENAI_RATE_LIMIT",
                status_code=429,
                friendly_message=(
                    "Batas kuota atau laju permintaan OpenAI tercapai (HTTP 429). "
                    "Coba lagi beberapa saat lagi atau periksa kuota akun OpenAI Anda. "
                    "Sistem otomatis beralih ke Mode Strict Retrieval (Zero-LLM)."
                ),
            )
        return OpenAIError(
            code="OPENAI_UPSTREAM_ERROR",
            status_code=status_code,
            friendly_message=(
                f"Layanan OpenAI mengembalikan galat HTTP {status_code}. "
                "Sistem otomatis beralih ke Mode Strict Retrieval (Zero-LLM)."
            ),
        )

    async def stream_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 450,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Stream OpenAI /chat/completions SSE chunks and yield ('token', str) then ('telemetry', dict)."""
        if not self.configured:
            raise OpenAIError(
                code="OPENAI_NOT_CONFIGURED",
                status_code=503,
                friendly_message=(
                    "OPENAI_API_KEY belum diisi pada berkas .env. "
                    "Isi kunci API atau gunakan Mode Strict Retrieval (Zero-LLM)."
                ),
            )

        chosen_model = (model or self.default_model).strip()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if chosen_model.startswith(("o1", "o3", "o4")):
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["temperature"] = 0.0
            payload["max_tokens"] = max_tokens

        t0 = time.perf_counter()
        first_token_time: float | None = None
        usage: dict[str, Any] = {}
        emitted_chars = 0

        timeout = httpx.Timeout(self.timeout_s, connect=min(15.0, self.timeout_s))
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self.transport) as client:
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code != 200:
                        await resp.aread()
                        raise self._map_http_error(resp.status_code)

                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]

                        choices = chunk.get("choices") or []
                        if choices:
                            delta = (choices[0] or {}).get("delta") or {}
                            content = delta.get("content") or ""
                            if content:
                                if first_token_time is None:
                                    first_token_time = time.perf_counter()
                                emitted_chars += len(content)
                                yield ("token", content)
        except OpenAIError:
            raise
        except httpx.TimeoutException as exc:
            raise OpenAIError(
                code="OPENAI_TIMEOUT",
                status_code=504,
                friendly_message=(
                    f"Permintaan ke OpenAI melebihi batas waktu ({self.timeout_s:.0f} detik). "
                    "Sistem otomatis beralih ke Mode Strict Retrieval (Zero-LLM)."
                ),
            ) from exc
        except httpx.HTTPError as exc:
            raise OpenAIError(
                code="OPENAI_UPSTREAM_ERROR",
                status_code=502,
                friendly_message=(
                    f"Koneksi ke layanan OpenAI gagal ({exc.__class__.__name__}). "
                    "Sistem otomatis beralih ke Mode Strict Retrieval (Zero-LLM)."
                ),
            ) from exc

        t_end = time.perf_counter()
        gen_wall_ms = (t_end - t0) * 1000.0
        ttft_ms = ((first_token_time - t0) * 1000.0) if first_token_time is not None else gen_wall_ms

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        if completion_tokens > 0:
            decode_sec = max((gen_wall_ms - ttft_ms) / 1000.0, 1e-3)
            tokens_per_sec = completion_tokens / decode_sec
        elif emitted_chars > 0:
            decode_sec = max((gen_wall_ms - ttft_ms) / 1000.0, 1e-3)
            approx_tokens = max(1, round(emitted_chars / 4))
            tokens_per_sec = approx_tokens / decode_sec
        else:
            tokens_per_sec = 0.0

        yield (
            "telemetry",
            {
                "provider": "openai",
                "model": chosen_model,
                "ttft_ms": round(ttft_ms, 2),
                "gen_wall_ms": round(gen_wall_ms, 2),
                "tokens_per_sec": round(tokens_per_sec, 2),
                "prompt_eval_count": prompt_tokens,
                "eval_count": completion_tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "peak_vram_mib": None,
                "vram_skipped": True,
                "vram_mode": "cloud_api_skipped",
                "vram_label": "Dilewati (Cloud API)",
            },
        )
