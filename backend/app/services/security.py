"""Public security helpers: admin token lock, per-IP sliding-window rate limiter, and proxy IP resolution."""

from __future__ import annotations

import math
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from fastapi import Request

from app.schemas import ApiError

_TRUSTED_LOCAL_PROXIES = frozenset({"", "127.0.0.1", "::1", "localhost", "testclient"})


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of evaluating one request against a sliding-window bucket."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by (bucket, client_ip)."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        max_keys: int = 8192,
    ) -> None:
        self._clock = clock or time.monotonic
        self._max_keys = max(64, int(max_keys))
        self._lock = threading.Lock()
        self._events: dict[tuple[str, str], deque[float]] = {}

    def reset(self) -> None:
        """Clear all recorded request timestamps."""
        with self._lock:
            self._events.clear()

    def _evict_stale(self, now: float, window_seconds: int) -> None:
        cutoff = now - float(window_seconds)
        empty_keys: list[tuple[str, str]] = []
        for key, dq in self._events.items():
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                empty_keys.append(key)
        for key in empty_keys:
            self._events.pop(key, None)

        if len(self._events) > self._max_keys:
            # Drop keys with the oldest latest-activity timestamp to bound memory.
            victims = sorted(
                self._events.items(),
                key=lambda item: item[1][-1] if item[1] else 0.0,
            )[: max(1, len(self._events) - self._max_keys)]
            for victim_key, _ in victims:
                self._events.pop(victim_key, None)

    def check(
        self,
        bucket: str,
        client_ip: str,
        *,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        """Record request if under limit; otherwise return denied decision with Retry-After."""
        win = max(1, int(window_seconds))
        if limit <= 0:
            return RateLimitDecision(
                allowed=True,
                limit=0,
                remaining=0,
                reset_after_seconds=win,
                retry_after_seconds=0,
            )

        now = float(self._clock())
        cutoff = now - float(win)
        key = (str(bucket), str(client_ip or "unknown"))

        with self._lock:
            if len(self._events) > self._max_keys:
                self._evict_stale(now, win)

            dq = self._events.get(key)
            if dq is None:
                dq = deque()
                self._events[key] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                oldest = dq[0]
                retry_after = max(1, int(math.ceil((oldest + float(win)) - now)))
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_after_seconds=retry_after,
                    retry_after_seconds=retry_after,
                )

            dq.append(now)
            oldest = dq[0]
            reset_after = max(1, int(math.ceil((oldest + float(win)) - now)))
            remaining = max(0, int(limit) - len(dq))
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_after_seconds=reset_after,
                retry_after_seconds=0,
            )


def get_client_ip(request: Request, *, trust_proxy_headers: bool = True) -> str:
    """Resolve client IP safely, trusting X-Real-IP / X-Forwarded-For only behind local proxy or TestClient."""
    direct_ip = (request.client.host if request.client else "").strip()
    if trust_proxy_headers and direct_ip in _TRUSTED_LOCAL_PROXIES:
        x_real_ip = (request.headers.get("X-Real-IP") or "").strip()
        if x_real_ip:
            return x_real_ip
        x_forwarded_for = (request.headers.get("X-Forwarded-For") or "").strip()
        if x_forwarded_for:
            first_hop = x_forwarded_for.split(",", 1)[0].strip()
            if first_hop:
                return first_hop
    return direct_ip or "unknown"


def require_admin_token(request: Request) -> None:
    """FastAPI dependency locking admin/write endpoints with X-Admin-Token against ADMIN_TOKEN."""
    cfg = request.app.state.settings
    expected = (cfg.admin_token or "").strip()
    if not expected:
        raise ApiError(
            status_code=403,
            code="ADMIN_TOKEN_NOT_CONFIGURED",
            message="Endpoint admin terkunci karena ADMIN_TOKEN belum dikonfigurasi pada server.",
        )

    provided = (request.headers.get("X-Admin-Token") or "").strip()
    if not provided or not secrets.compare_digest(provided, expected):
        raise ApiError(
            status_code=403,
            code="ADMIN_FORBIDDEN",
            message=(
                "Akses ditolak. Sertakan header X-Admin-Token yang valid untuk "
                "endpoint admin atau operasi tulis."
            ),
        )


def enforce_rate_limit(
    request: Request,
    *,
    bucket: str,
    limit: int,
    window_seconds: int | None = None,
) -> RateLimitDecision:
    """Check sliding-window limit on app.state.rate_limiter and raise HTTP 429 on excess."""
    cfg = request.app.state.settings
    win = max(1, int(window_seconds if window_seconds is not None else cfg.rate_limit_window_seconds))
    if not cfg.rate_limit_enabled or limit <= 0:
        return RateLimitDecision(
            allowed=True,
            limit=max(0, int(limit)),
            remaining=max(0, int(limit)),
            reset_after_seconds=win,
            retry_after_seconds=0,
        )

    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowRateLimiter()
        request.app.state.rate_limiter = limiter

    client_ip = get_client_ip(request, trust_proxy_headers=cfg.trust_proxy_headers)
    decision = limiter.check(bucket, client_ip, limit=limit, window_seconds=win)
    if not decision.allowed:
        raise ApiError(
            status_code=429,
            code="RATE_LIMIT_EXCEEDED",
            message=(
                f"Batas permintaan tercapai ({decision.limit} permintaan per {win} detik per IP). "
                f"Silakan coba lagi dalam {decision.retry_after_seconds} detik."
            ),
            detail={
                "bucket": bucket,
                "limit": decision.limit,
                "window_seconds": win,
                "retry_after_seconds": decision.retry_after_seconds,
            },
            headers={
                "Retry-After": str(decision.retry_after_seconds),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(decision.reset_after_seconds),
            },
        )
    return decision


def rate_limit_heavy(request: Request) -> None:
    """Dependency protecting heavy compute/retrieval API endpoints per client IP."""
    cfg = request.app.state.settings
    enforce_rate_limit(request, bucket="heavy_api", limit=cfg.rate_limit_heavy_per_min)


def rate_limit_llm(request: Request) -> None:
    """Dependency applying strict per-IP throttling before LLM synthesis calls."""
    cfg = request.app.state.settings
    enforce_rate_limit(request, bucket="llm_synthesis", limit=cfg.rate_limit_llm_per_min)
