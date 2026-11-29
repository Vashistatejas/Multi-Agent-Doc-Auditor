"""Upstash Redis (REST) for LLM response caching and rate limiting.

Uses the REST API over HTTPS rather than a TCP connection, which suits
serverless functions: no connection pool to keep warm between invocations.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

import httpx

log = logging.getLogger(__name__)


def _config() -> Optional[tuple[str, str]]:
    url = os.getenv("UPSTASH_REDIS_REST_URL") or os.getenv("KV_REST_API_URL")
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN") or os.getenv("KV_REST_API_TOKEN")
    if url and token:
        return url.rstrip("/"), token
    return None


def is_configured() -> bool:
    return _config() is not None


def _command(*args: Any) -> Any:
    cfg = _config()
    if cfg is None:
        return None
    url, token = cfg
    resp = httpx.post(
        url, json=[str(a) for a in args], headers={"Authorization": f"Bearer {token}"}, timeout=5
    )
    resp.raise_for_status()
    return resp.json().get("result")


def _pipeline(commands: list[list[Any]]) -> list[Any]:
    cfg = _config()
    if cfg is None:
        return []
    url, token = cfg
    resp = httpx.post(
        f"{url}/pipeline",
        json=[[str(a) for a in c] for c in commands],
        headers={"Authorization": f"Bearer {token}"},
        timeout=5,
    )
    resp.raise_for_status()
    return [item.get("result") for item in resp.json()]


def get_json(key: str) -> Optional[Any]:
    """Return a cached value, or None on a miss or any cache failure."""
    try:
        raw = _command("GET", key)
    except Exception as exc:  # cache is an optimisation, never a hard dependency
        log.warning("cache get failed: %s", exc)
        return None
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def set_json(key: str, value: Any, ttl_seconds: int = 3600) -> None:
    try:
        _command("SET", key, json.dumps(value), "EX", ttl_seconds)
    except Exception as exc:
        log.warning("cache set failed: %s", exc)


def mget_json(keys: list[str]) -> list[Optional[Any]]:
    """Batch GET; returns None for misses (or for everything if Redis fails)."""
    if not keys or not is_configured():
        return [None] * len(keys)
    try:
        raw = _command("MGET", *keys) or []
    except Exception as exc:
        log.warning("cache mget failed: %s", exc)
        return [None] * len(keys)
    out = []
    for item in raw:
        try:
            out.append(json.loads(item) if item is not None else None)
        except (TypeError, ValueError):
            out.append(None)
    return out


def mset_json(items: dict[str, Any], ttl_seconds: int = 3600) -> None:
    if not items or not is_configured():
        return
    try:
        _pipeline([["SET", k, json.dumps(v), "EX", ttl_seconds] for k, v in items.items()])
    except Exception as exc:
        log.warning("cache mset failed: %s", exc)


def rate_limit(identifier: str, limit: int, window_seconds: int) -> tuple[bool, int]:
    """Fixed-window rate limiter. Returns (allowed, remaining).

    Fails open: if Redis is unreachable or unconfigured, requests are allowed.
    """
    if not is_configured():
        return True, limit
    window = int(time.time() // window_seconds)
    key = f"rl:{identifier}:{window}"
    try:
        count, _ = _pipeline([["INCR", key], ["EXPIRE", key, window_seconds]])
        count = int(count)
    except Exception as exc:
        log.warning("rate limit check failed: %s", exc)
        return True, limit
    return count <= limit, max(0, limit - count)


def ping() -> bool:
    try:
        return _command("PING") == "PONG"
    except Exception:
        return False
