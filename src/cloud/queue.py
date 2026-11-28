"""Upstash QStash: an HTTP message queue for serverless workers.

The API enqueues an analysis job and returns at once; QStash then calls
/api/worker with retries. Each delivery is signed, and the worker checks the
signature before doing any work.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Optional

import httpx


def is_configured() -> bool:
    return bool(os.getenv("QSTASH_TOKEN"))


def publish(destination_url: str, payload: dict, dedup_id: Optional[str] = None) -> dict:
    base = os.getenv("QSTASH_URL", "https://qstash.upstash.io").rstrip("/")
    headers = {
        "Authorization": f"Bearer {os.environ['QSTASH_TOKEN']}",
        "Content-Type": "application/json",
        "Upstash-Retries": os.getenv("QSTASH_RETRIES", "3"),
    }
    if dedup_id:
        # Same id within the dedup window = message is accepted only once.
        headers["Upstash-Deduplication-Id"] = dedup_id
    # Forward the deployment-protection bypass so QStash can reach preview URLs.
    bypass = os.getenv("VERCEL_AUTOMATION_BYPASS_SECRET")
    if bypass:
        headers["Upstash-Forward-x-vercel-protection-bypass"] = bypass
    resp = httpx.post(
        f"{base}/v2/publish/{destination_url}",
        content=json.dumps(payload),
        headers=headers,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def _b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _verify_with_key(token: str, key: str, body: bytes, url: Optional[str]) -> bool:
    try:
        header_b64, payload_b64, sig_b64 = token.split(".")
    except ValueError:
        return False
    expected = hmac.new(key.encode(), f"{header_b64}.{payload_b64}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(expected, _b64url_decode(sig_b64)):
        return False
    claims = json.loads(_b64url_decode(payload_b64))
    now = time.time()
    if claims.get("iss") != "Upstash":
        return False
    if claims.get("exp", 0) < now - 60 or claims.get("nbf", 0) > now + 60:
        return False
    if url and claims.get("sub") and claims["sub"].rstrip("/") != url.rstrip("/"):
        return False
    body_hash = base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode().rstrip("=")
    return claims.get("body", "").rstrip("=") == body_hash


def verify_signature(signature: Optional[str], body: bytes, url: Optional[str] = None) -> bool:
    """Verify an Upstash-Signature JWT against the current or next signing key."""
    if not signature:
        return False
    keys = [
        os.getenv("QSTASH_CURRENT_SIGNING_KEY"),
        os.getenv("QSTASH_NEXT_SIGNING_KEY"),
    ]
    return any(k and _verify_with_key(signature, k, body, url) for k in keys)
