"""Vercel Blob object storage (server side, via its REST API).

Browsers upload files straight to the bucket using a short-lived client token
issued by api/blob-upload.js; this module covers server-side reads and writes
(downloading uploads for analysis, storing JSON reports).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import httpx

BLOB_API = os.getenv("VERCEL_BLOB_API_URL", "https://blob.vercel-storage.com")
API_VERSION = "7"


def _token() -> Optional[str]:
    return os.getenv("BLOB_READ_WRITE_TOKEN")


def is_configured() -> bool:
    return bool(_token())


def _headers(extra: dict | None = None) -> dict:
    token = _token()
    if not token:
        raise RuntimeError("BLOB_READ_WRITE_TOKEN is not set")
    h = {"authorization": f"Bearer {token}", "x-api-version": API_VERSION}
    h.update(extra or {})
    return h


def put(pathname: str, data: bytes, content_type: str, random_suffix: bool = True) -> dict:
    """Upload bytes; returns {url, downloadUrl, pathname, contentType, ...}."""
    resp = httpx.put(
        f"{BLOB_API}/{pathname.lstrip('/')}",
        content=data,
        headers=_headers(
            {
                "x-content-type": content_type,
                "x-add-random-suffix": "1" if random_suffix else "0",
            }
        ),
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def is_blob_url(url: str) -> bool:
    host = httpx.URL(url).host or ""
    return host.endswith(".blob.vercel-storage.com") or host == "blob.vercel-storage.com"


def download_to(url: str, dest: Path) -> Path:
    """Download a blob into the function's writable /tmp area."""
    if not is_blob_url(url):
        # Only fetch from our own bucket: never let a client make the server
        # download arbitrary URLs (SSRF protection).
        raise ValueError("Refusing to download from a non-Vercel-Blob URL")
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"authorization": f"Bearer {_token()}"} if _token() else {}
    with httpx.stream("GET", url, headers=headers, timeout=60, follow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in r.iter_bytes():
                fh.write(chunk)
    return dest


def delete(urls: list[str]) -> None:
    resp = httpx.post(
        f"{BLOB_API}/delete", json={"urls": urls}, headers=_headers(), timeout=30
    )
    resp.raise_for_status()
