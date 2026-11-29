"""Embedding providers.

Groq serves chat models only, so embeddings come from elsewhere. The model is
BAAI/bge-small-en-v1.5 (384 dims), the BGE family named in the project report.

- fastembed (default): runs the ONNX model inside the serverless function. No
  account or key; the model files are fetched once per cold start from the
  public Hugging Face hub into /tmp.
- huggingface: Hugging Face Inference API (needs HF_TOKEN and inference credits).
- hash: deterministic offline embedder for tests and CI only (no semantics).

Both real providers sit behind the same Redis cache, so repeated text (re-uploads,
repeated searches) is never embedded twice.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
import time
from typing import Protocol

import httpx

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_HF_MODEL = DEFAULT_MODEL
HF_ROUTER = "https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"


def _point_caches_to_tmp() -> str:
    """Serverless filesystems are read-only except /tmp: send HF caches there."""
    tmp = tempfile.gettempdir()
    os.environ.setdefault("HF_HOME", os.path.join(tmp, "hf"))
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(tmp, "hf", "hub"))
    os.environ.setdefault("HF_XET_CACHE", os.path.join(tmp, "hf", "xet"))
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tmp, "cache"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    return tmp


if os.getenv("VERCEL"):
    _point_caches_to_tmp()


def hf_token() -> str | None:
    """HF_TOKEN, or the HF_KEY / HUGGINGFACE_API_KEY aliases."""
    return os.getenv("HF_TOKEN") or os.getenv("HF_KEY") or os.getenv("HUGGINGFACE_API_KEY")


class Embedder(Protocol):
    dimension: int
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class CachedEmbedder:
    """Shared Redis cache in front of a provider's `_embed_batch`."""

    name: str
    dimension: int
    batch_size: int = 32

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:
        from ..cloud import cache

        keys = [
            "emb:" + hashlib.sha256(f"{self.name}\n{t}".encode()).hexdigest() for t in texts
        ]
        vectors: list[list[float] | None] = cache.mget_json(keys)
        misses = [i for i, v in enumerate(vectors) if v is None]
        stats["texts"] += len(texts)
        stats["cache_hits"] += len(texts) - len(misses)

        fresh: dict[str, list[float]] = {}
        for start in range(0, len(misses), self.batch_size):
            batch = misses[start : start + self.batch_size]
            stats["calls"] += 1
            for i, vec in zip(batch, self._embed_batch([texts[i] for i in batch])):
                vec = [round(float(x), 6) for x in vec]
                vectors[i] = vec
                fresh[keys[i]] = vec
        cache.mset_json(fresh, ttl_seconds=30 * 24 * 3600)
        return vectors  # type: ignore[return-value]


class FastEmbedEmbedder(CachedEmbedder):
    """bge-small-en-v1.5 via ONNX Runtime, inside the function process."""

    _model = None  # one loaded model per warm function instance

    def __init__(self, model: str | None = None):
        self.name = model or os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
        self.dimension = int(os.getenv("EMBEDDING_DIM", "384"))
        self.provider = "fastembed"

    def _load(self):
        cls = type(self)
        if cls._model is None:
            # /tmp is the only writable path on Vercel. huggingface_hub also
            # writes lock/xet cache files under HF_HOME (default ~/.cache), so
            # point every cache there *before* the library is imported.
            tmp = _point_caches_to_tmp()
            from fastembed import TextEmbedding

            cache_dir = os.getenv("FASTEMBED_CACHE_DIR", os.path.join(tmp, "fastembed"))
            cls._model = TextEmbedding(model_name=self.name, cache_dir=cache_dir)
        return cls._model

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._load().embed(texts, batch_size=self.batch_size)]


class HuggingFaceEmbedder(CachedEmbedder):
    """Hugging Face Inference API."""

    def __init__(self, model: str | None = None, token: str | None = None, batch_size: int = 32):
        self.name = model or os.getenv("HF_EMBEDDING_MODEL", DEFAULT_HF_MODEL)
        self.token = token or hf_token()
        if not self.token:
            raise ValueError("HF_TOKEN is required for Hugging Face embeddings.")
        self.url = os.getenv("HF_EMBEDDING_URL") or HF_ROUTER.format(model=self.name)
        self.dimension = int(os.getenv("EMBEDDING_DIM", "384"))
        self.batch_size = batch_size
        self.provider = "huggingface"

    def _post(self, batch: list[str]) -> list[list[float]]:
        for attempt in range(5):
            resp = httpx.post(
                self.url,
                headers={"Authorization": f"Bearer {self.token}"},
                json={"inputs": batch, "options": {"wait_for_model": True}},
                timeout=60,
            )
            # 503 = model cold-starting, 429 = rate limited: back off and retry.
            if resp.status_code in (429, 503) and attempt < 4:
                time.sleep(2**attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("unreachable")

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._post(texts)


class HashEmbedder:
    """Bag-of-words hashing embedder; offline, deterministic, test-only."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.name = "hash"
        self.provider = "hash"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dimension
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % self.dimension] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


# Per-process counters for the run's cloud trace.
stats = {"texts": 0, "cache_hits": 0, "calls": 0}


def reset_stats() -> None:
    stats.update(texts=0, cache_hits=0, calls=0)


def provider_name() -> str:
    return os.getenv("EMBEDDING_PROVIDER", "fastembed").lower()


def get_embedder() -> Embedder:
    provider = provider_name()
    if provider == "hash":
        return HashEmbedder(int(os.getenv("EMBEDDING_DIM", "384")))
    if provider == "huggingface":
        return HuggingFaceEmbedder()
    return FastEmbedEmbedder()
