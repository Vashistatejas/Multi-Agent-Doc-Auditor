"""LLM provider layer.

All chat completions go through Groq's OpenAI-compatible endpoint. Keeping the
provider behind this module means the rest of the code never hard-codes a
vendor (cloud principle: avoid lock-in, configure via environment).
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from typing import Optional

from openai import OpenAI

from .cloud import cache

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def get_model() -> str:
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def get_base_url() -> str:
    return os.getenv("GROQ_BASE_URL", GROQ_BASE_URL)


def get_api_key(api_key: Optional[str] = None) -> str:
    # GROQ_KEY accepted as an alias for GROQ_API_KEY.
    key = api_key or os.getenv("GROQ_API_KEY") or os.getenv("GROQ_KEY")
    if not key:
        raise ValueError(
            "Groq API key is required. Set the GROQ_API_KEY environment variable."
        )
    return key


@lru_cache(maxsize=4)
def _client_for(api_key: str, base_url: str) -> OpenAI:
    # The OpenAI SDK retries 429/5xx with exponential backoff; Groq free tier
    # rate-limits aggressively, so allow more attempts than the default.
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=5, timeout=60)


def get_llm_client(api_key: Optional[str] = None) -> OpenAI:
    """OpenAI-SDK client pointed at Groq."""
    return _client_for(get_api_key(api_key), get_base_url())


def get_autogen_client(model: Optional[str] = None, api_key: Optional[str] = None):
    """AutoGen chat-completion client pointed at Groq."""
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    return OpenAIChatCompletionClient(
        model=model or get_model(),
        api_key=get_api_key(api_key),
        base_url=get_base_url(),
        # Required for non-OpenAI model names so AutoGen knows the capabilities.
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": True,
        },
    )


def json_completion(
    client: OpenAI,
    model: str,
    prompt: str,
    temperature: float = 0.1,
) -> tuple[dict, dict]:
    """Run a JSON-mode completion, with a shared Redis cache in front of it.

    Returns (parsed_json, usage). A cache hit reports zero tokens, which is how
    the cache's cost saving shows up in the stored agent metrics.
    """
    key = "llm:" + hashlib.sha256(f"{model}\n{temperature}\n{prompt}".encode()).hexdigest()
    cached = cache.get_json(key)
    if cached is not None:
        stats["cache_hits"] += 1
        return cached, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    extra = {}
    if model.startswith("openai/gpt-oss"):
        # Low reasoning effort: same verdicts on these pairwise checks with
        # ~20% fewer tokens, which matters under Groq's tokens-per-minute cap.
        extra["reasoning_effort"] = os.getenv("LLM_REASONING_EFFORT", "low")

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=temperature,
        **extra,
    )
    stats["calls"] += 1
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    stats["tokens"] += usage["total_tokens"]
    result = json.loads(response.choices[0].message.content or "{}")
    cache.set_json(key, result, ttl_seconds=7 * 24 * 3600)
    return result, usage


# Per-process counters, reset at the start of each analysis run and reported
# in the run's cloud trace (shows the cache saving in the UI).
stats = {"calls": 0, "cache_hits": 0, "tokens": 0}


def reset_stats() -> None:
    stats.update(calls=0, cache_hits=0, tokens=0)
