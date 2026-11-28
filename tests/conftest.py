"""Shared test setup: no network, no real cloud services."""

import os

# Force offline/local behaviour before any project module is imported.
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ.setdefault("GROQ_API_KEY", "test-key")
for var in (
    "QDRANT_URL",
    "DATABASE_URL",
    "POSTGRES_URL",
    "BLOB_READ_WRITE_TOKEN",
    "UPSTASH_REDIS_REST_URL",
    "KV_REST_API_URL",
    "QSTASH_TOKEN",
    "APP_API_KEY",
):
    os.environ.pop(var, None)
