"""LLM layer, queue signatures, blob URL guard and API routes (all offline)."""

import base64
import hashlib
import hmac
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import llm
from src.cloud import blob, cache, queue


def test_llm_client_points_at_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    client = llm.get_llm_client()
    assert str(client.base_url).startswith("https://api.groq.com/openai/v1")


def test_llm_requires_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError):
        llm.get_api_key()


def test_json_completion_uses_cache(monkeypatch):
    store = {}
    monkeypatch.setattr(cache, "get_json", lambda k: store.get(k))
    monkeypatch.setattr(cache, "set_json", lambda k, v, ttl_seconds=0: store.__setitem__(k, v))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"has_conflict": false}'))],
        )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    r1, u1 = llm.json_completion(fake, "m", "prompt")
    r2, u2 = llm.json_completion(fake, "m", "prompt")
    assert r1 == r2 == {"has_conflict": False}
    assert u1["total_tokens"] == 15 and u2["total_tokens"] == 0
    assert len(calls) == 1
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_cache_and_rate_limit_fail_open_without_redis():
    assert cache.get_json("anything") is None
    assert cache.rate_limit("ip", 1, 60) == (True, 1)


def _sign(key: str, body: bytes, exp_offset: int = 300) -> str:
    enc = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("=")  # noqa: E731
    header = enc(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    now = int(time.time())
    claims = {
        "iss": "Upstash",
        "sub": "https://x/api/worker",
        "exp": now + exp_offset,
        "nbf": now - 1,
        "body": enc(hashlib.sha256(body).digest()),
    }
    payload = enc(json.dumps(claims).encode())
    sig = enc(hmac.new(key.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def test_qstash_signature(monkeypatch):
    monkeypatch.setenv("QSTASH_CURRENT_SIGNING_KEY", "k1")
    monkeypatch.setenv("QSTASH_NEXT_SIGNING_KEY", "k2")
    body = b'{"run_id": "1"}'
    assert queue.verify_signature(_sign("k1", body), body)
    assert queue.verify_signature(_sign("k2", body), body)
    assert not queue.verify_signature(_sign("wrong", body), body)
    assert not queue.verify_signature(_sign("k1", body), b'{"run_id": "2"}')
    assert not queue.verify_signature(_sign("k1", body, exp_offset=-600), body)
    assert not queue.verify_signature(None, body)


def test_blob_url_guard():
    assert blob.is_blob_url("https://abc.public.blob.vercel-storage.com/x.pdf")
    assert not blob.is_blob_url("https://evil.example.com/x.pdf")
    assert not blob.is_blob_url("http://169.254.169.254/latest")


@pytest.fixture
def client():
    from api.index import app

    return TestClient(app)


def test_health_reports_unconfigured_services(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["checks"]["database"] == "not_configured"
    assert body["model"] == llm.get_model()
    assert "x-request-id" in r.headers


def test_db_routes_need_database(client):
    assert client.get("/api/documents").status_code == 503


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setenv("APP_API_KEY", "secret")
    r = client.post("/api/documents", json={"filename": "a.pdf", "blob_url": "https://x"})
    assert r.status_code == 401


def test_worker_rejects_unsigned(client, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://unused")
    r = client.post("/api/worker", json={"run_id": "x"})
    assert r.status_code == 401


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setattr(cache, "rate_limit", lambda *a, **k: (False, 0))
    r = client.post("/api/search", json={"query": "penalty"})
    assert r.status_code == 429


def test_empty_summaries_are_json_serialisable():
    from qdrant_client import QdrantClient

    from src.analysis.conflict_detector import ConflictDetector
    from src.analysis.duplication_detector import DuplicationDetector
    from src.analysis.inconsistency_detector import InconsistencyDetector
    from src.knowledge.embeddings import HashEmbedder
    from src.knowledge.vector_store import VectorStore

    vs = VectorStore(collection_name="s", embedder=HashEmbedder(16), client=QdrantClient(":memory:"))
    fake = SimpleNamespace()
    json.dumps(DuplicationDetector(vector_store=vs).get_duplication_summary([]))
    json.dumps(ConflictDetector(vector_store=vs, client=fake, model="m").get_conflict_summary([]))
    json.dumps(InconsistencyDetector(vector_store=vs, client=fake, model="m").get_inconsistency_summary([]))


def test_key_aliases(monkeypatch):
    from src.knowledge.embeddings import hf_token

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_KEY", "gsk_alias")
    assert llm.get_api_key() == "gsk_alias"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_KEY", "hf_alias")
    assert hf_token() == "hf_alias"
