"""Conflict search within a document, LLM budget ranking, embeddings cache."""

from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from src.analysis.conflict_detector import ConflictDetector
from src.cloud import cache
from src.knowledge import embeddings
from src.knowledge.document_loader import DocumentChunk
from src.knowledge.embeddings import HashEmbedder, HuggingFaceEmbedder
from src.knowledge.vector_store import VectorStore


def chunk(doc, i, text):
    return DocumentChunk(content=text, document_id=doc, chunk_id=f"{doc}_{i}", source_file=f"{doc}.html")


@pytest.fixture
def store():
    return VectorStore(collection_name="p", embedder=HashEmbedder(128), client=QdrantClient(":memory:"))


def fake_llm(verdict: bool):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        content = (
            '{"has_conflict": true, "conflict_type": "numerical", "description": "fine differs",'
            ' "severity": "high", "confidence": 0.95}'
            if verdict
            else '{"has_conflict": false}'
        )
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_finds_conflict_within_one_document(store):
    doc = [
        chunk("policy", 0, "The penalty notice fine for unauthorised absence is 60 pounds per parent."),
        chunk("policy", 1, "School term dates are published each spring by the local authority."),
        chunk("policy", 2, "The penalty notice fine for unauthorised absence is 80 pounds per parent."),
    ]
    store.add_chunks(doc)
    client, calls = fake_llm(True)
    det = ConflictDetector(vector_store=store, client=client, model="m")
    conflicts = det.detect_conflicts(doc)
    assert conflicts, "a conflict inside a single document should be reported"
    assert conflicts[0].to_dict()["scope"] == "within_document"
    ids = {conflicts[0].chunk_a.chunk_id, conflicts[0].chunk_b.chunk_id}
    assert ids == {"policy_0", "policy_2"}


def test_skips_overlapping_neighbour_chunks(store):
    text = "Attendance must be recorded twice daily by the class teacher using the register system."
    doc = [chunk("d", 0, "Intro section. " + text), chunk("d", 1, text + " Further guidance follows.")]
    store.add_chunks(doc)
    client, calls = fake_llm(True)
    ConflictDetector(vector_store=store, client=client, model="m").detect_conflicts(doc)
    assert calls == [], "overlapping adjacent chunks must not be sent to the LLM"


def test_llm_budget_goes_to_most_similar_pairs(store, monkeypatch):
    monkeypatch.setenv("MAX_CONFLICT_PAIRS", "1")
    doc = [
        chunk("x", 0, "penalty notice fine sixty pounds parent absence"),
        chunk("x", 1, "penalty notice fine eighty pounds parent absence"),
        chunk("x", 2, "penalty notice school meals budget"),
    ]
    store.add_chunks(doc)
    client, calls = fake_llm(False)
    det = ConflictDetector(vector_store=store, client=client, model="m")
    det.detect_conflicts(doc, similarity_threshold=0.1)
    assert det.pairs_checked == 1 and det.pairs_considered >= 2
    prompt = calls[0]["messages"][0]["content"]
    assert "sixty" in prompt and "eighty" in prompt


def test_embeddings_are_cached(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    store = {}
    monkeypatch.setattr(cache, "mget_json", lambda keys: [store.get(k) for k in keys])
    monkeypatch.setattr(cache, "mset_json", lambda items, ttl_seconds=0: store.update(items))
    emb = HuggingFaceEmbedder()
    posted = []
    monkeypatch.setattr(emb, "_post", lambda batch: posted.append(batch) or [[0.1] * 3 for _ in batch])
    embeddings.reset_stats()

    emb.embed(["a", "b"])
    emb.embed(["a", "b", "c"])

    assert posted == [["a", "b"], ["c"]]
    assert embeddings.stats == {"texts": 5, "cache_hits": 2, "calls": 2}


def test_prompts_do_not_depend_on_temp_paths(store, monkeypatch):
    a1 = DocumentChunk(content="Fine is 60 pounds.", document_id="d", chunk_id="d_0", source_file="/tmp/auditor/run1/p.docx")
    a2 = DocumentChunk(content="Fine is 60 pounds.", document_id="d", chunk_id="d_0", source_file="/tmp/auditor/run2/p.docx")
    from src.knowledge.vector_store import SearchResult

    b = SearchResult(chunk_id="d_1", document_id="d", content="Fine is 80 pounds.", source_file="/tmp/auditor/run9/p.docx", similarity_score=0.9)
    client, calls = fake_llm(False)
    det = ConflictDetector(vector_store=store, client=client, model="m")
    monkeypatch.setattr(cache, "get_json", lambda k: None)  # always miss: count real calls
    det._analyse_conflict(a1, b)
    det._analyse_conflict(a2, b)
    p1, p2 = (c["messages"][0]["content"] for c in calls)
    assert p1 == p2 and "/tmp/" not in p1
