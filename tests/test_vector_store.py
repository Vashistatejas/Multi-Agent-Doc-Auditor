"""Qdrant vector store, run against an in-memory Qdrant with the hash embedder."""

import pytest
from qdrant_client import QdrantClient

from src.knowledge.document_loader import DocumentChunk
from src.knowledge.embeddings import HashEmbedder
from src.knowledge.vector_store import VectorStore, point_id


def chunk(doc: str, i: int, text: str, section: str = "") -> DocumentChunk:
    return DocumentChunk(
        content=text,
        document_id=doc,
        chunk_id=f"{doc}_{i}",
        source_file=f"/docs/{doc}.html",
        section_title=section or None,
    )


@pytest.fixture
def store():
    return VectorStore(collection_name="test", embedder=HashEmbedder(64), client=QdrantClient(":memory:"))


def test_point_id_is_deterministic():
    assert point_id("a_1") == point_id("a_1")
    assert point_id("a_1") != point_id("a_2")


def test_add_is_idempotent(store):
    chunks = [chunk("a", 0, "penalty notice fine is 60 pounds"), chunk("a", 1, "attendance policy")]
    assert store.add_chunks(chunks) == 2
    assert store.add_chunks(chunks) == 0
    assert store.count == 2


def test_search_ranks_relevant_chunk_first(store):
    store.add_chunks(
        [
            chunk("a", 0, "penalty notice fine is 60 pounds", "Penalties"),
            chunk("b", 0, "school meals and nutrition guidance", "Meals"),
        ]
    )
    results = store.search("penalty notice fine", n_results=2)
    assert results[0].chunk_id == "a_0"
    assert results[0].section_title == "Penalties"
    assert results[0].similarity_score > results[1].similarity_score


def test_find_similar_excludes_same_document(store):
    store.add_chunks(
        [
            chunk("a", 0, "penalty notice fine is 60 pounds"),
            chunk("a", 1, "penalty notice fine is 60 pounds per parent"),
            chunk("b", 0, "penalty notice fine is 80 pounds"),
        ]
    )
    similar = store.find_similar_chunks(chunk("a", 0, "penalty notice fine is 60 pounds"))
    assert similar and all(r.document_id == "b" for r in similar)


def test_metadata_helpers_and_delete(store):
    store.add_chunks([chunk("a", 0, "x one", "Intro"), chunk("b", 0, "y two", "Scope")])
    assert store.get_topics() == ["Intro", "Scope"]
    assert store.get_source_files() == ["/docs/a.html", "/docs/b.html"]
    assert len(store.get_all_chunks()) == 2
    assert store.get_sample_content(max_samples=1)
    assert store.delete_document("a") == 1
    assert store.count == 1
    store.clear()
    assert store.count == 0
