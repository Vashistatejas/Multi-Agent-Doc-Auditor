"""Vector store backed by Qdrant.

- Cloud: Qdrant Cloud when QDRANT_URL / QDRANT_API_KEY are set (managed,
  survives serverless cold starts).
- Local: an on-disk embedded Qdrant at ./qdrant_local otherwise.

The public interface matches the earlier ChromaDB version, so the detectors
and agents did not change.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Optional

from qdrant_client import QdrantClient, models

from .document_loader import DocumentChunk
from .embeddings import Embedder, get_embedder


@dataclass
class SearchResult:
    """Represents a search result from the vector store."""

    chunk_id: str
    document_id: str
    content: str
    source_file: str
    similarity_score: float
    page_number: Optional[int] = None
    section_title: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "content": self.content,
            "source_file": self.source_file,
            "similarity_score": self.similarity_score,
            "page_number": self.page_number,
            "section_title": self.section_title,
        }


def point_id(chunk_id: str) -> str:
    """Deterministic point id, so re-ingesting a document is idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _to_result(point) -> SearchResult:
    p = point.payload or {}
    page = p.get("page_number", -1)
    return SearchResult(
        chunk_id=p.get("chunk_id", str(point.id)),
        document_id=p.get("document_id", ""),
        content=p.get("content", ""),
        source_file=p.get("source_file", ""),
        similarity_score=float(getattr(point, "score", 0.0) or 0.0),
        page_number=page if page not in (-1, None) else None,
        section_title=p.get("section_title") or None,
    )


class VectorStore:
    """Qdrant-based vector store for document embeddings."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedder: Optional[Embedder] = None,
        client: Optional[QdrantClient] = None,
    ):
        self.collection_name = collection_name or os.getenv(
            "QDRANT_COLLECTION", "knowledge_base"
        )
        self.embedder = embedder or get_embedder()

        if client is not None:
            self.client = client
            self.location = "injected"
        elif os.getenv("QDRANT_URL"):
            self.client = QdrantClient(
                url=os.environ["QDRANT_URL"],
                api_key=os.getenv("QDRANT_API_KEY"),
                timeout=30,
            )
            self.location = os.environ["QDRANT_URL"]
        else:
            path = persist_directory or os.getenv("QDRANT_LOCAL_PATH", "./qdrant_local")
            self.client = QdrantClient(path=path)
            self.location = path

        self._ensure_collection()

    # ------------------------------------------------------------------ setup
    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.embedder.dimension, distance=models.Distance.COSINE
            ),
        )
        # Payload indexes make metadata filters fast (and are required for
        # filtered search on Qdrant Cloud clusters with strict mode on).
        if self.location.startswith(("http:", "https:")):
            self._create_payload_indexes()

    def _create_payload_indexes(self) -> None:
        for field in ("document_id", "source_file"):
            try:
                self.client.create_payload_index(
                    self.collection_name, field, models.PayloadSchemaType.KEYWORD
                )
            except Exception:
                pass  # local mode ignores payload indexes

    # ------------------------------------------------------------------ write
    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Add document chunks; returns how many were new."""
        if not chunks:
            return 0

        ids = [point_id(c.chunk_id) for c in chunks]
        existing = {
            str(p.id)
            for p in self.client.retrieve(self.collection_name, ids=ids, with_payload=False)
        }
        new = [(pid, c) for pid, c in zip(ids, chunks) if pid not in existing]
        if not new:
            return 0

        vectors = self.embedder.embed([c.content for _, c in new])
        points = [
            models.PointStruct(
                id=pid,
                vector=vec,
                payload={
                    "chunk_id": c.chunk_id,
                    "document_id": c.document_id,
                    "source_file": c.source_file,
                    "page_number": c.page_number or -1,
                    "section_title": c.section_title or "",
                    "content": c.content,
                },
            )
            for (pid, c), vec in zip(new, vectors)
        ]
        for i in range(0, len(points), 64):
            self.client.upsert(self.collection_name, points=points[i : i + 64], wait=True)
        return len(points)

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to a document."""
        flt = models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
        )
        n = self.client.count(self.collection_name, count_filter=flt, exact=True).count
        if n:
            self.client.delete(self.collection_name, points_selector=models.FilterSelector(filter=flt))
        return n

    def clear(self) -> None:
        """Clear all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self._ensure_collection()

    # ------------------------------------------------------------------- read
    def _query(self, vector: list[float], limit: int, flt: Optional[models.Filter] = None):
        return self.client.query_points(
            self.collection_name,
            query=vector,
            limit=limit,
            query_filter=flt,
            with_payload=True,
        ).points

    def search(
        self,
        query: str,
        n_results: int = 10,
        filter_document_id: Optional[str] = None,
    ) -> list[SearchResult]:
        """Semantic search for chunks similar to a text query."""
        flt = None
        if filter_document_id:
            flt = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=filter_document_id)
                    )
                ]
            )
        vector = self.embedder.embed([query])[0]
        return [_to_result(p) for p in self._query(vector, n_results, flt)]

    def _vector_for(self, chunk: DocumentChunk) -> list[float]:
        # Reuse the stored vector when the chunk is already indexed: saves an
        # embedding API call per chunk on repeat analyses.
        found = self.client.retrieve(
            self.collection_name, ids=[point_id(chunk.chunk_id)], with_vectors=True
        )
        if found and found[0].vector is not None:
            return list(found[0].vector)
        return self.embedder.embed([chunk.content])[0]

    def find_similar_chunks(
        self,
        chunk: DocumentChunk,
        n_results: int = 5,
        exclude_same_document: bool = True,
    ) -> list[SearchResult]:
        """Find chunks similar to a given chunk."""
        flt = None
        if exclude_same_document:
            flt = models.Filter(
                must_not=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=chunk.document_id)
                    )
                ]
            )
        points = self._query(self._vector_for(chunk), n_results + 1, flt)
        results = [_to_result(p) for p in points]
        return [r for r in results if r.chunk_id != chunk.chunk_id][:n_results]

    def _scroll_payloads(self) -> list:
        records, offset = [], None
        while True:
            batch, offset = self.client.scroll(
                self.collection_name, limit=256, offset=offset, with_payload=True
            )
            records.extend(batch)
            if offset is None:
                return records

    def get_all_chunks(self) -> list[dict]:
        """Retrieve all chunks from the collection."""
        out = []
        for rec in self._scroll_payloads():
            p = rec.payload or {}
            out.append(
                {
                    "chunk_id": p.get("chunk_id", str(rec.id)),
                    "content": p.get("content", ""),
                    "metadata": {
                        "document_id": p.get("document_id", ""),
                        "source_file": p.get("source_file", ""),
                        "page_number": p.get("page_number", -1),
                        "section_title": p.get("section_title", ""),
                    },
                }
            )
        return out

    @property
    def count(self) -> int:
        """Return the number of chunks in the collection."""
        return self.client.count(self.collection_name, exact=True).count

    def get_topics(self) -> list[str]:
        """Unique section titles (topics) in the knowledge base."""
        return sorted(
            {
                (r.payload or {}).get("section_title", "").strip()
                for r in self._scroll_payloads()
            }
            - {""}
        )

    def get_source_files(self) -> list[str]:
        """Unique source files in the knowledge base."""
        return sorted(
            {
                (r.payload or {}).get("source_file", "").strip()
                for r in self._scroll_payloads()
            }
            - {""}
        )

    def get_sample_content(self, max_samples: int = 5, max_length: int = 100) -> list[str]:
        """Sample content snippets for topic discovery."""
        documents = [(r.payload or {}).get("content", "") for r in self._scroll_payloads()]
        if not documents:
            return []
        samples = []
        step = max(1, len(documents) // max_samples)
        for content in documents[::step]:
            if len(samples) >= max_samples:
                break
            if not content:
                continue
            snippet = content[:max_length].strip()
            if len(content) > max_length:
                last_space = snippet.rfind(" ")
                if last_space > max_length // 2:
                    snippet = snippet[:last_space]
                snippet += "..."
            samples.append(snippet)
        return samples

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False
