"""Conflict detection using LLM analysis."""

import os
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from openai import OpenAI

from ..llm import get_llm_client, get_model, json_completion

from ..knowledge.document_loader import DocumentChunk
from ..knowledge.vector_store import VectorStore, SearchResult


class ConflictSeverity(Enum):
    """Severity levels for detected conflicts."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Conflict:
    """Represents a detected conflict between document chunks."""

    chunk_a: DocumentChunk
    chunk_b: SearchResult
    conflict_type: str
    description: str
    severity: ConflictSeverity
    confidence: float
    recommendation: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "chunk_a": {
                "chunk_id": self.chunk_a.chunk_id,
                "document_id": self.chunk_a.document_id,
                "source_file": self.chunk_a.source_file,
                "content": self.chunk_a.content[:300] + "..."
                if len(self.chunk_a.content) > 300
                else self.chunk_a.content,
                "section_title": self.chunk_a.section_title,
            },
            "chunk_b": {
                "chunk_id": self.chunk_b.chunk_id,
                "document_id": self.chunk_b.document_id,
                "source_file": self.chunk_b.source_file,
                "content": self.chunk_b.content[:300] + "..."
                if len(self.chunk_b.content) > 300
                else self.chunk_b.content,
                "section_title": self.chunk_b.section_title,
            },
            "scope": "within_document"
            if self.chunk_a.document_id == self.chunk_b.document_id
            else "cross_document",
            "conflict_type": self.conflict_type,
            "description": self.description,
            "severity": self.severity.value,
            "confidence": round(self.confidence, 2),
            "recommendation": self.recommendation,
        }

    def __str__(self) -> str:
        return (
            f"Conflict [{self.severity.value.upper()}] - {self.conflict_type}\n"
            f"  Description: {self.description}\n"
            f"  Between: {self.chunk_a.source_file} <-> {self.chunk_b.source_file}\n"
            f"  Confidence: {self.confidence:.0%}"
        )


CONFLICT_ANALYSIS_PROMPT = """You are an expert document analyst specializing in identifying conflicts and contradictions in guidance documents.

Analyse the following two text passages and determine if there are any conflicts, contradictions, or inconsistencies between them.

PASSAGE A (from {source_a}):
{content_a}

PASSAGE B (from {source_b}):
{content_b}

Analyse these passages for:
1. Direct contradictions (opposite statements about the same topic)
2. Numerical discrepancies (different numbers, dates, percentages)
3. Procedural conflicts (different steps or sequences for the same process)
4. Policy conflicts (different rules or requirements for the same situation)
5. Definitional conflicts (different definitions for the same term)

Respond in the following JSON format:
{{
    "has_conflict": true/false,
    "conflict_type": "contradiction|numerical|procedural|policy|definitional|none",
    "description": "Brief description of the conflict",
    "severity": "low|medium|high|critical",
    "confidence": 0.0-1.0,
    "recommendation": "How to resolve this conflict"
}}

If there is no conflict, set has_conflict to false and provide empty values for other fields.
Be precise and only report genuine conflicts, not mere differences in wording or emphasis."""


class ConflictDetector:
    """Detects conflicts and contradictions using LLM analysis."""

    def __init__(
        self,
        vector_store: VectorStore,
        client: Optional[OpenAI] = None,
        model: Optional[str] = None,
        confidence_threshold: float = 0.7,
    ):
        self.vector_store = vector_store
        self.model = model or get_model()
        self.confidence_threshold = confidence_threshold

        self.client = client or get_llm_client()

        # Token usage tracking
        self.total_tokens_used = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
        }

    def reset_token_usage(self) -> None:
        """Reset the token usage counters."""
        self.total_tokens_used = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
        }

    @staticmethod
    def _overlapping_neighbours(a: str, b: str, min_overlap: int = 40) -> bool:
        """True for adjacent chunks of one text.

        The chunker repeats the tail of one chunk at the head of the next, so
        neighbours share a long run that ends one chunk and starts the other.
        Two clauses that merely share a phrase (e.g. "the fine is") do not.
        """
        from difflib import SequenceMatcher

        a, b = a.strip(), b.strip()
        for x, y in ((a, b), (b, a)):
            m = SequenceMatcher(None, x, y, autojunk=False).find_longest_match(0, len(x), 0, len(y))
            if m.size >= min_overlap and m.a + m.size >= len(x) - 3 and m.b <= 3:
                return True
        return False

    def detect_conflicts(
        self,
        chunks: list[DocumentChunk],
        similarity_threshold: float = 0.55,
        n_candidates: int = 5,
        include_same_document: bool = True,
    ) -> list[Conflict]:
        """Detect conflicts within the document and against the knowledge base.

        Candidate pairs are gathered first and ranked by semantic similarity,
        so the LLM budget (MAX_CONFLICT_PAIRS) goes to the most related
        passages rather than to whichever chunks happen to come first.
        """
        # Bound LLM calls per run so a run fits the serverless time limit and
        # the Groq tokens-per-minute quota (cloud principle: cost control).
        max_pairs = int(os.getenv("MAX_CONFLICT_PAIRS", "15"))

        candidates: dict[tuple, tuple[float, DocumentChunk, SearchResult]] = {}
        for chunk in chunks:
            for cand in self.vector_store.find_similar_chunks(
                chunk=chunk,
                n_results=n_candidates,
                exclude_same_document=not include_same_document,
            ):
                if cand.similarity_score < similarity_threshold:
                    continue
                same_doc = cand.document_id == chunk.document_id
                if same_doc and self._overlapping_neighbours(chunk.content, cand.content):
                    continue
                key = tuple(sorted([chunk.chunk_id, cand.chunk_id]))
                if key not in candidates or candidates[key][0] < cand.similarity_score:
                    candidates[key] = (cand.similarity_score, chunk, cand)

        ranked = sorted(candidates.values(), key=lambda t: -t[0])[:max_pairs]
        self.pairs_considered = len(candidates)
        self.pairs_checked = len(ranked)

        conflicts = []
        for _, chunk, cand in ranked:
            conflict = self._analyse_conflict(chunk, cand)
            if conflict and conflict.confidence >= self.confidence_threshold:
                conflicts.append(conflict)

        conflicts.sort(
            key=lambda c: (
                -["low", "medium", "high", "critical"].index(c.severity.value),
                -c.confidence,
            )
        )

        return conflicts

    def _analyse_conflict(
        self,
        chunk_a: DocumentChunk,
        chunk_b: SearchResult,
    ) -> Optional[Conflict]:
        """Use LLM to analyse potential conflict between two chunks."""
        prompt = CONFLICT_ANALYSIS_PROMPT.format(
            source_a=os.path.basename(chunk_a.source_file),
            content_a=chunk_a.content,
            source_b=os.path.basename(chunk_b.source_file),
            content_b=chunk_b.content,
        )

        try:
            result, usage = json_completion(self.client, self.model, prompt)

            # Track token usage (cache hits report 0 tokens)
            for k in self.total_tokens_used:
                self.total_tokens_used[k] += usage.get(k, 0)


            if not result.get("has_conflict", False):
                return None

            severity_map = {
                "low": ConflictSeverity.LOW,
                "medium": ConflictSeverity.MEDIUM,
                "high": ConflictSeverity.HIGH,
                "critical": ConflictSeverity.CRITICAL,
            }

            return Conflict(
                chunk_a=chunk_a,
                chunk_b=chunk_b,
                conflict_type=result.get("conflict_type", "unknown"),
                description=result.get("description", ""),
                severity=severity_map.get(
                    result.get("severity", "medium"), ConflictSeverity.MEDIUM
                ),
                confidence=float(result.get("confidence", 0.5)),
                recommendation=result.get("recommendation"),
            )

        except Exception as e:
            print(f"Warning: Failed to analyse conflict: {e}")
            return None

    def get_conflict_summary(self, conflicts: list[Conflict]) -> dict:
        """Generate a summary of detected conflicts."""
        summary = {
            "total_conflicts": len(conflicts),
            "by_severity": {
                "critical": 0,
                "high": 0,
                "medium": 0,
                "low": 0,
            },
            "by_type": {},
            "affected_documents": set(),
            "average_confidence": 0.0,
        }

        if not conflicts:
            summary["affected_documents"] = []
            return summary

        for conflict in conflicts:
            summary["by_severity"][conflict.severity.value] += 1

            conflict_type = conflict.conflict_type
            summary["by_type"][conflict_type] = (
                summary["by_type"].get(conflict_type, 0) + 1
            )

            summary["affected_documents"].add(conflict.chunk_a.source_file)
            summary["affected_documents"].add(conflict.chunk_b.source_file)

        summary["average_confidence"] = sum(c.confidence for c in conflicts) / len(
            conflicts
        )
        summary["affected_documents"] = list(summary["affected_documents"])

        return summary
