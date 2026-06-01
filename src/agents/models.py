"""Data models for the multi-agent analysis system."""

from dataclasses import dataclass, field
from typing import Optional

from ..analysis.duplication_detector import Duplication
from ..analysis.conflict_detector import Conflict
from ..analysis.inconsistency_detector import Inconsistency


@dataclass
class TokenUsage:
    """Token usage statistics for an agent."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class AgentMetrics:
    """Performance metrics for an agent."""
    network_time_ms: float = 0.0
    calculation_time_ms: float = 0.0
    token_usage: TokenUsage = field(default_factory=TokenUsage)

    def to_dict(self) -> dict:
        return {
            "network_time_ms": round(self.network_time_ms, 2),
            "calculation_time_ms": round(self.calculation_time_ms, 2),
            "token_usage": self.token_usage.to_dict(),
        }


@dataclass
class AgentContribution:
    """Tracks what each agent contributed to the analysis."""
    agent_name: str
    task: str
    items_found: int
    one_liner: str
    metrics: AgentMetrics = field(default_factory=AgentMetrics)

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "task": self.task,
            "items_found": self.items_found,
            "one_liner": self.one_liner,
            "metrics": self.metrics.to_dict(),
        }


@dataclass
class AnalysisResult:
    """Result of document analysis."""

    document_path: str
    chunks_added: int
    duplications: list[Duplication]
    conflicts: list[Conflict]
    inconsistencies: list[Inconsistency]
    summary: dict
    agents_used: list[AgentContribution] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "document_path": self.document_path,
            "chunks_added": self.chunks_added,
            "duplications": [d.to_dict() for d in self.duplications],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "inconsistencies": [i.to_dict() for i in self.inconsistencies],
            "summary": self.summary,
            "agents_used": [a.to_dict() for a in self.agents_used],
        }
