"""Conflict Agent - specialized in detecting contradictory information."""

import json
from typing import Callable, Optional

from autogen_agentchat.agents import AssistantAgent

from ...knowledge.document_loader import DocumentChunk
from ..prompts import CONFLICT_AGENT_SYSTEM_MESSAGE


class ConflictAgentMixin:
    """Mixin providing conflict agent functionality."""

    _conflict_agent: Optional[AssistantAgent] = None

    def _create_conflict_tools(self) -> list[Callable]:
        """Create tools for the conflict agent."""

        async def check_conflicts(topic: str) -> str:
            """Check for conflicts related to a specific topic."""
            try:
                results = self.vector_store.search(topic, n_results=10)
                if len(results) < 2:
                    return json.dumps({"message": "Not enough related content found"})

                chunks = [
                    DocumentChunk(
                        content=r.content,
                        document_id=r.document_id,
                        chunk_id=r.chunk_id,
                        source_file=r.source_file,
                        page_number=r.page_number,
                        section_title=r.section_title,
                    )
                    for r in results
                ]

                conflicts = self.conflict_detector.detect_conflicts(chunks)
                summary = self.conflict_detector.get_conflict_summary(conflicts)

                return json.dumps({
                    "topic": topic,
                    "summary": summary,
                    "conflicts": [c.to_dict() for c in conflicts],
                }, indent=2)
            except Exception as e:
                return json.dumps({"error": str(e)})

        async def search_knowledge(query: str, n_results: int = 10) -> str:
            """Search the knowledge base for relevant content."""
            try:
                results = self.vector_store.search(query, n_results=n_results)
                return json.dumps([r.to_dict() for r in results], indent=2)
            except Exception as e:
                return json.dumps({"error": str(e)})

        return [check_conflicts, search_knowledge]

    def _get_conflict_agent(self) -> AssistantAgent:
        """Get or create the conflict agent."""
        if self._conflict_agent is None:
            self._conflict_agent = AssistantAgent(
                name="ConflictAgent",
                model_client=self.model_client,
                system_message=CONFLICT_AGENT_SYSTEM_MESSAGE,
                tools=self._create_conflict_tools(),
            )
        return self._conflict_agent
