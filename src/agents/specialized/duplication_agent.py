"""Duplication Agent - specialized in detecting duplicate content."""

import json
from typing import Callable, Optional

from autogen_agentchat.agents import AssistantAgent

from ..prompts import DUPLICATION_AGENT_SYSTEM_MESSAGE


class DuplicationAgentMixin:
    """Mixin providing duplication agent functionality."""

    _duplication_agent: Optional[AssistantAgent] = None

    def _create_duplication_tools(self) -> list[Callable]:
        """Create tools for the duplication agent."""

        async def find_duplications(check_within_document: bool = False) -> str:
            """Find all duplications in the knowledge base."""
            try:
                duplications = self.duplication_detector.find_all_duplications(
                    check_within_document=check_within_document
                )
                summary = self.duplication_detector.get_duplication_summary(duplications)
                return json.dumps({
                    "summary": summary,
                    "duplications": [d.to_dict() for d in duplications[:20]],
                }, indent=2)
            except Exception as e:
                return json.dumps({"error": str(e)})

        async def search_similar(query: str, n_results: int = 10) -> str:
            """Search for similar content in the knowledge base."""
            try:
                results = self.vector_store.search(query, n_results=n_results)
                return json.dumps([r.to_dict() for r in results], indent=2)
            except Exception as e:
                return json.dumps({"error": str(e)})

        return [find_duplications, search_similar]

    def _get_duplication_agent(self) -> AssistantAgent:
        """Get or create the duplication agent."""
        if self._duplication_agent is None:
            self._duplication_agent = AssistantAgent(
                name="DuplicationAgent",
                model_client=self.model_client,
                system_message=DUPLICATION_AGENT_SYSTEM_MESSAGE,
                tools=self._create_duplication_tools(),
            )
        return self._duplication_agent
