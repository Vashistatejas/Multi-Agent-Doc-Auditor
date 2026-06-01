"""Inconsistency Agent - specialized in detecting terminological and structural inconsistencies."""

import json
from typing import Callable, Optional

from autogen_agentchat.agents import AssistantAgent

from ..prompts import INCONSISTENCY_AGENT_SYSTEM_MESSAGE


class InconsistencyAgentMixin:
    """Mixin providing inconsistency agent functionality."""

    _inconsistency_agent: Optional[AssistantAgent] = None

    def _create_inconsistency_tools(self) -> list[Callable]:
        """Create tools for the inconsistency agent."""

        async def check_inconsistencies(topic: str) -> str:
            """Check for inconsistencies related to a specific topic."""
            try:
                inconsistencies = self.inconsistency_detector.detect_inconsistencies(
                    topic_query=topic,
                    n_chunks=10,
                )
                summary = self.inconsistency_detector.get_inconsistency_summary(
                    inconsistencies
                )

                return json.dumps({
                    "topic": topic,
                    "summary": summary,
                    "inconsistencies": [i.to_dict() for i in inconsistencies],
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

        return [check_inconsistencies, search_knowledge]

    def _get_inconsistency_agent(self) -> AssistantAgent:
        """Get or create the inconsistency agent."""
        if self._inconsistency_agent is None:
            self._inconsistency_agent = AssistantAgent(
                name="InconsistencyAgent",
                model_client=self.model_client,
                system_message=INCONSISTENCY_AGENT_SYSTEM_MESSAGE,
                tools=self._create_inconsistency_tools(),
            )
        return self._inconsistency_agent
