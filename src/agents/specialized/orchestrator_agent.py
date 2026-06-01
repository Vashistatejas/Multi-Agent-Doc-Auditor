"""Orchestrator Agent - coordinates the multi-agent workflow."""

import json
from typing import Callable, Optional

from autogen_agentchat.agents import AssistantAgent

from ..prompts import ORCHESTRATOR_SYSTEM_MESSAGE


class OrchestratorAgentMixin:
    """Mixin providing orchestrator agent functionality."""

    _orchestrator_agent: Optional[AssistantAgent] = None

    def _create_orchestrator_tools(self) -> list[Callable]:
        """Create tools for the orchestrator agent."""

        async def add_to_knowledge(file_path: str) -> str:
            """Add a document to the knowledge base."""
            try:
                chunks = self.document_loader.load_document(file_path)
                added = self.vector_store.add_chunks(chunks)
                return json.dumps({
                    "success": True,
                    "file": file_path,
                    "chunks_added": added,
                    "total_chunks": self.vector_store.count,
                })
            except Exception as e:
                return json.dumps({"error": str(e)})

        async def search_knowledge(query: str, n_results: int = 5) -> str:
            """Search the knowledge base for relevant content."""
            try:
                results = self.vector_store.search(query, n_results=n_results)
                return json.dumps([r.to_dict() for r in results], indent=2)
            except Exception as e:
                return json.dumps({"error": str(e)})

        async def get_knowledge_base_stats() -> str:
            """Get statistics about the knowledge base."""
            try:
                return json.dumps({
                    "total_chunks": self.vector_store.count,
                    "source_files": self.vector_store.get_source_files(),
                    "topics": self.vector_store.get_topics(),
                })
            except Exception as e:
                return json.dumps({"error": str(e)})

        return [add_to_knowledge, search_knowledge, get_knowledge_base_stats]

    def _get_orchestrator_agent(self) -> AssistantAgent:
        """Get or create the orchestrator agent."""
        if self._orchestrator_agent is None:
            self._orchestrator_agent = AssistantAgent(
                name="Orchestrator",
                model_client=self.model_client,
                system_message=ORCHESTRATOR_SYSTEM_MESSAGE,
                tools=self._create_orchestrator_tools(),
            )
        return self._orchestrator_agent
