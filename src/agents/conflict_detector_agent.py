"""Multi-agent workflow for conflict, duplication, and inconsistency detection."""

import asyncio
import time
from pathlib import Path
from typing import Optional

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination

from ..knowledge.document_loader import DocumentLoader
from ..knowledge.vector_store import VectorStore
from ..analysis.duplication_detector import DuplicationDetector
from ..analysis.conflict_detector import ConflictDetector
from ..analysis.inconsistency_detector import InconsistencyDetector
from ..llm import get_api_key, get_autogen_client, get_llm_client, get_model

from .models import AnalysisResult, AgentContribution, AgentMetrics, TokenUsage
from .prompts import TEAM_SELECTOR_PROMPT
from .one_liners import (
    generate_duplication_one_liner,
    generate_conflict_one_liner,
    generate_inconsistency_one_liner,
)
from .specialized import (
    DuplicationAgentMixin,
    ConflictAgentMixin,
    InconsistencyAgentMixin,
    OrchestratorAgentMixin,
)


class ConflictDetectorAgent(
    DuplicationAgentMixin,
    ConflictAgentMixin,
    InconsistencyAgentMixin,
    OrchestratorAgentMixin,
):
    """Multi-agent system for document conflict and duplication detection."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: str = "knowledge_base",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        similarity_threshold: float = 0.85,
        conflict_confidence_threshold: float = 0.7,
    ):
        self.api_key = get_api_key(api_key)
        self.model = model or get_model()
        self.similarity_threshold = similarity_threshold
        llm_client = get_llm_client(self.api_key)

        # Initialize core components
        self.document_loader = DocumentLoader()
        self.vector_store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        self.duplication_detector = DuplicationDetector(
            vector_store=self.vector_store,
            similarity_threshold=similarity_threshold,
        )
        self.conflict_detector = ConflictDetector(
            vector_store=self.vector_store,
            client=llm_client,
            model=self.model,
            confidence_threshold=conflict_confidence_threshold,
        )
        self.inconsistency_detector = InconsistencyDetector(
            vector_store=self.vector_store,
            client=llm_client,
            model=self.model,
        )

        # AutoGen model client (Groq via OpenAI-compatible API)
        self.model_client = get_autogen_client(self.model, self.api_key)

        # Agent instances (lazy initialization via mixins)
        self._orchestrator_agent: Optional[AssistantAgent] = None
        self._duplication_agent: Optional[AssistantAgent] = None
        self._conflict_agent: Optional[AssistantAgent] = None
        self._inconsistency_agent: Optional[AssistantAgent] = None
        self._team: Optional[SelectorGroupChat] = None

    def _get_team(self) -> SelectorGroupChat:
        """Get or create the multi-agent team."""
        if self._team is None:
            orchestrator = self._get_orchestrator_agent()
            duplication_agent = self._get_duplication_agent()
            conflict_agent = self._get_conflict_agent()
            inconsistency_agent = self._get_inconsistency_agent()

            termination = TextMentionTermination("ANALYSIS_COMPLETE") | MaxMessageTermination(30)

            self._team = SelectorGroupChat(
                participants=[orchestrator, duplication_agent, conflict_agent, inconsistency_agent],
                model_client=self.model_client,
                termination_condition=termination,
                selector_prompt=TEAM_SELECTOR_PROMPT,
            )
        return self._team

    def get_agent(self) -> AssistantAgent:
        """Get the orchestrator agent (for backward compatibility)."""
        return self._get_orchestrator_agent()

    def analyse_document_sync(self, file_path: str) -> AnalysisResult:
        """Synchronously analyse a document using the multi-agent workflow."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        # Reset token counters for fresh metrics
        if hasattr(self.conflict_detector, 'reset_token_usage'):
            self.conflict_detector.reset_token_usage()
        if hasattr(self.inconsistency_detector, 'reset_token_usage'):
            self.inconsistency_detector.reset_token_usage()

        # Track orchestrator metrics (document loading)
        orchestrator_start = time.perf_counter()
        chunks = self.document_loader.load_document(path)
        orchestrator_calc_time = (time.perf_counter() - orchestrator_start) * 1000

        # Index the document first (embed + upsert to the vector store) so the
        # agents can compare passages within it as well as against the
        # existing knowledge base. Upserts are idempotent.
        add_start = time.perf_counter()
        added = self.vector_store.add_chunks(chunks)
        orchestrator_calc_time += (time.perf_counter() - add_start) * 1000

        # Run DuplicationAgent - primarily local computation (vector similarity)
        dup_start = time.perf_counter()
        duplications = self.duplication_detector.find_duplications(chunks)
        dup_calc_time = (time.perf_counter() - dup_start) * 1000
        dup_token_usage = self._get_detector_token_usage(self.duplication_detector)

        # Run ConflictAgent - uses LLM API calls
        conflict_start = time.perf_counter()
        conflicts = self.conflict_detector.detect_conflicts(chunks)
        conflict_total_time = (time.perf_counter() - conflict_start) * 1000
        conflict_token_usage = self._get_detector_token_usage(self.conflict_detector)
        # Estimate network vs calculation time (90% network for LLM calls)
        conflict_network_time = conflict_total_time * 0.9
        conflict_calc_time = conflict_total_time * 0.1

        # Run InconsistencyAgent - uses LLM API calls
        inconsistencies = []
        inc_network_time = 0.0
        inc_calc_time = 0.0
        inc_token_usage = TokenUsage()
        
        if chunks:
            inc_start = time.perf_counter()
            inconsistencies = self.inconsistency_detector.detect_inconsistencies_for_chunks(
                chunks[:10]
            )
            inc_total_time = (time.perf_counter() - inc_start) * 1000
            inc_token_usage = self._get_detector_token_usage(self.inconsistency_detector)
            inc_network_time = inc_total_time * 0.9
            inc_calc_time = inc_total_time * 0.1


        # Build agent contribution summaries with metrics
        agents_used = [
            AgentContribution(
                agent_name="Orchestrator",
                task="Coordinating analysis workflow and managing knowledge base",
                items_found=len(chunks),
                one_liner=f"Loaded {len(chunks)} chunks and coordinated 3 specialized agents.",
                metrics=AgentMetrics(
                    network_time_ms=0.0,  # Orchestrator doesn't make API calls in sync mode
                    calculation_time_ms=orchestrator_calc_time,
                    token_usage=TokenUsage(),  # No tokens for orchestrator in sync mode
                ),
            ),
            AgentContribution(
                agent_name="DuplicationAgent",
                task="Detecting duplicate and near-duplicate content",
                items_found=len(duplications),
                one_liner=generate_duplication_one_liner(duplications),
                metrics=AgentMetrics(
                    network_time_ms=0.0,  # Duplication uses local vector similarity
                    calculation_time_ms=dup_calc_time,
                    token_usage=dup_token_usage,
                ),
            ),
            AgentContribution(
                agent_name="ConflictAgent",
                task="Detecting contradictory information",
                items_found=len(conflicts),
                one_liner=generate_conflict_one_liner(conflicts),
                metrics=AgentMetrics(
                    network_time_ms=conflict_network_time,
                    calculation_time_ms=conflict_calc_time,
                    token_usage=conflict_token_usage,
                ),
            ),
            AgentContribution(
                agent_name="InconsistencyAgent",
                task="Detecting terminological and structural inconsistencies",
                items_found=len(inconsistencies),
                one_liner=generate_inconsistency_one_liner(inconsistencies),
                metrics=AgentMetrics(
                    network_time_ms=inc_network_time,
                    calculation_time_ms=inc_calc_time,
                    token_usage=inc_token_usage,
                ),
            ),
        ]

        summary = {
            "document": str(path),
            "total_chunks": len(chunks),
            "chunks_added_to_knowledge": added,
            "duplications_found": len(duplications),
            "conflicts_found": len(conflicts),
            "inconsistencies_found": len(inconsistencies),
            "knowledge_base_chunks": self.vector_store.count,
            "pairs_considered": getattr(self.conflict_detector, "pairs_considered", 0),
            "pairs_checked_by_llm": getattr(self.conflict_detector, "pairs_checked", 0),
            "duplication_summary": self.duplication_detector.get_duplication_summary(duplications),
            "conflict_summary": self.conflict_detector.get_conflict_summary(conflicts),
            "inconsistency_summary": self.inconsistency_detector.get_inconsistency_summary(inconsistencies),
        }

        return AnalysisResult(
            document_path=str(path),
            chunks_added=added,
            duplications=duplications,
            conflicts=conflicts,
            inconsistencies=inconsistencies,
            summary=summary,
            agents_used=agents_used,
        )

    def _get_detector_token_usage(self, detector) -> TokenUsage:
        """Extract token usage from a detector if available."""
        # Check if detector tracks token usage
        if hasattr(detector, 'total_tokens_used'):
            usage = detector.total_tokens_used
            if isinstance(usage, dict):
                return TokenUsage(
                    prompt_tokens=usage.get('prompt_tokens', 0),
                    completion_tokens=usage.get('completion_tokens', 0),
                    total_tokens=usage.get('total_tokens', 0),
                )
            elif isinstance(usage, int):
                return TokenUsage(total_tokens=usage)
        
        # Check for last_token_usage attribute
        if hasattr(detector, 'last_token_usage'):
            usage = detector.last_token_usage
            if usage:
                return TokenUsage(
                    prompt_tokens=usage.get('prompt_tokens', 0),
                    completion_tokens=usage.get('completion_tokens', 0),
                    total_tokens=usage.get('total_tokens', 0),
                )
        
        return TokenUsage()

    async def analyse_document_async(self, file_path: str) -> AnalysisResult:
        """Asynchronously analyse a document."""
        return await asyncio.to_thread(self.analyse_document_sync, file_path)

    async def run_multi_agent(self, task: str) -> str:
        """Run the multi-agent team with a specific task."""
        team = self._get_team()
        result = await team.run(task=task)

        if result.messages:
            return str(result.messages[-1].content)
        return ""

    async def run(self, task: str) -> str:
        """Run the orchestrator agent with a specific task."""
        agent = self._get_orchestrator_agent()
        result = await agent.run(task=task)
        return str(result.messages[-1].content) if result.messages else ""

    async def chat(self, message: str) -> str:
        """Send a message to the multi-agent system and get a response.
        
        Implements guardrails to ensure agents only use information
        from the vector store knowledge base.
        """
        # Search the knowledge base for relevant context
        context_results = self.vector_store.search(message, n_results=10)

        if not context_results:
            return (
                "I don't have any information in the knowledge base to answer your question. "
                "Please add relevant documents first using the 'add' command."
            )

        # Filter to only include reasonably relevant results
        relevant_results = [r for r in context_results if r.similarity_score > 0.3]

        if not relevant_results:
            return (
                "I don't have information about that specific topic in the knowledge base. "
                "The documents I have don't seem to be relevant to your question. "
                "Please add relevant documents or try rephrasing your query."
            )

        # Build context from the knowledge base
        context_parts = []
        for i, result in enumerate(relevant_results, 1):
            source_name = Path(result.source_file).name if result.source_file else "Unknown"
            section = result.section_title or "General"
            context_parts.append(
                f"[Source {i}: {source_name} - {section}]\n{result.content}"
            )

        knowledge_context = "\n\n---\n\n".join(context_parts)

        # Determine if this needs multi-agent workflow
        analysis_keywords = [
            "analyse", "analyze", "check", "find", "detect", 
            "compare", "conflicts", "duplications", "inconsistencies"
        ]
        needs_multi_agent = any(keyword in message.lower() for keyword in analysis_keywords)

        # Construct the grounded prompt
        grounded_prompt = f"""KNOWLEDGE BASE CONTEXT:
The following information has been retrieved from the knowledge base. You MUST ONLY use this information to answer the user's question. Do NOT use any information from your training data.

{knowledge_context}

---

USER QUESTION: {message}

INSTRUCTIONS:
- Answer ONLY based on the KNOWLEDGE BASE CONTEXT above.
- If the context does not contain the answer, say "I don't have information about that in the knowledge base."
- Cite the source document for any claims you make.
- Do NOT add any information that is not explicitly stated in the context."""

        if needs_multi_agent:
            return await self.run_multi_agent(grounded_prompt)
        else:
            return await self.run(grounded_prompt)

    async def analyse_with_agents(self, topic: str) -> dict:
        """Run a full multi-agent analysis on a specific topic."""
        results = {
            "topic": topic,
            "duplications": {},
            "conflicts": {},
            "inconsistencies": {},
            "summary": {},
        }

        # Run duplication analysis
        dup_agent = self._get_duplication_agent()
        dup_task = f"Analyze the knowledge base for duplications related to: {topic}"
        dup_result = await dup_agent.run(task=dup_task)
        if dup_result.messages:
            results["duplications"] = {"analysis": str(dup_result.messages[-1].content)}

        # Run conflict analysis
        conflict_agent = self._get_conflict_agent()
        conflict_task = f"Check for conflicts in the knowledge base related to: {topic}"
        conflict_result = await conflict_agent.run(task=conflict_task)
        if conflict_result.messages:
            results["conflicts"] = {"analysis": str(conflict_result.messages[-1].content)}

        # Run inconsistency analysis
        inc_agent = self._get_inconsistency_agent()
        inc_task = f"Check for inconsistencies in the knowledge base related to: {topic}"
        inc_result = await inc_agent.run(task=inc_task)
        if inc_result.messages:
            results["inconsistencies"] = {"analysis": str(inc_result.messages[-1].content)}

        results["summary"] = {
            "topic": topic,
            "agents_used": ["DuplicationAgent", "ConflictAgent", "InconsistencyAgent"],
            "status": "complete",
        }

        return results

    def add_knowledge_directory(self, directory_path: str) -> dict:
        """Add all documents from a directory to the knowledge base."""
        chunks = self.document_loader.load_directory(directory_path)
        added = self.vector_store.add_chunks(chunks)

        return {
            "directory": directory_path,
            "total_chunks_loaded": len(chunks),
            "chunks_added": added,
            "total_in_knowledge_base": self.vector_store.count,
        }

    def clear_knowledge_base(self) -> None:
        """Clear all documents from the knowledge base."""
        self.vector_store.clear()

    @property
    def knowledge_base_count(self) -> int:
        """Return the number of chunks in the knowledge base."""
        return self.vector_store.count
