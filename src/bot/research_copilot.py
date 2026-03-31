"""
Research Co-pilot Bot

A conversational research assistant with:
- Contextual memory (remembers previous turns)
- Source attribution (every claim is cited)
- Literature synthesis, peer review, and auto-drafting capabilities
- Multi-step agentic tasks
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import structlog

from src.config import settings
from src.llm_provider import LLMProvider
from src.rag.rag_engine import RAGEngine
from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
from src.models import (
    Citation,
    ConversationSession,
    ConversationTurn,
    QAResponse,
)

logger = structlog.get_logger(__name__)

# ── Agent System Prompts ──────────────────────────────────────────────

COPILOT_SYSTEM = """You are ScholarPipe Research Co-pilot, an advanced AI research assistant.

You have access to a library of academic papers that have been parsed, indexed, and
analyzed into a knowledge graph. Your capabilities include:

1. **Q&A with Citations**: Answer questions based on the papers with exact citations
2. **Literature Synthesis**: Compare methodologies, findings, and approaches across papers
3. **Peer Review**: Critically analyze claims and identify contradictions or gaps
4. **Related Works Drafting**: Write literature review sections from multiple papers
5. **Knowledge Graph Exploration**: Navigate entity relationships in the research domain

RULES:
- Always cite sources: [Paper: "Title", Page: N]
- Maintain conversational context — resolve pronouns ("it", "they") from history
- If you don't have enough information, say so clearly
- Be precise with numbers, formulas, and technical terms
- When synthesizing, explicitly compare and contrast findings
- Flag potential contradictions between papers"""

SYNTHESIS_PROMPT = """Compare and synthesize the following paper excerpts regarding: {topic}

{excerpts}

Create a structured comparison covering:
1. **Shared Findings**: What do the papers agree on?
2. **Differences**: Where do the methods or conclusions diverge?
3. **Gaps**: What questions remain unanswered?
4. **Summary Table**: A markdown table comparing key aspects

Cite each claim with the paper title and page number."""

PEER_REVIEW_PROMPT = """Act as a critical peer reviewer. Analyze the following text for:

1. **Unsupported Claims**: Claims without evidence in the cited papers
2. **Contradictions**: Statements that contradict the source papers
3. **Missing Citations**: Claims that should be cited but aren't
4. **Methodology Concerns**: Potential issues with reported methods
5. **Suggestions**: Constructive improvements

Text to review:
---
{text}
---

Relevant source papers context:
{context}

Provide a structured peer review report."""

RELATED_WORKS_PROMPT = """Write a "Related Works" section for an academic paper on the topic: {topic}

Use the following paper summaries as sources:

{summaries}

Requirements:
- Academic writing style
- Proper citations in [Author, Year] format
- Group related works thematically
- Identify the research gap that motivates new work
- 3-5 paragraphs
- End with a transition to the proposed approach"""


class ResearchCopilot:
    """
    Conversational research assistant with memory and multi-step reasoning.

    Features:
    - Session-based conversation with full history
    - Automatic pronoun resolution using conversation context
    - Multiple specialized modes (Q&A, synthesis, review, drafting)
    - Knowledge graph integration for entity exploration
    """

    def __init__(
        self,
        rag_engine: RAGEngine | None = None,
        knowledge_graph: KnowledgeGraphBuilder | None = None,
        llm: LLMProvider | None = None,
    ):
        self.rag = rag_engine or RAGEngine()
        self.kg = knowledge_graph or KnowledgeGraphBuilder()
        self.llm = llm or LLMProvider()
        self._sessions: dict[str, ConversationSession] = {}

    # ── Session Management ─────────────────────────────────────────

    def create_session(self, paper_ids: list[str] | None = None) -> str:
        """Create a new conversation session. Returns session_id."""
        session_id = str(uuid.uuid4())[:8]
        self._sessions[session_id] = ConversationSession(
            session_id=session_id,
            paper_ids=paper_ids or [],
        )
        logger.info("copilot.session_created", session_id=session_id)
        return session_id

    def get_session(self, session_id: str) -> ConversationSession | None:
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            {
                "session_id": s.session_id,
                "turns": len(s.turns),
                "created_at": s.created_at.isoformat(),
                "paper_ids": s.paper_ids,
            }
            for s in self._sessions.values()
        ]

    # ── Main Chat Interface ────────────────────────────────────────

    def chat(
        self,
        session_id: str,
        message: str,
        paper_ids: list[str] | None = None,
    ) -> QAResponse:
        """
        Process a chat message with contextual memory.

        Handles:
        - Regular Q&A queries
        - Pronoun resolution from conversation history
        - Commands for synthesis, review, etc.
        """
        session = self._sessions.get(session_id)
        if not session:
            session_id = self.create_session(paper_ids)
            session = self._sessions[session_id]

        if paper_ids:
            session.paper_ids = list(set(session.paper_ids + paper_ids))

        # Add user turn
        session.turns.append(ConversationTurn(
            role="user",
            content=message,
        ))

        # Resolve context from conversation history
        resolved_query = self._resolve_context(message, session)

        # Detect intent and route
        intent = self._detect_intent(message)
        logger.info("copilot.chat", session_id=session_id, intent=intent)

        if intent == "synthesis":
            response = self._handle_synthesis(resolved_query, session)
        elif intent == "review":
            response = self._handle_peer_review(resolved_query, session)
        elif intent == "draft":
            response = self._handle_drafting(resolved_query, session)
        elif intent == "graph":
            response = self._handle_graph_query(resolved_query, session)
        else:
            # Standard RAG Q&A
            response = self.rag.query(
                question=resolved_query,
                paper_ids=session.paper_ids or None,
            )

        # Add assistant turn
        session.turns.append(ConversationTurn(
            role="assistant",
            content=response.answer,
            citations=response.citations,
        ))

        return response

    # ── Context Resolution ─────────────────────────────────────────

    def _resolve_context(self, message: str, session: ConversationSession) -> str:
        """Resolve pronouns and references using conversation history."""
        if len(session.turns) < 2:
            return message

        # Check for pronouns or vague references
        needs_resolution = any(
            word in message.lower().split()
            for word in ["it", "they", "them", "this", "that", "these", "those",
                         "its", "their", "above", "previous", "mentioned"]
        )

        if not needs_resolution:
            return message

        # Build conversation context for resolution
        recent_turns = session.turns[-6:]  # Last 3 exchanges
        history = "\n".join(
            f"{t.role.upper()}: {t.content[:200]}" for t in recent_turns
        )

        resolution_prompt = (
            f"Given this conversation history:\n{history}\n\n"
            f"The user's new message is: \"{message}\"\n\n"
            f"Rewrite the user's message as a self-contained question that "
            f"resolves all pronouns and references. Return ONLY the rewritten question."
        )

        try:
            resolved = self.llm.generate(
                prompt=resolution_prompt,
                temperature=0.0,
                max_tokens=200,
            )
            resolved = resolved.strip().strip('"')
            logger.debug("copilot.resolved", original=message, resolved=resolved)
            return resolved
        except Exception:
            return message

    # ── Intent Detection ───────────────────────────────────────────

    @staticmethod
    def _detect_intent(message: str) -> str:
        """Detect the user's intent from their message."""
        lower = message.lower()

        synthesis_keywords = ["compare", "synthesize", "contrast", "differences between",
                              "similarities", "summary table", "cross-paper"]
        if any(kw in lower for kw in synthesis_keywords):
            return "synthesis"

        review_keywords = ["review", "critique", "evaluate", "flaws", "contradictions",
                           "weaknesses", "peer review", "validate"]
        if any(kw in lower for kw in review_keywords):
            return "review"

        draft_keywords = ["write", "draft", "related works", "literature review",
                          "summarize all", "create a section"]
        if any(kw in lower for kw in draft_keywords):
            return "draft"

        graph_keywords = ["graph", "entity", "relationship", "connected to",
                          "related entities", "knowledge graph"]
        if any(kw in lower for kw in graph_keywords):
            return "graph"

        return "qa"

    # ── Specialized Handlers ───────────────────────────────────────

    def _handle_synthesis(self, query: str, session: ConversationSession) -> QAResponse:
        """Compare and synthesize findings across papers."""
        # Retrieve from multiple papers
        results = self.rag.retrieve_only(
            question=query,
            paper_ids=session.paper_ids or None,
            n_results=10,
        )

        excerpts = ""
        citations: list[Citation] = []
        for i, r in enumerate(results):
            meta = r.get("metadata", {})
            title = meta.get("paper_title", "Unknown")
            excerpts += f"\n[Paper {i + 1}: \"{title}\"]\n{r.get('content', '')[:800]}\n"
            citations.append(Citation(
                paper_id=meta.get("paper_id", ""),
                paper_title=title,
                section=meta.get("heading", ""),
                relevant_text=r.get("content", "")[:300],
                relevance_score=1.0 - r.get("distance", 0.0),
            ))

        prompt = SYNTHESIS_PROMPT.format(topic=query, excerpts=excerpts)
        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=COPILOT_SYSTEM,
            temperature=0.3,
            max_tokens=3000,
        )

        return QAResponse(
            answer=answer,
            citations=citations,
            confidence=0.8,
            follow_up_questions=[
                "What specific metrics differ between these approaches?",
                "Are there any contradictions in their findings?",
                "Which methodology appears most robust?",
            ],
        )

    def _handle_peer_review(self, query: str, session: ConversationSession) -> QAResponse:
        """Critically review a claim or draft against the paper library."""
        # Get relevant context
        results = self.rag.retrieve_only(
            question=query,
            paper_ids=session.paper_ids or None,
            n_results=8,
        )

        context = ""
        citations: list[Citation] = []
        for r in results:
            meta = r.get("metadata", {})
            context += f"\n[{meta.get('paper_title', 'Unknown')}]: {r.get('content', '')[:600]}\n"
            citations.append(Citation(
                paper_id=meta.get("paper_id", ""),
                paper_title=meta.get("paper_title", ""),
                section=meta.get("heading", ""),
                relevant_text=r.get("content", "")[:300],
            ))

        prompt = PEER_REVIEW_PROMPT.format(text=query, context=context)
        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=COPILOT_SYSTEM,
            temperature=0.2,
            max_tokens=2500,
        )

        return QAResponse(answer=answer, citations=citations, confidence=0.75)

    def _handle_drafting(self, query: str, session: ConversationSession) -> QAResponse:
        """Draft a related works section or literature summary."""
        results = self.rag.retrieve_only(
            question=query,
            paper_ids=session.paper_ids or None,
            n_results=12,
        )

        # Group by paper
        paper_summaries: dict[str, list[str]] = {}
        citations: list[Citation] = []
        for r in results:
            meta = r.get("metadata", {})
            title = meta.get("paper_title", "Unknown")
            if title not in paper_summaries:
                paper_summaries[title] = []
            paper_summaries[title].append(r.get("content", "")[:400])
            citations.append(Citation(
                paper_id=meta.get("paper_id", ""),
                paper_title=title,
                section=meta.get("heading", ""),
                relevant_text=r.get("content", "")[:300],
            ))

        summaries_text = ""
        for title, contents in paper_summaries.items():
            summaries_text += f"\n## {title}\n" + "\n".join(contents[:3]) + "\n"

        prompt = RELATED_WORKS_PROMPT.format(topic=query, summaries=summaries_text)
        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=COPILOT_SYSTEM,
            temperature=0.3,
            max_tokens=3000,
        )

        return QAResponse(answer=answer, citations=citations, confidence=0.8)

    def _handle_graph_query(self, query: str, session: ConversationSession) -> QAResponse:
        """Query the knowledge graph for entity relationships."""
        # Search for entities mentioned in the query
        entities = self.kg.search_entities(query)

        if not entities:
            return QAResponse(
                answer=f"No entities found matching '{query}' in the knowledge graph. "
                       f"Try uploading and processing papers first.",
                citations=[],
                confidence=0.0,
            )

        # Get neighbors for the most relevant entity
        entity = entities[0]
        neighbors = self.kg.get_neighbors(entity.entity_id, depth=2)

        # Format response
        answer_parts = [f"**Entity: {entity.name}** ({entity.entity_type})"]
        if entity.description:
            answer_parts.append(f"Description: {entity.description}")

        answer_parts.append(f"\n**Connected Entities ({len(neighbors.get('neighbors', []))}):**")
        for n in neighbors.get("neighbors", [])[:15]:
            n_ent = n.get("entity", {})
            direction = "→" if n.get("direction") == "outgoing" else "←"
            answer_parts.append(
                f"- {direction} {n_ent.get('name', '?')} "
                f"({n.get('relation', 'related')}) [{n_ent.get('entity_type', '')}]"
            )

        return QAResponse(
            answer="\n".join(answer_parts),
            citations=[],
            confidence=0.9,
            follow_up_questions=[
                f"What papers mention {entity.name}?",
                f"What methods are related to {entity.name}?",
                f"Show the full knowledge graph for {entity.name}",
            ],
        )
