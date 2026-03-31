"""
RAG (Retrieval-Augmented Generation) Engine

Implements the Retrieve → Rank → Generate pipeline with:
- Semantic search (intent-aware, not just keyword matching)
- Parent-Document Retrieval ("Lost in the Middle" mitigation)
- Source attribution with page-level citations
- Re-ranking for better relevance
"""

from __future__ import annotations

from typing import Any

import structlog

from src.config import settings
from src.indexing.vector_store import VectorStore
from src.llm_provider import LLMProvider
from src.models import Citation, QAResponse

logger = structlog.get_logger(__name__)

# ── RAG Prompt Templates ──────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are ScholarPipe, an expert academic research assistant.
Your role is to answer questions accurately based ONLY on the provided source documents.

CRITICAL RULES:
1. ONLY use information from the provided context documents
2. ALWAYS cite your sources with the format: [Paper: "Title", Section: "heading", Page: N]
3. If the context doesn't contain enough information, say so explicitly
4. Be precise and academic in tone
5. When comparing findings across papers, note agreements and contradictions
6. Preserve technical accuracy — don't simplify formulas or numbers unless asked
7. If multiple sources support a claim, cite all of them"""

RAG_QUERY_PROMPT = """Based on the following source documents, answer the question below.

SOURCE DOCUMENTS:
{context}

---

QUESTION: {question}

Provide a comprehensive, well-cited answer. For each claim, reference the source document (paper title, section, page number). If the sources don't contain sufficient information, state what is missing."""

RERANK_PROMPT = """Given the following question and document passages, rate each passage's relevance from 0 to 10.

Question: {question}

{passages}

Return a JSON array of objects with "id" and "score" fields, ordered by relevance (highest first).
Only return the JSON array, no other text."""


class RAGEngine:
    """
    Retrieval-Augmented Generation engine for academic Q&A.

    Pipeline:
    1. RETRIEVE: Semantic search in vector store (BGE-Large embeddings)
    2. EXPAND: Fetch parent documents for richer context
    3. RANK: Re-rank results using LLM or cross-encoder
    4. GENERATE: Produce answer with source attribution

    Anti-"Lost in the Middle" strategy:
    - Search on small, focused chunks
    - But feed the surrounding paragraph/section to the LLM
    - Place most relevant context at the beginning and end
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        llm: LLMProvider | None = None,
    ):
        self.vector_store = vector_store or VectorStore()
        self.llm = llm or LLMProvider()
        # In-memory map for parent-document retrieval
        self._parent_docs: dict[str, str] = {}  # chunk_id -> parent_content

    def register_parent_docs(self, chunks) -> None:
        """Register parent documents from chunks for retrieval."""
        for chunk in chunks:
            if chunk.parent_content:
                self._parent_docs[chunk.chunk_id] = chunk.parent_content

    # ── Public API ─────────────────────────────────────────────────

    def query(
        self,
        question: str,
        paper_ids: list[str] | None = None,
        n_results: int = 8,
        use_parent_docs: bool = True,
        rerank: bool = True,
    ) -> QAResponse:
        """
        Full RAG query: Retrieve → Rank → Generate.

        Args:
            question: The user's question
            paper_ids: Optional filter to specific papers
            n_results: Number of chunks to retrieve
            use_parent_docs: Whether to use parent-document retrieval
            rerank: Whether to re-rank results with LLM

        Returns:
            QAResponse with answer, citations, and follow-up suggestions
        """
        # Step 1: RETRIEVE
        results, citations = self.vector_store.search_with_citations(
            query=question,
            n_results=n_results * 2 if rerank else n_results,  # Over-retrieve for reranking
            paper_ids=paper_ids,
        )

        if not results:
            return QAResponse(
                answer="I couldn't find any relevant information in the uploaded papers to answer this question. Please upload relevant papers first.",
                citations=[],
                confidence=0.0,
                follow_up_questions=[],
            )

        # Step 2: EXPAND with parent documents
        if use_parent_docs:
            results = self._expand_with_parents(results)

        # Step 3: RANK
        if rerank and len(results) > n_results:
            results, citations = self._rerank(question, results, citations, top_k=n_results)

        # Step 4: GENERATE
        context = self._format_context(results, citations)
        answer = self._generate_answer(question, context)

        # Generate follow-up questions
        follow_ups = self._suggest_follow_ups(question, answer)

        # Calculate confidence based on relevance scores
        avg_relevance = sum(c.relevance_score for c in citations[:5]) / max(len(citations[:5]), 1)

        return QAResponse(
            answer=answer,
            citations=citations[:n_results],
            confidence=min(avg_relevance, 1.0),
            follow_up_questions=follow_ups,
        )

    def retrieve_only(
        self,
        question: str,
        paper_ids: list[str] | None = None,
        n_results: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant chunks without generating an answer."""
        return self.vector_store.search(
            query=question,
            n_results=n_results,
            paper_ids=paper_ids,
        )

    # ── Internal Steps ─────────────────────────────────────────────

    def _expand_with_parents(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replace chunk content with parent document content where available."""
        for result in results:
            chunk_id = result.get("id", "")
            parent = self._parent_docs.get(chunk_id)
            if parent:
                # Keep the original content for citation but use parent for context
                result["original_content"] = result["content"]
                result["content"] = parent[:3000]  # Limit parent size
        return results

    def _rerank(
        self,
        question: str,
        results: list[dict[str, Any]],
        citations: list[Citation],
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], list[Citation]]:
        """Re-rank results using LLM scoring."""
        try:
            passages = ""
            for i, r in enumerate(results[:20]):  # Limit for LLM context
                content = r.get("content", "")[:500]
                passages += f"\nPassage {i}: {content}\n"

            response = self.llm.generate(
                prompt=RERANK_PROMPT.format(question=question, passages=passages),
                temperature=0.0,
                max_tokens=1000,
            )

            # Parse reranking response
            import json
            import re
            json_match = re.search(r"\[.*\]", response, re.S)
            if json_match:
                ranked = json.loads(json_match.group(0))
                # Reorder results by score
                id_to_score = {item["id"]: item["score"] for item in ranked if "id" in item}
                scored_results = []
                for i, r in enumerate(results):
                    score = id_to_score.get(i, id_to_score.get(str(i), 0))
                    scored_results.append((score, i, r))
                scored_results.sort(key=lambda x: x[0], reverse=True)

                reranked_results = [sr[2] for sr in scored_results[:top_k]]
                reranked_citations = [citations[sr[1]] for sr in scored_results[:top_k] if sr[1] < len(citations)]
                return reranked_results, reranked_citations

        except Exception as e:
            logger.warning("rag.rerank_failed", error=str(e))

        # Fallback: return top-k by original order
        return results[:top_k], citations[:top_k]

    def _format_context(
        self, results: list[dict[str, Any]], citations: list[Citation]
    ) -> str:
        """Format retrieved results into context string for the LLM.

        Anti-'Lost in the Middle' strategy:
        Place the most relevant documents at the BEGINNING and END.
        """
        if not results:
            return "No relevant documents found."

        # Arrange: most relevant at beginning and end
        if len(results) >= 4:
            # Interleave: 1st, 3rd, 5th... in middle; 2nd, 4th at ends
            ordered = []
            ordered.append(results[0])  # Most relevant first
            if len(results) > 2:
                ordered.extend(results[2:-1])  # Middle
            if len(results) > 1:
                ordered.append(results[-1])  # Second-most relevant at end
                ordered.append(results[1])    # Third at end
        else:
            ordered = results

        context_parts: list[str] = []
        for i, result in enumerate(ordered):
            meta = result.get("metadata", {})
            title = meta.get("paper_title", "Unknown Paper")
            heading = meta.get("heading", "")
            pages = meta.get("page_numbers", "")
            content = result.get("content", "")

            context_parts.append(
                f"[Document {i + 1}]\n"
                f"Paper: \"{title}\"\n"
                f"Section: {heading}\n"
                f"Pages: {pages}\n"
                f"Content:\n{content}\n"
            )

        return "\n---\n".join(context_parts)

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate the final answer using LLM with context."""
        prompt = RAG_QUERY_PROMPT.format(context=context, question=question)
        return self.llm.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.2,
            max_tokens=2048,
        )

    def _suggest_follow_ups(self, question: str, answer: str) -> list[str]:
        """Generate suggested follow-up questions."""
        try:
            prompt = (
                f"Based on this Q&A exchange, suggest 3 natural follow-up questions "
                f"a researcher might ask.\n\n"
                f"Question: {question}\n"
                f"Answer: {answer[:500]}\n\n"
                f"Return only the 3 questions, one per line, no numbering."
            )
            response = self.llm.generate(prompt=prompt, temperature=0.5, max_tokens=300)
            lines = [line.strip() for line in response.strip().split("\n") if line.strip()]
            return lines[:3]
        except Exception:
            return []
