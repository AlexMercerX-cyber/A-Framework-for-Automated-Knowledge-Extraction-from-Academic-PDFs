"""
ChromaDB Vector Store

Handles embedding generation and storage/retrieval of text chunks
for semantic search using the BGE-Large embedding model.
Implements Parent-Document Retrieval pattern.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

from src.config import settings
from src.models import TextChunk, Citation

logger = structlog.get_logger(__name__)


class VectorStore:
    """
    ChromaDB-backed vector store for semantic search over paper chunks.

    Features:
    - Automatic embedding generation using sentence-transformers or OpenAI
    - Parent-document retrieval (search on child, return parent context)
    - Filtering by paper_id, section_type, etc.
    - Batch upsert and deletion
    """

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
    ):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = collection_name or settings.chroma_collection_name
        self.embedding_model_name = embedding_model or settings.embedding_model
        self._client = None
        self._collection = None
        self._embedding_fn = None

    # ── Lazy Initialization ────────────────────────────────────────

    def _ensure_client(self):
        """Lazy-load ChromaDB client and collection."""
        if self._client is not None:
            return

        import chromadb

        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_dir)

        # Use the appropriate embedding function
        if self.embedding_model_name.startswith("text-embedding"):
            # OpenAI embeddings
            from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
            self._embedding_fn = OpenAIEmbeddingFunction(
                api_key=settings.openai_api_key,
                model_name=self.embedding_model_name,
            )
        else:
            # HuggingFace / sentence-transformers
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
            self._embedding_fn = SentenceTransformerEmbeddingFunction(
                model_name=self.embedding_model_name,
            )

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "vectorstore.initialized",
            persist_dir=self.persist_dir,
            collection=self.collection_name,
            embedding_model=self.embedding_model_name,
        )

    @property
    def collection(self):
        self._ensure_client()
        return self._collection

    # ── Indexing ───────────────────────────────────────────────────

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """Add text chunks to the vector store. Returns count added."""
        if not chunks:
            return 0

        self._ensure_client()

        # Prepare batch data
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for chunk in chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.content)
            metadatas.append({
                "paper_id": chunk.paper_id,
                "section_type": chunk.section_type.value,
                "heading": chunk.heading,
                "page_numbers": ",".join(str(p) for p in chunk.page_numbers),
                "paper_title": chunk.metadata.get("paper_title", ""),
                "has_parent": bool(chunk.parent_content),
                "token_count": chunk.token_count,
            })

        # Upsert in batches of 100
        batch_size = 100
        total_added = 0
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i : i + batch_size]
            batch_docs = documents[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]

            self.collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                metadatas=batch_meta,
            )
            total_added += len(batch_ids)

        logger.info("vectorstore.chunks_added", count=total_added)
        return total_added

    # ── Search ─────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        n_results: int = 10,
        paper_ids: list[str] | None = None,
        section_types: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Semantic search over stored chunks.

        Returns list of dicts with: id, content, metadata, distance
        """
        self._ensure_client()

        where_filters: dict[str, Any] | None = None

        if paper_ids and section_types:
            where_filters = {
                "$and": [
                    {"paper_id": {"$in": paper_ids}},
                    {"section_type": {"$in": section_types}},
                ]
            }
        elif paper_ids:
            if len(paper_ids) == 1:
                where_filters = {"paper_id": paper_ids[0]}
            else:
                where_filters = {"paper_id": {"$in": paper_ids}}
        elif section_types:
            if len(section_types) == 1:
                where_filters = {"section_type": section_types[0]}
            else:
                where_filters = {"section_type": {"$in": section_types}}

        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filters,
            include=["documents", "metadatas", "distances"],
        )

        search_results: list[dict[str, Any]] = []
        if results and results["ids"] and results["ids"][0]:
            for idx in range(len(results["ids"][0])):
                search_results.append({
                    "id": results["ids"][0][idx],
                    "content": results["documents"][0][idx] if results["documents"] else "",
                    "metadata": results["metadatas"][0][idx] if results["metadatas"] else {},
                    "distance": results["distances"][0][idx] if results["distances"] else 0.0,
                })

        return search_results

    def search_with_citations(
        self,
        query: str,
        n_results: int = 5,
        paper_ids: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[Citation]]:
        """Search and return results with Citation objects for source attribution."""
        results = self.search(query, n_results=n_results, paper_ids=paper_ids)
        citations: list[Citation] = []

        for r in results:
            meta = r.get("metadata", {})
            page_str = meta.get("page_numbers", "")
            page_nums = [int(p) for p in page_str.split(",") if p.strip().isdigit()]

            citations.append(Citation(
                paper_id=meta.get("paper_id", ""),
                paper_title=meta.get("paper_title", ""),
                section=meta.get("heading", ""),
                page_numbers=page_nums,
                relevant_text=r.get("content", "")[:500],
                relevance_score=1.0 - r.get("distance", 0.0),
            ))

        return results, citations

    # ── Management ─────────────────────────────────────────────────

    def delete_paper(self, paper_id: str) -> int:
        """Delete all chunks for a given paper."""
        self._ensure_client()
        # Get all IDs for this paper
        results = self.collection.get(
            where={"paper_id": paper_id},
            include=[],
        )
        if results and results["ids"]:
            self.collection.delete(ids=results["ids"])
            logger.info("vectorstore.paper_deleted", paper_id=paper_id, count=len(results["ids"]))
            return len(results["ids"])
        return 0

    def get_stats(self) -> dict[str, Any]:
        """Get collection statistics."""
        self._ensure_client()
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
            "persist_dir": self.persist_dir,
            "embedding_model": self.embedding_model_name,
        }

    def list_papers(self) -> list[str]:
        """List all unique paper IDs in the store."""
        self._ensure_client()
        results = self.collection.get(include=["metadatas"])
        paper_ids = set()
        if results and results["metadatas"]:
            for meta in results["metadatas"]:
                pid = meta.get("paper_id", "")
                if pid:
                    paper_ids.add(pid)
        return sorted(paper_ids)
