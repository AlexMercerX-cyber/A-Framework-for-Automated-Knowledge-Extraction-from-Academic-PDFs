"""
Pipeline Orchestrator

Ties all modules together into a single ingestion and query pipeline.
Handles the full workflow: PDF → Parse → Chunk → Extract → Index → KG
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

from src.config import settings
from src.parsers import ParserFactory
from src.chunking import SemanticChunker, TextNormalizer
from src.extraction import EntityRelationExtractor
from src.indexing import VectorStore
from src.knowledge_graph import KnowledgeGraphBuilder
from src.rag import RAGEngine
from src.bot import ResearchCopilot
from src.llm_provider import LLMProvider
from src.models import ParsedPaper, TextChunk, Entity, Relation

logger = structlog.get_logger(__name__)


class ScholarPipeline:
    """
    Main orchestrator for the ScholarPipe pipeline.

    Usage:
        pipeline = ScholarPipeline()
        result = pipeline.ingest("path/to/paper.pdf")
        answer = pipeline.ask("What methods were used?")
    """

    def __init__(self):
        settings.ensure_dirs()

        self.llm = LLMProvider()
        self.parser = ParserFactory.get_parser()
        self.chunker = SemanticChunker()
        self.normalizer = TextNormalizer()
        self.extractor = EntityRelationExtractor(llm=self.llm)
        self.vector_store = VectorStore()
        self.kg = KnowledgeGraphBuilder()
        self.rag = RAGEngine(vector_store=self.vector_store, llm=self.llm)
        self.copilot = ResearchCopilot(
            rag_engine=self.rag,
            knowledge_graph=self.kg,
            llm=self.llm,
        )

        # Track ingested papers
        self._papers: dict[str, ParsedPaper] = {}
        self._chunks: dict[str, list[TextChunk]] = {}  # paper_id -> chunks

        # Load existing KG if available
        self._load_existing_kg()

    # ── Ingestion Pipeline ─────────────────────────────────────────

    def ingest(
        self,
        file_path: str | Path,
        extract_entities: bool = True,
        copy_to_uploads: bool = True,
    ) -> dict[str, Any]:
        """
        Full ingestion pipeline for a single PDF.

        Steps:
        1. Parse PDF (layout analysis, section detection)
        2. Normalize text (citations, whitespace, encoding)
        3. Chunk into semantic units
        4. Extract entities and relations (LLM)
        5. Index chunks in vector store
        6. Add to knowledge graph

        Returns:
            Summary dict with paper_id, metadata, stats
        """
        file_path = Path(file_path)
        logger.info("pipeline.ingest.start", file=str(file_path))

        # Optional: copy to uploads directory
        if copy_to_uploads:
            dest = Path(settings.upload_dir) / file_path.name
            if not dest.exists():
                shutil.copy2(file_path, dest)

        # Step 1: Parse
        paper = self.parser.parse(file_path)
        logger.info("pipeline.parsed", paper_id=paper.paper_id, pages=paper.page_count)

        # Step 2: Normalize
        paper.raw_text = self.normalizer.normalize(paper.raw_text)
        for section in paper.sections:
            section.content = self.normalizer.normalize(section.content)

        # Step 3: Chunk
        chunks = self.chunker.chunk_paper(paper)
        logger.info("pipeline.chunked", chunks=len(chunks))

        # Step 4: Extract entities (optional, requires LLM API key)
        entities: list[Entity] = []
        relations: list[Relation] = []
        if extract_entities and (settings.openai_api_key or settings.anthropic_api_key):
            try:
                entities, relations = self.extractor.extract_from_paper(paper, chunks)
                logger.info(
                    "pipeline.extracted",
                    entities=len(entities),
                    relations=len(relations),
                )
            except Exception as e:
                logger.warning("pipeline.extraction_failed", error=str(e))

        # Step 5: Index in vector store
        indexed = self.vector_store.add_chunks(chunks)
        logger.info("pipeline.indexed", count=indexed)

        # Step 6: Add to knowledge graph
        if entities:
            self.kg.add_entities_and_relations(entities, relations)

        # Register parent docs for RAG
        self.rag.register_parent_docs(chunks)

        # Track
        self._papers[paper.paper_id] = paper
        self._chunks[paper.paper_id] = chunks

        # Save KG
        self._save_kg()

        result = {
            "paper_id": paper.paper_id,
            "title": paper.metadata.title,
            "authors": paper.metadata.authors,
            "year": paper.metadata.year,
            "page_count": paper.page_count,
            "sections": len(paper.sections),
            "chunks": len(chunks),
            "entities": len(entities),
            "relations": len(relations),
            "indexed": indexed,
        }
        logger.info("pipeline.ingest.complete", **result)
        return result

    def ingest_directory(
        self,
        dir_path: str | Path,
        extract_entities: bool = True,
    ) -> list[dict[str, Any]]:
        """Ingest all PDFs in a directory."""
        dir_path = Path(dir_path)
        results = []
        pdf_files = sorted(dir_path.glob("*.pdf"))

        for pdf_file in pdf_files:
            try:
                result = self.ingest(pdf_file, extract_entities=extract_entities)
                results.append(result)
            except Exception as e:
                logger.error("pipeline.ingest_failed", file=str(pdf_file), error=str(e))
                results.append({"file": str(pdf_file), "error": str(e)})

        return results

    # ── Query Interface ────────────────────────────────────────────

    def ask(self, question: str, paper_ids: list[str] | None = None) -> dict[str, Any]:
        """Quick Q&A without conversation context."""
        response = self.rag.query(question=question, paper_ids=paper_ids)
        return {
            "answer": response.answer,
            "citations": [c.model_dump() for c in response.citations],
            "confidence": response.confidence,
            "follow_up_questions": response.follow_up_questions,
        }

    def chat(self, session_id: str, message: str) -> dict[str, Any]:
        """Chat with conversational context."""
        response = self.copilot.chat(session_id=session_id, message=message)
        return {
            "answer": response.answer,
            "citations": [c.model_dump() for c in response.citations],
            "confidence": response.confidence,
            "follow_up_questions": response.follow_up_questions,
        }

    def create_session(self, paper_ids: list[str] | None = None) -> str:
        """Create a new chat session."""
        return self.copilot.create_session(paper_ids)

    # ── Knowledge Graph ────────────────────────────────────────────

    def get_kg_stats(self) -> dict[str, Any]:
        return self.kg.get_statistics()

    def export_kg_json(self, output_path: str | None = None) -> dict[str, Any]:
        path = output_path or str(
            Path(settings.processed_dir) / "knowledge_graph.json"
        )
        return self.kg.export_json(path)

    def export_kg_html(self, output_path: str | None = None) -> str:
        path = output_path or str(
            Path(settings.processed_dir) / "knowledge_graph.html"
        )
        return self.kg.export_html(path)

    def search_entities(self, query: str) -> list[dict[str, Any]]:
        entities = self.kg.search_entities(query)
        return [e.model_dump() for e in entities]

    def find_entity_paths(self, source: str, target: str) -> list:
        return self.kg.find_paths(source, target)

    # ── Paper Management ───────────────────────────────────────────

    def list_papers(self) -> list[dict[str, Any]]:
        """List all ingested papers."""
        papers = []
        for pid, paper in self._papers.items():
            papers.append({
                "paper_id": pid,
                "title": paper.metadata.title,
                "authors": paper.metadata.authors,
                "year": paper.metadata.year,
                "page_count": paper.page_count,
                "sections": len(paper.sections),
                "chunks": len(self._chunks.get(pid, [])),
            })
        return papers

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        paper = self._papers.get(paper_id)
        if not paper:
            return None
        return {
            "paper_id": paper.paper_id,
            "metadata": paper.metadata.model_dump(),
            "sections": [
                {
                    "type": s.section_type.value,
                    "heading": s.heading,
                    "content_preview": s.content[:500],
                    "pages": s.page_numbers,
                    "tables": len(s.tables),
                }
                for s in paper.sections
            ],
            "page_count": paper.page_count,
        }

    def delete_paper(self, paper_id: str) -> bool:
        """Delete a paper and all its data."""
        if paper_id not in self._papers:
            return False
        self.vector_store.delete_paper(paper_id)
        del self._papers[paper_id]
        self._chunks.pop(paper_id, None)
        logger.info("pipeline.paper_deleted", paper_id=paper_id)
        return True

    def get_stats(self) -> dict[str, Any]:
        """Get overall pipeline statistics."""
        vs_stats = self.vector_store.get_stats()
        kg_stats = self.kg.get_statistics()
        return {
            "papers": len(self._papers),
            "vector_store": vs_stats,
            "knowledge_graph": kg_stats,
        }

    # ── Persistence ────────────────────────────────────────────────

    def _save_kg(self) -> None:
        """Save knowledge graph to disk."""
        try:
            path = Path(settings.processed_dir) / "knowledge_graph.json"
            self.kg.export_json(path)
        except Exception as e:
            logger.warning("pipeline.kg_save_failed", error=str(e))

    def _load_existing_kg(self) -> None:
        """Load existing knowledge graph if available."""
        try:
            path = Path(settings.processed_dir) / "knowledge_graph.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                self.kg.import_json(data)
                logger.info("pipeline.kg_loaded", entities=len(data.get("entities", [])))
        except Exception as e:
            logger.warning("pipeline.kg_load_failed", error=str(e))
