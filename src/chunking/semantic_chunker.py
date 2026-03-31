"""
Semantic Chunker

Instead of splitting text by character count, this module splits by
semantic boundaries: sections, paragraphs, and sentences. It implements
**Parent-Document Retrieval** — small searchable chunks with a pointer
back to the full surrounding paragraph/section for better LLM context.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional

from src.config import settings
from src.models import (
    ParsedPaper,
    PaperSection,
    SectionType,
    TextChunk,
)


class SemanticChunker:
    """
    Split parsed papers into semantically coherent chunks.

    Strategy:
    1. First split by section (Abstract, Methods, etc.)
    2. Within each section, split by paragraph
    3. If a paragraph is too long, split by sentence boundaries
    4. Each chunk stores its parent (full section content) for
       Parent-Document Retrieval at query time
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        min_chunk_size: int = 50,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.min_chunk_size = min_chunk_size

    # ── Public API ─────────────────────────────────────────────────

    def chunk_paper(self, paper: ParsedPaper) -> list[TextChunk]:
        """Chunk an entire parsed paper into semantic units."""
        chunks: list[TextChunk] = []
        chunk_index = 0

        for section in paper.sections:
            # Skip references (not useful for semantic search)
            if section.section_type == SectionType.REFERENCES:
                continue

            parent_content = section.content
            paragraphs = self._split_paragraphs(section.content)

            for para in paragraphs:
                if len(para.strip()) < self.min_chunk_size:
                    continue

                if len(para) <= self.chunk_size:
                    # Paragraph fits in one chunk
                    chunk_id = self._make_chunk_id(paper.paper_id, chunk_index)
                    chunks.append(TextChunk(
                        chunk_id=chunk_id,
                        paper_id=paper.paper_id,
                        content=para.strip(),
                        section_type=section.section_type,
                        heading=section.heading,
                        page_numbers=section.page_numbers,
                        token_count=self._estimate_tokens(para),
                        parent_content=parent_content,
                        metadata={
                            "paper_title": paper.metadata.title,
                            "authors": paper.metadata.authors,
                            "year": paper.metadata.year,
                        },
                    ))
                    chunk_index += 1
                else:
                    # Split long paragraph by sentences with overlap
                    sub_chunks = self._split_with_overlap(para)
                    for sub in sub_chunks:
                        chunk_id = self._make_chunk_id(paper.paper_id, chunk_index)
                        chunks.append(TextChunk(
                            chunk_id=chunk_id,
                            paper_id=paper.paper_id,
                            content=sub.strip(),
                            section_type=section.section_type,
                            heading=section.heading,
                            page_numbers=section.page_numbers,
                            token_count=self._estimate_tokens(sub),
                            parent_content=parent_content,
                            metadata={
                                "paper_title": paper.metadata.title,
                                "authors": paper.metadata.authors,
                                "year": paper.metadata.year,
                            },
                        ))
                        chunk_index += 1

        # Also add tables as separate chunks
        for section in paper.sections:
            for table in section.tables:
                table_text = self._table_to_text(table)
                if len(table_text) < self.min_chunk_size:
                    continue
                chunk_id = self._make_chunk_id(paper.paper_id, chunk_index)
                chunks.append(TextChunk(
                    chunk_id=chunk_id,
                    paper_id=paper.paper_id,
                    content=table_text,
                    section_type=section.section_type,
                    heading=f"Table in {section.heading}",
                    page_numbers=section.page_numbers,
                    token_count=self._estimate_tokens(table_text),
                    parent_content=section.content,
                    metadata={
                        "paper_title": paper.metadata.title,
                        "is_table": True,
                    },
                ))
                chunk_index += 1

        return chunks

    # ── Text Splitting ─────────────────────────────────────────────

    def _split_paragraphs(self, text: str) -> list[str]:
        """Split text into paragraphs (double newline or significant gap)."""
        paragraphs = re.split(r"\n\s*\n", text)
        return [p.strip() for p in paragraphs if p.strip()]

    def _split_with_overlap(self, text: str) -> list[str]:
        """Split text into chunks at sentence boundaries with overlap."""
        sentences = self._split_sentences(text)
        if not sentences:
            return [text]

        chunks: list[str] = []
        current_chunk: list[str] = []
        current_len = 0

        for sentence in sentences:
            sent_len = len(sentence)

            if current_len + sent_len > self.chunk_size and current_chunk:
                # Save the current chunk
                chunks.append(" ".join(current_chunk))

                # Calculate overlap: keep the last N characters worth of sentences
                overlap_chunk: list[str] = []
                overlap_len = 0
                for s in reversed(current_chunk):
                    if overlap_len + len(s) > self.chunk_overlap:
                        break
                    overlap_chunk.insert(0, s)
                    overlap_len += len(s)

                current_chunk = overlap_chunk
                current_len = overlap_len

            current_chunk.append(sentence)
            current_len += sent_len

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences using regex-based rules."""
        # Handle common abbreviations to avoid false splits
        text = re.sub(r"(Mr|Mrs|Ms|Dr|Prof|Fig|Eq|et al|vs|i\.e|e\.g)\.", r"\1<DOT>", text)
        # Split on sentence-ending punctuation followed by space + uppercase
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        # Restore dots
        sentences = [s.replace("<DOT>", ".").strip() for s in sentences]
        return [s for s in sentences if s]

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _make_chunk_id(paper_id: str, index: int) -> str:
        return f"{paper_id}_chunk_{index:04d}"

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token estimate: ~4 chars per token for English."""
        return len(text) // 4

    @staticmethod
    def _table_to_text(table: dict) -> str:
        """Convert a table dict to readable text."""
        lines: list[str] = []
        headers = table.get("headers", [])
        rows = table.get("rows", [])
        if headers:
            lines.append("| " + " | ".join(str(h) for h in headers) + " |")
            lines.append("|" + "|".join("---" for _ in headers) + "|")
        for row in rows:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        return "\n".join(lines)
