"""
Shared Pydantic models used across the pipeline.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────

class SectionType(str, Enum):
    TITLE = "title"
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    RELATED_WORK = "related_work"
    METHODOLOGY = "methodology"
    RESULTS = "results"
    DISCUSSION = "discussion"
    CONCLUSION = "conclusion"
    REFERENCES = "references"
    APPENDIX = "appendix"
    OTHER = "other"


class RelationType(str, Enum):
    INCREASES = "increases"
    DECREASES = "decreases"
    CAUSES = "causes"
    CORRELATES = "correlates_with"
    COMPOSED_OF = "composed_of"
    USED_IN = "used_in"
    PRODUCES = "produces"
    INHIBITS = "inhibits"
    ENHANCES = "enhances"
    COMPARES = "compares_to"
    REFERENCES = "references"
    CONTRADICTS = "contradicts"
    SUPPORTS = "supports"
    OTHER = "other"


# ── Paper Models ───────────────────────────────────────────────────────

class PaperMetadata(BaseModel):
    """Metadata extracted from a paper."""
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str = ""
    journal: str = ""
    abstract: str = ""
    keywords: list[str] = Field(default_factory=list)
    citation_count: int | None = None


class PaperSection(BaseModel):
    """A single section of a parsed paper."""
    section_type: SectionType = SectionType.OTHER
    heading: str = ""
    content: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)


class ParsedPaper(BaseModel):
    """Complete parsed representation of a paper."""
    paper_id: str
    file_path: str
    metadata: PaperMetadata = Field(default_factory=PaperMetadata)
    sections: list[PaperSection] = Field(default_factory=list)
    raw_text: str = ""
    page_count: int = 0
    parsed_at: datetime = Field(default_factory=datetime.utcnow)


# ── Chunk Models ───────────────────────────────────────────────────────

class TextChunk(BaseModel):
    """A semantically meaningful chunk of text."""
    chunk_id: str
    paper_id: str
    content: str
    section_type: SectionType = SectionType.OTHER
    heading: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    token_count: int = 0
    # Parent document for parent-document retrieval
    parent_content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Knowledge Graph Models ─────────────────────────────────────────────

class Entity(BaseModel):
    """A knowledge graph entity extracted from text."""
    entity_id: str
    name: str
    entity_type: str  # e.g., "Material", "Method", "Metric", "Concept"
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)
    source_paper_id: str = ""
    source_section: SectionType = SectionType.OTHER


class Relation(BaseModel):
    """A relationship between two entities."""
    relation_id: str
    source_entity_id: str
    target_entity_id: str
    relation_type: RelationType = RelationType.OTHER
    description: str = ""
    confidence: float = 0.0
    evidence: str = ""
    source_paper_id: str = ""


class KnowledgeGraphData(BaseModel):
    """Complete knowledge graph export."""
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    paper_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── Q&A Models ─────────────────────────────────────────────────────────

class Citation(BaseModel):
    """A source citation for an answer."""
    paper_id: str
    paper_title: str = ""
    section: str = ""
    page_numbers: list[int] = Field(default_factory=list)
    relevant_text: str = ""
    relevance_score: float = 0.0


class QAResponse(BaseModel):
    """Response from the Q&A system."""
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    follow_up_questions: list[str] = Field(default_factory=list)


class ConversationTurn(BaseModel):
    """A single turn in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    citations: list[Citation] = Field(default_factory=list)


class ConversationSession(BaseModel):
    """A conversation session with memory."""
    session_id: str
    turns: list[ConversationTurn] = Field(default_factory=list)
    paper_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
