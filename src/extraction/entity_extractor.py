"""
LLM-powered Entity and Relation Extraction.

Extracts entities (Materials, Methods, Metrics, Concepts) and their
relations from academic text using structured JSON output from LLMs.
"""

from __future__ import annotations

import json
import hashlib
import re
from typing import Any

import structlog

from src.llm_provider import LLMProvider
from src.models import (
    Entity,
    Relation,
    RelationType,
    SectionType,
    TextChunk,
    ParsedPaper,
)

logger = structlog.get_logger(__name__)

# ── Extraction Prompts ──────────────────────────────────────────────

ENTITY_EXTRACTION_SYSTEM = """You are an expert academic knowledge extraction system.
Your task is to extract structured entities and relationships from academic paper text.

Entity Types:
- Material: Physical substances, compounds, chemicals (e.g., "Graphene", "Silicon Dioxide")
- Method: Techniques, algorithms, procedures (e.g., "SEM Imaging", "Gradient Descent")  
- Metric: Measurable quantities, benchmarks (e.g., "Tensile Strength", "F1 Score", "Accuracy")
- Concept: Abstract ideas, theories, phenomena (e.g., "Quantum Tunneling", "Transfer Learning")
- Tool: Software, instruments, equipment (e.g., "TensorFlow", "Mass Spectrometer")
- Dataset: Named datasets (e.g., "ImageNet", "COCO")
- Organization: Labs, universities, companies
- Person: Researchers mentioned in context (not just citations)

Relation Types:
- increases: X increases/improves Y
- decreases: X decreases/reduces Y
- causes: X causes/leads to Y
- correlates_with: X correlates with Y
- composed_of: X is made of/contains Y
- used_in: X is used in Y
- produces: X produces/generates Y
- inhibits: X inhibits/prevents Y
- enhances: X enhances Y
- compares_to: X is compared to Y
- supports: X supports/validates Y
- contradicts: X contradicts Y
- other: Any other relationship

IMPORTANT: Return ONLY valid JSON. No markdown, no explanations."""

ENTITY_EXTRACTION_PROMPT = """Analyze the following academic text and extract all entities and relationships.

Section: {section_type}
Text:
---
{text}
---

Return a JSON object with this exact structure:
{{
  "entities": [
    {{
      "name": "entity name",
      "type": "Material|Method|Metric|Concept|Tool|Dataset|Organization|Person",
      "description": "brief description from context",
      "aliases": ["alternative names if any"]
    }}
  ],
  "relations": [
    {{
      "source": "source entity name",
      "target": "target entity name", 
      "relation_type": "increases|decreases|causes|correlates_with|composed_of|used_in|produces|inhibits|enhances|compares_to|supports|contradicts|other",
      "description": "brief description of the relationship",
      "evidence": "the exact sentence or phrase from the text that supports this relation"
    }}
  ]
}}
"""


class EntityRelationExtractor:
    """
    Extract entities and relations from text chunks using LLMs.

    This module sends text to an LLM with a structured schema prompt,
    parses the JSON response, and returns Entity/Relation models.
    """

    def __init__(self, llm: LLMProvider | None = None):
        self.llm = llm or LLMProvider()

    # ── Public API ─────────────────────────────────────────────────

    def extract_from_chunks(
        self,
        chunks: list[TextChunk],
        paper_id: str = "",
    ) -> tuple[list[Entity], list[Relation]]:
        """Extract entities and relations from a list of text chunks."""
        all_entities: list[Entity] = []
        all_relations: list[Relation] = []
        seen_entities: dict[str, Entity] = {}  # name_lower -> Entity

        for chunk in chunks:
            try:
                entities, relations = self._extract_from_text(
                    text=chunk.content,
                    section_type=chunk.section_type,
                    paper_id=paper_id or chunk.paper_id,
                )
                # De-duplicate entities
                for entity in entities:
                    key = entity.name.lower().strip()
                    if key not in seen_entities:
                        seen_entities[key] = entity
                        all_entities.append(entity)
                    else:
                        # Merge aliases
                        existing = seen_entities[key]
                        for alias in entity.aliases:
                            if alias not in existing.aliases:
                                existing.aliases.append(alias)

                all_relations.extend(relations)

            except Exception as e:
                logger.warning(
                    "extraction.chunk_failed",
                    chunk_id=chunk.chunk_id,
                    error=str(e),
                )
                continue

        logger.info(
            "extraction.complete",
            entities=len(all_entities),
            relations=len(all_relations),
        )
        return all_entities, all_relations

    def extract_from_paper(
        self, paper: ParsedPaper, chunks: list[TextChunk]
    ) -> tuple[list[Entity], list[Relation]]:
        """Extract from a full paper (convenience method)."""
        return self.extract_from_chunks(chunks, paper_id=paper.paper_id)

    # ── Internal Extraction ────────────────────────────────────────

    def _extract_from_text(
        self,
        text: str,
        section_type: SectionType = SectionType.OTHER,
        paper_id: str = "",
    ) -> tuple[list[Entity], list[Relation]]:
        """Extract entities and relations from a single text chunk."""
        if len(text.strip()) < 50:
            return [], []

        prompt = ENTITY_EXTRACTION_PROMPT.format(
            section_type=section_type.value,
            text=text[:4000],  # Limit to avoid token overflow
        )

        response = self.llm.generate(
            prompt=prompt,
            system_prompt=ENTITY_EXTRACTION_SYSTEM,
            temperature=0.1,
        )

        return self._parse_response(response, section_type, paper_id)

    def _parse_response(
        self,
        response: str,
        section_type: SectionType,
        paper_id: str,
    ) -> tuple[list[Entity], list[Relation]]:
        """Parse LLM JSON response into Entity and Relation objects."""
        # Extract JSON from response (handle markdown code blocks)
        json_str = self._extract_json(response)
        if not json_str:
            return [], []

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning("extraction.json_parse_failed", error=str(e))
            return [], []

        entities: list[Entity] = []
        relations: list[Relation] = []
        entity_name_to_id: dict[str, str] = {}

        # Parse entities
        for ent_data in data.get("entities", []):
            name = ent_data.get("name", "").strip()
            if not name:
                continue
            entity_id = self._make_id(f"entity_{paper_id}_{name}")
            entity_name_to_id[name.lower()] = entity_id

            entities.append(Entity(
                entity_id=entity_id,
                name=name,
                entity_type=ent_data.get("type", "Concept"),
                description=ent_data.get("description", ""),
                aliases=ent_data.get("aliases", []),
                source_paper_id=paper_id,
                source_section=section_type,
            ))

        # Parse relations
        for rel_data in data.get("relations", []):
            source_name = rel_data.get("source", "").strip().lower()
            target_name = rel_data.get("target", "").strip().lower()

            source_id = entity_name_to_id.get(source_name, "")
            target_id = entity_name_to_id.get(target_name, "")

            if not source_id or not target_id:
                continue

            rel_type_str = rel_data.get("relation_type", "other")
            try:
                rel_type = RelationType(rel_type_str)
            except ValueError:
                rel_type = RelationType.OTHER

            relation_id = self._make_id(f"rel_{source_id}_{target_id}_{rel_type.value}")

            relations.append(Relation(
                relation_id=relation_id,
                source_entity_id=source_id,
                target_entity_id=target_id,
                relation_type=rel_type,
                description=rel_data.get("description", ""),
                confidence=0.85,  # Default confidence for LLM extraction
                evidence=rel_data.get("evidence", ""),
                source_paper_id=paper_id,
            ))

        return entities, relations

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON from potentially markdown-wrapped response."""
        # Try to find JSON in code block
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S)
        if match:
            return match.group(1).strip()
        # Try to find raw JSON object
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return match.group(0)
        return ""

    @staticmethod
    def _make_id(seed: str) -> str:
        return hashlib.sha256(seed.encode()).hexdigest()[:12]
