"""
Tests for entity extraction.
"""

import pytest
from unittest.mock import MagicMock, patch

from src.extraction.entity_extractor import EntityRelationExtractor
from src.models import SectionType, TextChunk


class TestEntityExtractor:
    """Test entity and relation extraction."""

    def test_extract_json(self):
        """Test JSON extraction from LLM responses."""
        # Plain JSON
        json_str = EntityRelationExtractor._extract_json('{"entities": [], "relations": []}')
        assert json_str == '{"entities": [], "relations": []}'

        # Markdown-wrapped JSON
        json_str = EntityRelationExtractor._extract_json(
            '```json\n{"entities": [], "relations": []}\n```'
        )
        assert json_str == '{"entities": [], "relations": []}'

        # No JSON
        json_str = EntityRelationExtractor._extract_json("No JSON here")
        assert json_str == ""

    def test_make_id(self):
        id1 = EntityRelationExtractor._make_id("test_seed_1")
        id2 = EntityRelationExtractor._make_id("test_seed_1")
        id3 = EntityRelationExtractor._make_id("test_seed_2")
        assert id1 == id2
        assert id1 != id3
        assert len(id1) == 12

    def test_parse_response_valid(self):
        """Test parsing a valid LLM response."""
        extractor = EntityRelationExtractor(llm=MagicMock())
        response = '''
        {
            "entities": [
                {"name": "Graphene", "type": "Material", "description": "A carbon allotrope", "aliases": ["graphite sheet"]},
                {"name": "Tensile Strength", "type": "Metric", "description": "Resistance to breaking under tension", "aliases": []}
            ],
            "relations": [
                {
                    "source": "Graphene",
                    "target": "Tensile Strength",
                    "relation_type": "increases",
                    "description": "Graphene increases tensile strength",
                    "evidence": "Adding graphene increased tensile strength by 40%"
                }
            ]
        }
        '''

        entities, relations = extractor._parse_response(
            response, SectionType.RESULTS, "paper123"
        )

        assert len(entities) == 2
        assert entities[0].name == "Graphene"
        assert entities[0].entity_type == "Material"
        assert len(entities[0].aliases) == 1

        assert len(relations) == 1
        assert relations[0].relation_type.value == "increases"
        assert relations[0].confidence == 0.85

    def test_parse_response_invalid_json(self):
        """Test handling of invalid JSON."""
        extractor = EntityRelationExtractor(llm=MagicMock())
        entities, relations = extractor._parse_response(
            "This is not JSON", SectionType.OTHER, "paper123"
        )
        assert len(entities) == 0
        assert len(relations) == 0

    def test_parse_response_empty(self):
        """Test handling of empty response."""
        extractor = EntityRelationExtractor(llm=MagicMock())
        entities, relations = extractor._parse_response(
            '{"entities": [], "relations": []}',
            SectionType.OTHER,
            "paper123",
        )
        assert len(entities) == 0
        assert len(relations) == 0
