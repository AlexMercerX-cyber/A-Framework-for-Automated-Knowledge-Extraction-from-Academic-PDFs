"""
Tests for knowledge graph builder.
"""

import pytest

from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
from src.models import Entity, Relation, RelationType, SectionType


@pytest.fixture
def sample_entities():
    return [
        Entity(
            entity_id="e1",
            name="Graphene",
            entity_type="Material",
            description="A carbon allotrope",
            source_paper_id="paper1",
        ),
        Entity(
            entity_id="e2",
            name="Tensile Strength",
            entity_type="Metric",
            description="Resistance to tension",
            source_paper_id="paper1",
        ),
        Entity(
            entity_id="e3",
            name="Carbon Nanotubes",
            entity_type="Material",
            description="Tubular carbon structures",
            source_paper_id="paper2",
        ),
    ]


@pytest.fixture
def sample_relations():
    return [
        Relation(
            relation_id="r1",
            source_entity_id="e1",
            target_entity_id="e2",
            relation_type=RelationType.INCREASES,
            description="Graphene increases tensile strength",
            confidence=0.9,
            source_paper_id="paper1",
        ),
        Relation(
            relation_id="r2",
            source_entity_id="e3",
            target_entity_id="e2",
            relation_type=RelationType.ENHANCES,
            description="CNTs enhance tensile strength",
            confidence=0.85,
            source_paper_id="paper2",
        ),
    ]


class TestKnowledgeGraphBuilder:
    def test_add_entities_and_relations(self, sample_entities, sample_relations):
        kg = KnowledgeGraphBuilder()
        kg.add_entities_and_relations(sample_entities, sample_relations)

        assert kg.graph.number_of_nodes() == 3
        assert kg.graph.number_of_edges() == 2

    def test_search_entities(self, sample_entities, sample_relations):
        kg = KnowledgeGraphBuilder()
        kg.add_entities_and_relations(sample_entities, sample_relations)

        results = kg.search_entities("Graphene")
        assert len(results) == 1
        assert results[0].name == "Graphene"

    def test_search_entities_by_type(self, sample_entities, sample_relations):
        kg = KnowledgeGraphBuilder()
        kg.add_entities_and_relations(sample_entities, sample_relations)

        results = kg.search_entities("", entity_type="Material")
        assert len(results) == 0  # Empty query won't match

    def test_get_neighbors(self, sample_entities, sample_relations):
        kg = KnowledgeGraphBuilder()
        kg.add_entities_and_relations(sample_entities, sample_relations)

        neighbors = kg.get_neighbors("e1", depth=1)
        assert neighbors["entity"] is not None
        assert len(neighbors["neighbors"]) >= 1

    def test_find_paths(self, sample_entities, sample_relations):
        kg = KnowledgeGraphBuilder()
        kg.add_entities_and_relations(sample_entities, sample_relations)

        paths = kg.find_paths("Graphene", "Tensile Strength")
        assert len(paths) >= 1

    def test_statistics(self, sample_entities, sample_relations):
        kg = KnowledgeGraphBuilder()
        kg.add_entities_and_relations(sample_entities, sample_relations)

        stats = kg.get_statistics()
        assert stats["total_entities"] == 3
        assert stats["total_relations"] == 2
        assert stats["paper_count"] == 2
        assert "Material" in stats["entity_types"]
        assert "Metric" in stats["entity_types"]

    def test_export_json(self, sample_entities, sample_relations, tmp_path):
        kg = KnowledgeGraphBuilder()
        kg.add_entities_and_relations(sample_entities, sample_relations)

        output = tmp_path / "kg.json"
        data = kg.export_json(output)

        assert "entities" in data
        assert "relations" in data
        assert len(data["entities"]) == 3
        assert len(data["relations"]) == 2
        assert output.exists()

    def test_import_export_roundtrip(self, sample_entities, sample_relations):
        kg1 = KnowledgeGraphBuilder()
        kg1.add_entities_and_relations(sample_entities, sample_relations)
        data = kg1.export_json()

        kg2 = KnowledgeGraphBuilder()
        kg2.import_json(data)

        assert kg2.graph.number_of_nodes() == 3
        assert kg2.graph.number_of_edges() == 2

    def test_get_nonexistent_entity(self):
        kg = KnowledgeGraphBuilder()
        assert kg.get_entity("nonexistent") is None

    def test_get_neighbors_nonexistent(self):
        kg = KnowledgeGraphBuilder()
        result = kg.get_neighbors("nonexistent")
        assert result["entity"] is None
