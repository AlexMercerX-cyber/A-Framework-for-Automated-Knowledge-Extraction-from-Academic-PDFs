"""
Knowledge Graph Builder

Builds and manages a knowledge graph from extracted entities and relations
using NetworkX. Supports JSON/GEXF export and interactive HTML visualization.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import structlog

from src.models import (
    Entity,
    Relation,
    KnowledgeGraphData,
)

logger = structlog.get_logger(__name__)


class KnowledgeGraphBuilder:
    """
    Build and query a knowledge graph from academic paper entities/relations.

    Features:
    - Add entities and relations from multiple papers
    - Merge duplicate entities across papers
    - Export to JSON, GEXF, or interactive HTML (via pyvis)
    - Query graph for paths, neighbors, and subgraphs
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self._entity_map: dict[str, Entity] = {}  # entity_id -> Entity
        self._relation_map: dict[str, Relation] = {}
        self._paper_ids: set[str] = set()

    # ── Adding Data ────────────────────────────────────────────────

    def add_entities_and_relations(
        self,
        entities: list[Entity],
        relations: list[Relation],
    ) -> None:
        """Add entities and relations to the knowledge graph."""
        # Add entities as nodes
        for entity in entities:
            self._entity_map[entity.entity_id] = entity
            self.graph.add_node(
                entity.entity_id,
                name=entity.name,
                entity_type=entity.entity_type,
                description=entity.description,
                aliases=entity.aliases,
                source_paper_id=entity.source_paper_id,
                source_section=entity.source_section.value,
            )
            if entity.source_paper_id:
                self._paper_ids.add(entity.source_paper_id)

        # Add relations as edges
        for relation in relations:
            self._relation_map[relation.relation_id] = relation
            if (
                self.graph.has_node(relation.source_entity_id)
                and self.graph.has_node(relation.target_entity_id)
            ):
                self.graph.add_edge(
                    relation.source_entity_id,
                    relation.target_entity_id,
                    relation_id=relation.relation_id,
                    relation_type=relation.relation_type.value,
                    description=relation.description,
                    confidence=relation.confidence,
                    evidence=relation.evidence,
                    source_paper_id=relation.source_paper_id,
                )

        logger.info(
            "kg.data_added",
            entities=len(entities),
            relations=len(relations),
            total_nodes=self.graph.number_of_nodes(),
            total_edges=self.graph.number_of_edges(),
        )

    # ── Querying ───────────────────────────────────────────────────

    def get_entity(self, entity_id: str) -> Entity | None:
        """Get entity by ID."""
        return self._entity_map.get(entity_id)

    def search_entities(self, query: str, entity_type: str | None = None) -> list[Entity]:
        """Search entities by name (case-insensitive)."""
        query_lower = query.lower()
        results = []
        for entity in self._entity_map.values():
            name_match = query_lower in entity.name.lower()
            alias_match = any(query_lower in a.lower() for a in entity.aliases)
            type_match = entity_type is None or entity.entity_type.lower() == entity_type.lower()
            if (name_match or alias_match) and type_match:
                results.append(entity)
        return results

    def get_neighbors(self, entity_id: str, depth: int = 1) -> dict[str, Any]:
        """Get neighbors of an entity up to a certain depth."""
        if entity_id not in self.graph:
            return {"entity": None, "neighbors": []}

        entity = self._entity_map.get(entity_id)
        neighbors: list[dict[str, Any]] = []

        # BFS up to depth
        visited = {entity_id}
        queue = [(entity_id, 0)]

        while queue:
            current_id, current_depth = queue.pop(0)
            if current_depth >= depth:
                continue

            # Outgoing edges
            for _, target, data in self.graph.out_edges(current_id, data=True):
                if target not in visited:
                    visited.add(target)
                    target_entity = self._entity_map.get(target)
                    if target_entity:
                        neighbors.append({
                            "entity": target_entity.model_dump(),
                            "relation": data.get("relation_type", ""),
                            "direction": "outgoing",
                            "depth": current_depth + 1,
                        })
                    queue.append((target, current_depth + 1))

            # Incoming edges
            for source, _, data in self.graph.in_edges(current_id, data=True):
                if source not in visited:
                    visited.add(source)
                    source_entity = self._entity_map.get(source)
                    if source_entity:
                        neighbors.append({
                            "entity": source_entity.model_dump(),
                            "relation": data.get("relation_type", ""),
                            "direction": "incoming",
                            "depth": current_depth + 1,
                        })
                    queue.append((source, current_depth + 1))

        return {
            "entity": entity.model_dump() if entity else None,
            "neighbors": neighbors,
        }

    def find_paths(
        self, source_name: str, target_name: str, max_length: int = 4
    ) -> list[list[dict[str, Any]]]:
        """Find all paths between two entities (by name)."""
        source_entities = self.search_entities(source_name)
        target_entities = self.search_entities(target_name)

        paths_result: list[list[dict[str, Any]]] = []

        for src in source_entities:
            for tgt in target_entities:
                try:
                    for path in nx.all_simple_paths(
                        self.graph, src.entity_id, tgt.entity_id, cutoff=max_length
                    ):
                        path_data: list[dict[str, Any]] = []
                        for i, node_id in enumerate(path):
                            entity = self._entity_map.get(node_id)
                            edge_data = None
                            if i < len(path) - 1:
                                edge_data = self.graph.get_edge_data(path[i], path[i + 1])
                            path_data.append({
                                "entity": entity.model_dump() if entity else {"id": node_id},
                                "edge_to_next": edge_data,
                            })
                        paths_result.append(path_data)
                except nx.NetworkXNoPath:
                    continue

        return paths_result

    def get_statistics(self) -> dict[str, Any]:
        """Get graph statistics."""
        entity_types: dict[str, int] = {}
        for entity in self._entity_map.values():
            t = entity.entity_type
            entity_types[t] = entity_types.get(t, 0) + 1

        relation_types: dict[str, int] = {}
        for _, _, data in self.graph.edges(data=True):
            t = data.get("relation_type", "unknown")
            relation_types[t] = relation_types.get(t, 0) + 1

        return {
            "total_entities": self.graph.number_of_nodes(),
            "total_relations": self.graph.number_of_edges(),
            "entity_types": entity_types,
            "relation_types": relation_types,
            "paper_count": len(self._paper_ids),
            "connected_components": nx.number_weakly_connected_components(self.graph),
        }

    # ── Export ──────────────────────────────────────────────────────

    def export_json(self, output_path: str | Path | None = None) -> dict[str, Any]:
        """Export knowledge graph to JSON."""
        data = KnowledgeGraphData(
            entities=list(self._entity_map.values()),
            relations=list(self._relation_map.values()),
            paper_ids=sorted(self._paper_ids),
        )
        result = data.model_dump(mode="json")

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(result, f, indent=2, default=str)
            logger.info("kg.exported_json", path=str(output_path))

        return result

    def export_html(self, output_path: str | Path = "knowledge_graph.html") -> str:
        """Export interactive HTML visualization using pyvis."""
        from pyvis.network import Network

        net = Network(
            height="800px",
            width="100%",
            bgcolor="#1a1a2e",
            font_color="white",
            directed=True,
        )
        net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=200)

        # Color map for entity types
        colors = {
            "Material": "#e74c3c",
            "Method": "#3498db",
            "Metric": "#2ecc71",
            "Concept": "#f39c12",
            "Tool": "#9b59b6",
            "Dataset": "#1abc9c",
            "Organization": "#e67e22",
            "Person": "#95a5a6",
        }

        for entity_id, entity in self._entity_map.items():
            color = colors.get(entity.entity_type, "#cccccc")
            net.add_node(
                entity_id,
                label=entity.name,
                color=color,
                title=f"{entity.entity_type}: {entity.description}",
                size=20 + self.graph.degree(entity_id) * 3,
            )

        for source, target, data in self.graph.edges(data=True):
            net.add_edge(
                source,
                target,
                title=data.get("description", ""),
                label=data.get("relation_type", ""),
                color="#666666",
            )

        output_path = str(output_path)
        net.save_graph(output_path)
        logger.info("kg.exported_html", path=output_path)
        return output_path

    def export_gexf(self, output_path: str | Path) -> str:
        """Export to GEXF format (for Gephi)."""
        output_path = str(output_path)
        nx.write_gexf(self.graph, output_path)
        logger.info("kg.exported_gexf", path=output_path)
        return output_path

    # ── Import ─────────────────────────────────────────────────────

    def import_json(self, data: dict[str, Any]) -> None:
        """Import knowledge graph from JSON data."""
        kg_data = KnowledgeGraphData(**data)
        self.add_entities_and_relations(kg_data.entities, kg_data.relations)
        self._paper_ids.update(kg_data.paper_ids)
