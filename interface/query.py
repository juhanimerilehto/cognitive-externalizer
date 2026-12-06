from __future__ import annotations

from typing import Any


class GraphQueryInterface:
    def __init__(self, orchestrator: Any | None = None) -> None:
        if orchestrator is None:
            from engine.orchestrator import CognitiveExternalizer

            orchestrator = CognitiveExternalizer()
        self.orchestrator = orchestrator

    def query(self, user_query: str, top_k: int = 5) -> dict[str, Any]:
        nodes = self.orchestrator.graph_manager.search(user_query, top_k)
        node_ids = {node.id for node in nodes}
        edges = [
            edge
            for edge in self.orchestrator.graph_manager.all_edges()
            if edge.source_id in node_ids or edge.target_id in node_ids
        ]
        return {
            "matched_nodes": [node.__dict__ for node in nodes],
            "matched_edges": [edge.__dict__ for edge in edges],
            "markdown_files": sorted(
                str(path) for path in self.orchestrator.graph_manager.markdown_storage.root.glob("*.md")
            ),
        }
