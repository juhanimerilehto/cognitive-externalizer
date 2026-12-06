from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MetricsLogger:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_session(self, session_id: str, query: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, Any]:
        state_counts = Counter(node["state"] for node in nodes)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "query": query,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "state_counts": dict(state_counts),
            "average_confidence": round(
                sum(node["confidence"] for node in nodes) / len(nodes), 4
            )
            if nodes
            else 0.0,
            "contradiction_rate": round(
                len([edge for edge in edges if edge["relation"] == "contradicts"]) / max(1, len(edges)),
                4,
            ),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return record
