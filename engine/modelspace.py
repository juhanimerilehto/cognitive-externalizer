from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError


class ProposedNode(BaseModel):
    content: str
    type: str
    relation_to_seeds: str | None = None


class ProposedEdge(BaseModel):
    source: str
    target: str
    relation: str


class ModelspaceEntry(BaseModel):
    agent: str
    content: str
    confidence: float = Field(ge=0.0, le=1.0)
    proposed_nodes: list[ProposedNode] = Field(default_factory=list)
    proposed_edges: list[ProposedEdge] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


@dataclass
class Modelspace:
    session_id: str
    query_id: str
    user_query: str
    iteration: int
    graph_seeds: list[dict[str, Any]] = field(default_factory=list)
    entries: list[dict[str, Any]] = field(default_factory=list)
    token_budget_remaining: int = 1200
    compression_applied: bool = False

    def add_entry(self, entry: ModelspaceEntry) -> None:
        self.entries.append(entry.model_dump())

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelspaceBuilder:
    def create(self, session_id: str, user_query: str, iteration: int, graph_seeds: list[dict[str, Any]]) -> Modelspace:
        return Modelspace(
            session_id=session_id,
            query_id=str(uuid4()),
            user_query=user_query,
            iteration=iteration,
            graph_seeds=graph_seeds,
        )

    def validate_entry(self, payload: dict[str, Any]) -> ModelspaceEntry | None:
        try:
            return ModelspaceEntry.model_validate(payload)
        except ValidationError:
            return None

    def compress(self, modelspace: Modelspace, token_cap: int) -> Modelspace:
        best_by_agent: dict[str, dict[str, Any]] = {}
        for entry in modelspace.entries:
            current = best_by_agent.get(entry["agent"])
            if current is None or entry["confidence"] > current["confidence"]:
                best_by_agent[entry["agent"]] = entry
        compressed_entries = []
        for entry in best_by_agent.values():
            content_words = entry["content"].split()
            trimmed = " ".join(content_words[:128])
            item = dict(entry)
            item["content"] = trimmed
            if not item.get("flags"):
                item.pop("flags", None)
            compressed_entries.append(item)
        modelspace.entries = compressed_entries
        rendered = json.dumps(modelspace.as_dict())
        if len(rendered.split()) > token_cap:
            overflow = len(rendered.split()) - token_cap
            shrink_by = max(1, math.ceil(overflow / max(1, len(modelspace.entries))))
            for entry in modelspace.entries:
                tokens = entry["content"].split()
                entry["content"] = " ".join(tokens[: max(16, len(tokens) - shrink_by)])
        modelspace.compression_applied = True
        return modelspace
