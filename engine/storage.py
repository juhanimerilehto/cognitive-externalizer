from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_KUZU_MODULE = None
_LANCEDB_MODULE = None


def _load_kuzu():
    global _KUZU_MODULE
    if _KUZU_MODULE is not None:
        return _KUZU_MODULE
    try:
        import kuzu as kuzu_module  # type: ignore

        _KUZU_MODULE = kuzu_module
    except Exception:  # pragma: no cover
        _KUZU_MODULE = False
    return _KUZU_MODULE or None


def _load_lancedb():
    global _LANCEDB_MODULE
    if _LANCEDB_MODULE is not None:
        return _LANCEDB_MODULE
    try:
        import lancedb as lancedb_module  # type: ignore

        _LANCEDB_MODULE = lancedb_module
    except Exception:  # pragma: no cover
        _LANCEDB_MODULE = False
    return _LANCEDB_MODULE or None


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value):
        return asdict(value)
    return value


class JsonStore:
    def __init__(self, path: Path, default: Any) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.write(default)

    def read(self) -> Any:
        with self.path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def write(self, value: Any) -> None:
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, default=_json_default)


class GraphStorage:
    def __init__(self, root: str) -> None:
        kuzu = _load_kuzu()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.backend = "json"
        self.nodes = JsonStore(self.root / "nodes.json", [])
        self.edges = JsonStore(self.root / "edges.json", [])
        self.meta = JsonStore(
            self.root / "meta.json",
            {
                "backend": "json",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "kuzu_enabled": bool(kuzu),
            },
        )
        self._kuzu_db = None
        self._kuzu_conn = None
        if kuzu is not None:
            try:
                self._kuzu_db = kuzu.Database(str(self.root / "kuzu"))
                self._kuzu_conn = kuzu.Connection(self._kuzu_db)
                self._initialize_kuzu()
                self.backend = "kuzu+json"
                meta = self.meta.read()
                meta["backend"] = self.backend
                self.meta.write(meta)
            except Exception:
                self._kuzu_db = None
                self._kuzu_conn = None

    def _initialize_kuzu(self) -> None:
        assert self._kuzu_conn is not None
        self._kuzu_conn.execute(
            """
            CREATE NODE TABLE IF NOT EXISTS nodes(
                id STRING,
                content STRING,
                type STRING,
                state STRING,
                confidence DOUBLE,
                confirmation_count INT64,
                challenge_count INT64,
                created_session STRING,
                created_by STRING,
                last_modified STRING,
                source_query STRING,
                deprecated_reason STRING,
                PRIMARY KEY(id)
            )
            """
        )
        self._kuzu_conn.execute(
            """
            CREATE REL TABLE IF NOT EXISTS relations(
                FROM nodes TO nodes,
                id STRING,
                relation STRING,
                created_by STRING,
                created_session STRING,
                timestamp STRING,
                confidence DOUBLE
            )
            """
        )

    def load_nodes(self) -> list[dict[str, Any]]:
        return self.nodes.read()

    def load_edges(self) -> list[dict[str, Any]]:
        return self.edges.read()

    def save_nodes(self, nodes: list[dict[str, Any]]) -> None:
        self.nodes.write(nodes)
        if self._kuzu_conn is not None:
            self._sync_kuzu(nodes, self.load_edges())

    def save_edges(self, edges: list[dict[str, Any]]) -> None:
        self.edges.write(edges)
        if self._kuzu_conn is not None:
            self._sync_kuzu(self.load_nodes(), edges)

    def _sync_kuzu(self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
        assert self._kuzu_conn is not None
        self._kuzu_conn.execute("MATCH (n:nodes) DETACH DELETE n")
        for node in nodes:
            params = {
                "id": node["id"],
                "content": node["content"],
                "type": node["type"],
                "state": node["state"],
                "confidence": node["confidence"],
                "confirmation_count": node["confirmation_count"],
                "challenge_count": node["challenge_count"],
                "created_session": node["created_session"],
                "created_by": node["created_by"],
                "last_modified": node["last_modified"],
                "source_query": node["source_query"],
                "deprecated_reason": node["deprecated_reason"],
            }
            self._kuzu_conn.execute(
                """
                CREATE (n:nodes {
                    id: $id,
                    content: $content,
                    type: $type,
                    state: $state,
                    confidence: $confidence,
                    confirmation_count: $confirmation_count,
                    challenge_count: $challenge_count,
                    created_session: $created_session,
                    created_by: $created_by,
                    last_modified: $last_modified,
                    source_query: $source_query,
                    deprecated_reason: $deprecated_reason
                })
                """,
                parameters=params,
            )
        for edge in edges:
            params = {
                "source_id": edge["source_id"],
                "target_id": edge["target_id"],
                "id": edge["id"],
                "relation": edge["relation"],
                "created_by": edge["created_by"],
                "created_session": edge["created_session"],
                "timestamp": edge["timestamp"],
                "confidence": edge["confidence"],
            }
            self._kuzu_conn.execute(
                """
                MATCH (a:nodes {id: $source_id}), (b:nodes {id: $target_id})
                CREATE (a)-[:relations {
                    id: $id,
                    relation: $relation,
                    created_by: $created_by,
                    created_session: $created_session,
                    timestamp: $timestamp,
                    confidence: $confidence
                }]->(b)
                """,
                parameters=params,
            )


class VectorStorage:
    def __init__(self, root: str) -> None:
        lancedb = _load_lancedb()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.backend = "json"
        self.vectors = JsonStore(self.root / "vectors.json", [])
        self._db = None
        self._table = None
        if lancedb is not None:
            try:
                self._db = lancedb.connect(str(self.root))
                table_names = set(self._db.table_names())
                if "node_vectors" in table_names:
                    self._table = self._db.open_table("node_vectors")
                self.backend = "lancedb+json"
            except Exception:
                self._db = None
                self._table = None

    def upsert(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        target_dim = len(records[0].get("vector", []))
        existing = {
            record["id"]: record
            for record in self.vectors.read()
            if len(record.get("vector", [])) == target_dim
        }
        for record in records:
            if len(record.get("vector", [])) != target_dim:
                continue
            existing[record["id"]] = record
        payload = list(existing.values())
        self.vectors.write(payload)
        if self._db is not None:
            table_names = set(self._db.table_names())
            recreate = False
            if self._table is not None:
                try:
                    existing_arrow = self._table.to_arrow()
                    if "vector" in existing_arrow.schema.names:
                        vector_type = existing_arrow.schema.field("vector").type
                        existing_dim = getattr(vector_type, "list_size", None)
                        if existing_dim is not None and existing_dim != target_dim:
                            recreate = True
                except Exception:
                    recreate = True
            elif "node_vectors" in table_names:
                recreate = True
            if recreate and "node_vectors" in table_names:
                self._db.drop_table("node_vectors")
                self._table = None
            if self._table is None:
                self._table = self._db.create_table("node_vectors", data=payload, mode="overwrite")
            else:
                self._table = self._db.create_table("node_vectors", data=payload, mode="overwrite")

    def all(self) -> list[dict[str, Any]]:
        return self.vectors.read()


class MarkdownStorage:
    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write_topic(self, topic: str, content: str) -> Path:
        slug = self._slugify(topic)
        path = self.root / "topics" / f"{slug}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def write_session(self, session_id: str, content: str) -> Path:
        path = self.root / "sessions" / f"{session_id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def _slugify(self, value: str) -> str:
        normalized = re.sub(r"[<>:\"/\\|?*]+", "", value.strip().lower())
        normalized = re.sub(r"\s+", "-", normalized)
        normalized = re.sub(r"-{2,}", "-", normalized).strip(".-")
        return normalized or "general"
