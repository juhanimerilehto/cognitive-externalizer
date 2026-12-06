from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from ce_config import CONFIG
from engine.storage import GraphStorage, MarkdownStorage, VectorStorage


NodeType = Literal["claim", "concept", "uncertainty", "conflict"]
NodeState = Literal["ACTIVE", "CHALLENGED", "DEPRECATED", "CONTESTED"]
EdgeRelation = Literal["supports", "contradicts", "refines", "depends_on"]
NodeNamespace = Literal["knowledge", "reasoning"]

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "between",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "same",
    "the",
    "to",
    "what",
    "which",
    "with",
}

PLACEHOLDER_PATTERNS = [
    r"\bprimary claim about\b",
    r"\bkey concept framing\b",
    r"\bmerged synthesis for\b",
    r"\buncertainty around assumptions\b",
    r"\bdo not\b",
    r"\breturn exactly\b",
    r"\boutput only json\b",
    r"<think>",
    r"\buser question:\b",
    r"\bgraph seeds:\b",
]

META_KNOWLEDGE_PATTERNS = [
    r"\bmain concept being examined\b",
    r"\bshould be defined\b",
    r"\ba useful explanation\b",
    r"\bshould describe\b",
    r"\brefers to both the system and the model type\b",
    r"\bcurrent definition\b",
    r"\bthe question asks\b",
    r"\bthis session examined\b",
    r"\bshould combine purpose\b",
    r"\bconcrete functional terms\b",
]

NEGATION_MARKERS = {
    "not",
    "never",
    "no",
    "isn t",
    "isnt",
    "aren t",
    "arent",
    "without",
    "rather than",
}

CONTROLLED_CASCADE_CONCEPTS = {
    "language models": [
        "language model",
        "language models",
        "large language model",
        "large language models",
    ],
    "neural networks": [
        "artificial neural network",
        "artificial neural networks",
        "neural network",
        "neural networks",
        "large-scale neural networks",
    ],
    "transformers": [
        "transformer",
        "transformers",
        "transformer architecture",
        "transformer architectures",
    ],
    "deep learning": [
        "deep learning",
        "deep learning architecture",
        "deep learning architectures",
        "deep learning models",
    ],
    "text corpora": [
        "text corpora",
        "massive text corpora",
        "vast text corpora",
        "large text corpora",
    ],
    "next-token prediction": [
        "next token",
        "next tokens",
        "predict next token",
        "predict next tokens",
        "predict the next token",
    ],
    "machine learning": [
        "machine learning",
    ],
    "attention mechanisms": [
        "attention mechanism",
        "attention mechanisms",
        "self attention",
        "self-attention",
    ],
}

CASCADE_CONCEPT_DEFINITIONS = {
    "language models": "Language models are systems that estimate the probability of sequences of language tokens from training data.",
    "neural networks": "Neural networks are computational models made of interconnected layers that learn patterns from data.",
    "transformers": "Transformers are neural network architectures that use attention mechanisms to model relationships within sequences.",
    "deep learning": "Deep learning is a machine learning approach that uses multi-layer neural networks to learn complex representations.",
    "text corpora": "Text corpora are large collections of written language used to train and evaluate language models.",
    "next-token prediction": "Next-token prediction is the task of estimating the most likely next token in a sequence from prior context.",
    "machine learning": "Machine learning is a field of computing in which systems learn patterns from data to make predictions or decisions.",
    "attention mechanisms": "Attention mechanisms let models weight different parts of the input context when producing representations or predictions.",
}

CASCADE_CONCEPT_PRIORITY = {
    "language models": 10,
    "transformers": 9,
    "neural networks": 8,
    "deep learning": 7,
    "machine learning": 6,
    "text corpora": 5,
    "next-token prediction": 4,
    "attention mechanisms": 3,
}


@dataclass
class Node:
    id: str
    content: str
    type: NodeType
    state: NodeState
    confidence: float
    confirmation_count: int
    challenge_count: int
    created_session: str
    created_by: str
    last_modified: str
    embedding: list[float]
    source_query: str
    namespace: NodeNamespace = "reasoning"
    topic_slug: str = "general"
    canonical: bool = False
    topic_promoted: bool = False
    deprecated_reason: str = ""


@dataclass
class Edge:
    id: str
    source_id: str
    target_id: str
    relation: EdgeRelation
    created_by: str
    created_session: str
    timestamp: str
    confidence: float


class GraphManager:
    def __init__(
        self,
        graph_storage: GraphStorage,
        vector_storage: VectorStorage,
        markdown_storage: MarkdownStorage,
        embedder: Any,
    ) -> None:
        self.graph_storage = graph_storage
        self.vector_storage = vector_storage
        self.markdown_storage = markdown_storage
        self.embedder = embedder
        self.session_votes: dict[str, set[str]] = defaultdict(set)

    def all_nodes(self) -> list[Node]:
        hydrated = []
        for node in self.graph_storage.load_nodes():
            payload = dict(node)
            payload.setdefault("namespace", "reasoning")
            payload.setdefault("topic_slug", self._slugify_query(payload.get("source_query", "")))
            payload.setdefault("canonical", payload["namespace"] == "knowledge")
            payload.setdefault("topic_promoted", False)
            payload.setdefault("deprecated_reason", "")
            hydrated.append(Node(**payload))
        return hydrated

    def all_edges(self) -> list[Edge]:
        return [Edge(**edge) for edge in self.graph_storage.load_edges()]

    def get_node(self, node_id: str) -> Node | None:
        for node in self.all_nodes():
            if node.id == node_id:
                return node
        return None

    def search(self, query: str, top_k: int, topic_slug: str | None = None) -> list[Node]:
        query_embedding = self.embedder.embed(query)
        query_terms = self._content_terms(query)
        nodes = self.all_nodes()
        ranked = sorted(nodes, key=lambda node: self._rank_node(node, query_embedding, query_terms, topic_slug), reverse=True)
        if topic_slug:
            filtered = [node for node in ranked if self._is_topic_relevant(node, query_terms, topic_slug)]
        else:
            filtered = ranked
        knowledge = [node for node in filtered if node.namespace == "knowledge" and node.state != "DEPRECATED"]
        if knowledge:
            return knowledge[:top_k]
        active = [node for node in filtered if node.state != "DEPRECATED"]
        if active:
            return active[:top_k]
        knowledge = [node for node in ranked if node.namespace == "knowledge" and node.state != "DEPRECATED"]
        if knowledge:
            return knowledge[:top_k]
        active = [node for node in ranked if node.state != "DEPRECATED"]
        return active[:top_k]

    def create_node(
        self,
        content: str,
        node_type: NodeType,
        created_session: str,
        created_by: str,
        source_query: str,
        confidence: float | None = None,
        state: NodeState = "ACTIVE",
        namespace_override: NodeNamespace | None = None,
        topic_promoted: bool = False,
    ) -> Node | None:
        cleaned_content = self._clean_content(content)
        if not self._should_persist(cleaned_content, node_type):
            return None
        topic_slug = self._slugify_query(source_query)
        namespace = namespace_override or self._classify_namespace(cleaned_content, node_type, created_by)
        if namespace == "knowledge":
            existing = self._find_existing_knowledge(cleaned_content, node_type, topic_slug)
            if existing is not None:
                existing.confidence = max(existing.confidence, confidence if confidence is not None else existing.confidence)
                existing.confirmation_count += 1
                existing.canonical = True
                existing.namespace = "knowledge"
                existing.topic_promoted = existing.topic_promoted or topic_promoted
                return self.update_node(existing)
        node = Node(
            id=str(uuid4()),
            content=cleaned_content,
            type=node_type,
            state=state,
            confidence=confidence if confidence is not None else CONFIG["base_confidence"],
            confirmation_count=0,
            challenge_count=0,
            created_session=created_session,
            created_by=created_by,
            last_modified=datetime.now(timezone.utc).isoformat(),
            embedding=self.embedder.embed(cleaned_content),
            source_query=source_query,
            namespace=namespace,
            topic_slug=topic_slug,
            canonical=namespace == "knowledge",
            topic_promoted=topic_promoted if namespace == "knowledge" else False,
        )
        nodes = self.graph_storage.load_nodes()
        nodes.append(asdict(node))
        self.graph_storage.save_nodes(nodes)
        self.vector_storage.upsert(
            [
                {
                    "id": node.id,
                    "content": node.content,
                    "vector": node.embedding,
                    "state": node.state,
                    "namespace": node.namespace,
                }
            ]
        )
        return node

    def update_node(self, updated: Node) -> Node:
        nodes = self.graph_storage.load_nodes()
        updated.last_modified = datetime.now(timezone.utc).isoformat()
        payload = asdict(updated)
        for index, node in enumerate(nodes):
            if node["id"] == updated.id:
                nodes[index] = payload
                break
        self.graph_storage.save_nodes(nodes)
        self.vector_storage.upsert(
            [
                {
                    "id": updated.id,
                    "content": updated.content,
                    "vector": updated.embedding,
                    "state": updated.state,
                    "namespace": updated.namespace,
                }
            ]
        )
        return updated

    def create_edge(
        self,
        source_id: str,
        target_id: str,
        relation: EdgeRelation,
        created_by: str,
        created_session: str,
        confidence: float,
    ) -> Edge | None:
        if source_id == target_id:
            return None
        if relation == "contradicts":
            source = self.get_node(source_id)
            target = self.get_node(target_id)
            if source is None or target is None:
                return None
            if not self._is_valid_contradiction(source, target):
                return None
        for existing in self.all_edges():
            if existing.source_id == source_id and existing.target_id == target_id and existing.relation == relation:
                return existing
        edge = Edge(
            id=str(uuid4()),
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            created_by=created_by,
            created_session=created_session,
            timestamp=datetime.now(timezone.utc).isoformat(),
            confidence=confidence,
        )
        edges = self.graph_storage.load_edges()
        edges.append(asdict(edge))
        self.graph_storage.save_edges(edges)
        if relation == "contradicts":
            self._mark_contested(source_id, target_id)
        return edge

    def cascade_concepts(self, session_id: str, source_query: str, nodes: list[Node]) -> tuple[list[Node], list[Edge]]:
        if not CONFIG.get("controlled_cascade", False):
            return [], []
        created_nodes: list[Node] = []
        created_edges: list[Edge] = []
        linked: set[str] = set()
        promoted_topic_count = 0
        max_linked = CONFIG.get("max_linked_concepts_per_session", 6)
        max_promoted = CONFIG.get("max_promoted_concepts_per_session", 3)
        for node in nodes:
            if node.namespace != "knowledge" or not node.canonical:
                continue
            for concept in self._extract_cascade_concepts(node.content):
                if concept in linked:
                    continue
                if len(linked) >= max_linked:
                    break
                promote_topic = promoted_topic_count < max_promoted
                concept_node = self.create_node(
                    content=self._concept_statement(concept, source_query),
                    node_type="concept",
                    created_session=session_id,
                    created_by="Cascade",
                    source_query=concept,
                    confidence=max(0.6, min(node.confidence - 0.1, 0.9)),
                    namespace_override="knowledge",
                    topic_promoted=promote_topic,
                )
                if concept_node is None:
                    continue
                edge = self.create_edge(
                    source_id=node.id,
                    target_id=concept_node.id,
                    relation="depends_on",
                    created_by="Cascade",
                    created_session=session_id,
                    confidence=concept_node.confidence,
                )
                linked.add(concept)
                if concept_node.topic_promoted:
                    promoted_topic_count += 1
                created_nodes.append(concept_node)
                if edge is not None:
                    created_edges.append(edge)
        return created_nodes, created_edges

    def confirm_node(self, node: Node) -> Node:
        delta = CONFIG["confirmation_delta"] / math.log(node.confirmation_count + 2)
        node.confidence = min(node.confidence + delta, 0.99)
        node.confirmation_count += 1
        if node.state == "CHALLENGED":
            node.state = "ACTIVE"
        return self.update_node(node)

    def challenge_node(self, node: Node, agent_name: str, reason: str) -> tuple[Node, bool]:
        node.confidence = max(node.confidence - CONFIG["challenge_penalty"], 0.01)
        node.challenge_count += 1
        self.session_votes[node.id].add(agent_name)
        deprecated = False
        if len(self.session_votes[node.id]) >= CONFIG["quorum_threshold"]:
            node.state = "DEPRECATED"
            node.deprecated_reason = reason
            deprecated = True
        elif node.state != "DEPRECATED":
            node.state = "CHALLENGED"
        updated = self.update_node(node)
        return updated, deprecated

    def write_markdown(
        self,
        topic: str,
        session_id: str,
        source_query: str | None = None,
        report_markdown: str | None = None,
        session_answer: str | None = None,
    ) -> dict[str, str]:
        topic_slug = self._slugify_query(source_query or topic)
        topic_nodes = self.topic_nodes(topic_slug, namespace="knowledge")
        session_nodes = self.session_nodes(session_id)
        session_edges = [edge for edge in self.all_edges() if edge.created_session == session_id]
        topic_edges = self._topic_edges(topic_slug)

        topic_markdown = self._render_topic_markdown(topic, topic_slug, topic_nodes, topic_edges)
        session_markdown = self._render_session_markdown(
            topic=topic,
            session_id=session_id,
            source_query=source_query or topic,
            report_markdown=report_markdown or "",
            session_answer=session_answer or "",
            session_nodes=session_nodes,
            session_edges=session_edges,
        )
        topic_path = self.markdown_storage.write_topic(topic, topic_markdown)
        session_path = self.markdown_storage.write_session(session_id, session_markdown)
        return {"topic": str(topic_path), "session": str(session_path)}

    def write_concept_topics(self, nodes: list[Node]) -> list[str]:
        concept_paths: list[str] = []
        seen: set[str] = set()
        for node in nodes:
            if node.namespace != "knowledge":
                continue
            if not node.topic_promoted:
                continue
            if node.topic_slug in seen:
                continue
            seen.add(node.topic_slug)
            topic_nodes = self.topic_nodes(node.topic_slug, namespace="knowledge")
            if not topic_nodes:
                continue
            topic_markdown = self._render_topic_markdown(node.topic_slug.replace("-", " "), node.topic_slug, topic_nodes, self._topic_edges(node.topic_slug))
            concept_paths.append(str(self.markdown_storage.write_topic(node.topic_slug, topic_markdown)))
        return concept_paths

    def topic_nodes(self, topic_slug: str, namespace: NodeNamespace | None = None) -> list[Node]:
        nodes = [node for node in self.all_nodes() if node.topic_slug == topic_slug]
        if namespace is not None:
            nodes = [node for node in nodes if node.namespace == namespace]
        return nodes

    def session_nodes(self, session_id: str) -> list[Node]:
        return [node for node in self.all_nodes() if node.created_session == session_id]

    def _render_topic_markdown(self, topic: str, topic_slug: str, nodes: list[Node], edges: list[Edge]) -> str:
        now = datetime.now()
        definitions = self._deduplicate_nodes([node for node in nodes if node.type == "claim" and node.canonical])
        concepts = self._deduplicate_nodes([node for node in nodes if node.type == "concept" and node.canonical])
        uncertainties = self._deduplicate_nodes([node for node in nodes if node.type == "uncertainty"])
        contradictions = self._unique_contradictions(
            [
                edge
                for edge in edges
                if self._edge_belongs_to_topic(edge, topic_slug)
            ]
        )
        related_concepts = self._related_concepts(topic_slug)
        definition_node, core_claims, core_concepts = self._select_topic_sections(definitions, concepts)
        lines = [
            f"# {self._display_topic_title(topic)}",
            "",
            f"**Created:** {now.date()}  ",
            f"**Last Updated:** {now.date()}  ",
            f"**Canonical Knowledge Nodes:** {len(nodes)}  ",
            f"**Active Contradictions:** {len(contradictions)}  ",
            "",
            "---",
            "",
            "## Definition",
        ]
        if definition_node is not None:
            lines.append(definition_node.content)
        else:
            lines.append("No canonical definition has been stabilized for this topic yet.")
        lines.extend(["", "## Core Knowledge"])
        for node in core_claims + core_concepts:
            lines.append(f"- {node.content}")
        if not (core_claims or core_concepts):
            lines.append("- No additional canonical knowledge has been curated yet.")
        lines.extend(["", "## Open Questions And Uncertainties"])
        if uncertainties:
            for node in uncertainties:
                lines.append(f"- {node.content}")
        else:
            lines.append("- None currently recorded.")
        lines.extend(["", "## Related Concepts"])
        if related_concepts:
            for concept in related_concepts:
                lines.append(f"- [[{concept.topic_slug}]]: {concept.content}")
        else:
            lines.append("- None currently promoted.")
        lines.extend(["", "## Contradictions"])
        if contradictions:
            for edge in contradictions:
                source = self.get_node(edge.source_id)
                target = self.get_node(edge.target_id)
                if source and target:
                    lines.append(f'- "{source.content}" <-> "{target.content}"')
        else:
            lines.append("- None currently recorded.")
        lines.extend(["", "## Session History", f"- [[session-{topic_slug}]]"])
        return "\n".join(lines) + "\n"

    def _render_session_markdown(
        self,
        topic: str,
        session_id: str,
        source_query: str,
        report_markdown: str,
        session_answer: str,
        session_nodes: list[Node],
        session_edges: list[Edge],
    ) -> str:
        knowledge_nodes = [node for node in session_nodes if node.namespace == "knowledge"]
        reasoning_nodes = [node for node in session_nodes if node.namespace == "reasoning"]
        cascaded_nodes = [node for node in knowledge_nodes if node.created_by == "Cascade"]
        topic_slug = self._slugify_query(source_query)
        contradictions = self._unique_contradictions(
            [
                edge
                for edge in session_edges
                if edge.relation == "contradicts" and self._edge_belongs_to_topic(edge, topic_slug, session_nodes)
            ]
        )
        lines = [
            f"# Session {session_id}",
            "",
            f"**Topic:** {topic}  ",
            f"**Query:** {source_query}  ",
            f"**Knowledge Nodes Added:** {len(knowledge_nodes)}  ",
            f"**Reasoning Nodes Added:** {len(reasoning_nodes)}  ",
            "",
            "---",
            "",
            "## Human Report",
            report_markdown.strip() or "No session report available.",
            "",
            "## Reader Answer",
            session_answer.strip() or "No reader answer was produced.",
            "",
            "## Canonical Additions",
        ]
        if knowledge_nodes:
            for node in self._deduplicate_nodes(knowledge_nodes):
                lines.append(f"- [{node.type}] {node.content}")
        else:
            lines.append("- No new canonical knowledge was accepted this session.")
        lines.extend(["", "## Cascaded Concepts"])
        if cascaded_nodes:
            for node in self._deduplicate_nodes(cascaded_nodes):
                suffix = " (promoted topic)" if node.topic_promoted else " (linked concept)"
                lines.append(f"- [[{node.topic_slug}]]: {node.content}{suffix}")
        else:
            lines.append("- No related concepts were promoted in this session.")
        lines.extend(["", "## Reasoning Trace"])
        if reasoning_nodes:
            for node in self._deduplicate_nodes(reasoning_nodes):
                lines.append(f"- [{node.created_by}/{node.type}] {node.content}")
        else:
            lines.append("- No transient reasoning nodes were captured.")
        lines.extend(["", "## Contradictions Raised"])
        if contradictions:
            for edge in contradictions:
                source = self.get_node(edge.source_id)
                target = self.get_node(edge.target_id)
                if source and target:
                    lines.append(f'- "{source.content}" <-> "{target.content}"')
        else:
            lines.append("- None.")
        lines.extend(["", "## Related Topic", f"- [[{topic_slug}]]"])
        return "\n".join(lines) + "\n"

    def _topic_edges(self, topic_slug: str) -> list[Edge]:
        node_ids = {node.id for node in self.topic_nodes(topic_slug)}
        return [edge for edge in self.all_edges() if edge.source_id in node_ids and edge.target_id in node_ids]

    def _find_existing_knowledge(self, content: str, node_type: NodeType, topic_slug: str) -> Node | None:
        normalized = self._semantic_signature(content)
        for node in self.topic_nodes(topic_slug, namespace="knowledge"):
            if node.type == node_type and self._semantic_signature(node.content) == normalized:
                return node
        return None

    def _related_concepts(self, topic_slug: str) -> list[Node]:
        topic_node_ids = {node.id for node in self.topic_nodes(topic_slug)}
        related_ids = [
            edge.target_id
            for edge in self.all_edges()
            if edge.relation == "depends_on" and edge.source_id in topic_node_ids
        ]
        related_nodes = [
            node
            for node in self.all_nodes()
            if node.id in related_ids and node.namespace == "knowledge" and node.topic_slug != topic_slug
        ]
        return self._deduplicate_nodes(related_nodes)

    def _extract_cascade_concepts(self, text: str) -> list[str]:
        normalized = self._normalize_text(text)
        found: list[str] = []
        for canonical, variants in CONTROLLED_CASCADE_CONCEPTS.items():
            for variant in variants:
                if self._normalize_text(variant) in normalized:
                    found.append(canonical)
                    break
        return sorted(found, key=lambda concept: (-CASCADE_CONCEPT_PRIORITY.get(concept, 0), concept))

    def _concept_statement(self, concept: str, source_query: str) -> str:
        return CASCADE_CONCEPT_DEFINITIONS.get(
            concept,
            f"{concept.title()} is a related concept that supports understanding {source_query.strip().rstrip('?')}.",
        )

    def _classify_namespace(self, content: str, node_type: NodeType, created_by: str) -> NodeNamespace:
        cleaned = self._clean_content(content)
        if not self._is_substantive_knowledge(cleaned):
            return "reasoning"
        if node_type in {"uncertainty", "conflict"}:
            return "reasoning"
        if created_by not in {"Analyst", "Synthesizer"}:
            return "reasoning"
        return "knowledge"

    def _is_substantive_knowledge(self, content: str) -> bool:
        normalized = self._normalize_text(content)
        if len(normalized.split()) < 5:
            return False
        if any(re.search(pattern, normalized) for pattern in PLACEHOLDER_PATTERNS):
            return False
        if any(re.search(pattern, normalized) for pattern in META_KNOWLEDGE_PATTERNS):
            return False
        return self._looks_like_proposition(normalized)

    def _should_persist(self, content: str, node_type: NodeType) -> bool:
        normalized = self._normalize_text(content)
        if not normalized:
            return False
        if node_type in {"claim", "concept"}:
            return self._is_substantive_knowledge(content)
        if node_type in {"uncertainty", "conflict"}:
            return (
                len(normalized.split()) >= 5
                and not any(re.search(pattern, normalized) for pattern in PLACEHOLDER_PATTERNS)
                and not any(re.search(pattern, normalized) for pattern in META_KNOWLEDGE_PATTERNS)
            )
        return False

    def _clean_content(self, content: str) -> str:
        cleaned = re.sub(r"\s+", " ", content).strip()
        cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", cleaned)
        return cleaned.strip()

    def _mark_contested(self, source_id: str, target_id: str) -> None:
        for node_id in (source_id, target_id):
            node = self.get_node(node_id)
            if node is None or node.state == "DEPRECATED":
                continue
            node.state = "CONTESTED"
            self.update_node(node)

    def _deduplicate_nodes(self, nodes: list[Node]) -> list[Node]:
        deduped: dict[tuple[str, str, str], Node] = {}
        for node in nodes:
            key = (node.namespace, node.type, self._semantic_signature(node.content))
            existing = deduped.get(key)
            if existing is None:
                deduped[key] = node
                continue
            existing.confidence = max(existing.confidence, node.confidence)
            existing.confirmation_count = max(existing.confirmation_count, node.confirmation_count)
            existing.challenge_count = max(existing.challenge_count, node.challenge_count)
            existing.state = self._prefer_state(existing.state, node.state)
        return sorted(deduped.values(), key=lambda node: (-node.confidence, node.content.lower()))

    def _unique_contradictions(self, edges: list[Edge]) -> list[Edge]:
        unique: dict[tuple[str, str], Edge] = {}
        for edge in edges:
            source = self.get_node(edge.source_id)
            target = self.get_node(edge.target_id)
            if source is None or target is None:
                continue
            key = tuple(sorted([self._semantic_signature(source.content), self._semantic_signature(target.content)]))
            if key not in unique:
                unique[key] = edge
        return list(unique.values())

    def _prefer_state(self, first: NodeState, second: NodeState) -> NodeState:
        priority = {"DEPRECATED": 3, "CONTESTED": 2, "CHALLENGED": 1, "ACTIVE": 0}
        return first if priority[first] >= priority[second] else second

    def _slugify_query(self, query: str) -> str:
        return re.sub(r"\s+", "-", self._normalize_text(query)) or "general"

    def _display_topic_title(self, topic: str) -> str:
        cleaned = re.sub(r"\s+", " ", topic.replace("-", " ")).strip(" ?!.,")
        return cleaned if cleaned else "General"

    def _normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()

    def _semantic_signature(self, text: str) -> str:
        normalized = self._normalize_text(text)
        normalized = re.sub(r"\b(large|large scale|large sized|specialized|specific types of|specific type of|type of|types of)\b", " ", normalized)
        normalized = re.sub(r"\b(massive|vast|large)\s+text\s+corpora\b", " text corpora ", normalized)
        normalized = re.sub(r"\b(probabilistic models|probabilistic model)\b", " probabilistic model ", normalized)
        normalized = re.sub(r"\b(neural network architectures|neural network architecture)\b", " neural networks ", normalized)
        normalized = re.sub(r"\b(deep learning architectures|deep learning architecture)\b", " deep learning ", normalized)
        normalized = re.sub(r"\b(derived from|built upon)\b", " from ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    def _content_terms(self, text: str) -> set[str]:
        return {term for term in self._normalize_text(text).split() if term and term not in STOPWORDS}

    def _is_topic_relevant(self, node: Node, query_terms: set[str], topic_slug: str) -> bool:
        if node.topic_slug == topic_slug:
            return True
        node_terms = self._content_terms(node.content) | set(node.topic_slug.split("-"))
        return len(query_terms & node_terms) >= 2

    def _rank_node(self, node: Node, query_embedding: list[float], query_terms: set[str], topic_slug: str | None) -> float:
        score = self.embedder.similarity(query_embedding, node.embedding)
        if topic_slug and node.topic_slug == topic_slug:
            score += 0.75
        overlap = len(query_terms & (self._content_terms(node.content) | set(node.topic_slug.split("-"))))
        score += min(overlap * 0.08, 0.32)
        if node.namespace == "knowledge":
            score += 0.1
        if self._is_meta_like(node.content):
            score -= 0.5
        return score

    def _edge_belongs_to_topic(self, edge: Edge, topic_slug: str, session_nodes: list[Node] | None = None) -> bool:
        source = self.get_node(edge.source_id)
        target = self.get_node(edge.target_id)
        if source is None or target is None:
            return False
        if session_nodes is not None:
            session_ids = {node.id for node in session_nodes}
            if source.id not in session_ids and target.id not in session_ids:
                return False
        return self._is_topic_relevant(source, self._content_terms(topic_slug.replace("-", " ")), topic_slug) and self._is_topic_relevant(
            target, self._content_terms(topic_slug.replace("-", " ")), topic_slug
        )

    def _select_topic_sections(self, definitions: list[Node], concepts: list[Node]) -> tuple[Node | None, list[Node], list[Node]]:
        if definitions:
            return definitions[0], definitions[1:], concepts
        if concepts:
            return concepts[0], [], concepts[1:]
        return None, [], []

    def _looks_like_proposition(self, normalized: str) -> bool:
        proposition_cues = {
            " is ",
            " are ",
            " refers to ",
            " stands for ",
            " uses ",
            " use ",
            " relies on ",
            " consists of ",
            " includes ",
            " involves ",
            " means ",
        }
        padded = f" {normalized} "
        return any(cue in padded for cue in proposition_cues)

    def _is_meta_like(self, text: str) -> bool:
        normalized = self._normalize_text(text)
        return any(re.search(pattern, normalized) for pattern in META_KNOWLEDGE_PATTERNS)

    def _is_valid_contradiction(self, source: Node, target: Node) -> bool:
        if self._is_meta_like(source.content) or self._is_meta_like(target.content):
            return False
        if source.type not in {"claim", "uncertainty", "conflict"} or target.type not in {"claim", "uncertainty", "conflict"}:
            return False
        source_subject = self._subject_terms(source.content)
        target_subject = self._subject_terms(target.content)
        if not source_subject or not target_subject or len(source_subject & target_subject) == 0:
            return False
        source_terms = self._content_terms(source.content)
        target_terms = self._content_terms(target.content)
        overlap = source_terms & target_terms
        if len(overlap) < 2:
            return False
        source_negative = self._has_negation(source.content)
        target_negative = self._has_negation(target.content)
        if source_negative != target_negative:
            return True
        contrast_pairs = [
            ("same", "different"),
            ("broad", "specific"),
            ("subset", "broader"),
            ("direct", "not"),
            ("fundamentally", "not"),
        ]
        normalized_source = self._normalize_text(source.content)
        normalized_target = self._normalize_text(target.content)
        for left, right in contrast_pairs:
            if left in normalized_source and right in normalized_target:
                return True
            if right in normalized_source and left in normalized_target:
                return True
        return False

    def _has_negation(self, text: str) -> bool:
        normalized = self._normalize_text(text)
        return any(marker in normalized for marker in NEGATION_MARKERS)

    def _subject_terms(self, text: str) -> set[str]:
        normalized = self._normalize_text(text)
        if not normalized:
            return set()
        parts = re.split(r"\b(?:is|are|was|were|means|refers|uses|use|relies|rely|includes|include|involves|involve|stands)\b", normalized, maxsplit=1)
        subject = parts[0] if parts else normalized
        return {term for term in subject.split() if term and term not in STOPWORDS}
