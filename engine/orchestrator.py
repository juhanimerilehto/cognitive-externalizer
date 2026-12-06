from __future__ import annotations

from dataclasses import asdict
import sys
from typing import Any
from uuid import uuid4

from ce_config import CONFIG
from engine.agents import Agent, LocalLLM
from engine.embeddings import Embedder
from engine.graph_ops import GraphManager, Node
from engine.modelspace import ModelspaceBuilder
from engine.storage import GraphStorage, MarkdownStorage, VectorStorage
from research.experiment_log import ExperimentLogger
from research.metrics import MetricsLogger


class CognitiveExternalizer:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = {**CONFIG, **(config or {})}
        print("Init: embedder", file=sys.stderr, flush=True)
        self.embedder = Embedder(
            model_id=self.config["embedding_model_id"],
            fallback_dim=self.config["fallback_embedding_dim"],
        )
        self.modelspace_builder = ModelspaceBuilder()
        self.metrics = MetricsLogger(self.config["metrics_log_path"])
        self.experiments = ExperimentLogger(self.config["experiment_log_path"])
        print("Init: llm", file=sys.stderr, flush=True)
        self.shared_llm = LocalLLM(self.config["base_model_id"], self.config)
        print("Init: storage", file=sys.stderr, flush=True)
        self.graph_manager = GraphManager(
            graph_storage=GraphStorage(self.config["graph_db_path"]),
            vector_storage=VectorStorage(self.config["vector_db_path"]),
            markdown_storage=MarkdownStorage(self.config["markdown_path"]),
            embedder=self.embedder,
        )
        print("Init: agents", file=sys.stderr, flush=True)
        self.agents = {
            name: Agent(name, llm=self.shared_llm, settings=self.config) for name in self.config["agents"]
        }

    def run_query(self, user_query: str, mode: int = 1, topic: str | None = None) -> dict[str, Any]:
        session_id = str(uuid4())
        topic_name = topic or self._topic_from_query(user_query)
        seeds = self._seed_nodes(user_query)
        modelspace = None
        created_nodes: list[Node] = []
        created_edges: list[dict[str, Any]] = []

        for iteration in range(1, self.config["max_iterations"] + 1):
            if self.config.get("stderr_progress", False):
                print(f"Run: iteration {iteration}", file=sys.stderr, flush=True)
            current_seeds = seeds if self.config["graph_contributes"] else []
            modelspace = self.modelspace_builder.create(
                session_id=session_id,
                user_query=user_query,
                iteration=iteration,
                graph_seeds=[self._seed_payload(seed) for seed in current_seeds],
            )
            proposed_lookup: dict[str, str] = {}
            for agent_name in ("Analyst", "Critic", "Synthesizer"):
                if self.config.get("stderr_progress", False):
                    print(f"Run: {agent_name}", file=sys.stderr, flush=True)
                result = self.agents[agent_name].run(user_query, modelspace.as_dict(), modelspace.graph_seeds)
                if result.payload is None:
                    continue
                entry = self.modelspace_builder.validate_entry(result.payload)
                if entry is None:
                    continue
                modelspace.add_entry(entry)
                new_nodes = self._materialize_entry_nodes(entry.model_dump(), session_id, user_query)
                for idx, node in enumerate(new_nodes):
                    proposed_lookup[f"proposed:{idx}"] = node.id
                new_edges = self._materialize_entry_edges(
                    entry.model_dump(),
                    modelspace.graph_seeds,
                    proposed_lookup,
                    session_id,
                )
                created_nodes.extend(new_nodes)
                created_edges.extend(new_edges)
                self._apply_agent_effects(agent_name, entry.model_dump(), new_nodes, current_seeds)
            modelspace = self.modelspace_builder.compress(modelspace, self.config["modelspace_token_cap"])
            seeds = self._seed_nodes(user_query)

        if self.config.get("stderr_progress", False):
            print("Run: Refiner", file=sys.stderr, flush=True)
        refiner_result = self.agents["Refiner"].run(
            user_query,
            modelspace.as_dict() if modelspace is not None else {},
            [self._seed_payload(seed) for seed in seeds],
        )
        if self.config.get("stderr_progress", False):
            print("Run: Cascade", file=sys.stderr, flush=True)
        cascaded_nodes, cascaded_edges = self.graph_manager.cascade_concepts(session_id, user_query, created_nodes)
        created_nodes.extend(cascaded_nodes)
        created_edges.extend(asdict(edge) for edge in cascaded_edges)
        if self.config.get("stderr_progress", False):
            print("Run: Report", file=sys.stderr, flush=True)
        reporter_result = self._build_report(
            user_query=user_query,
            seeds=seeds,
            modelspace=modelspace.as_dict() if modelspace is not None else {},
            created_nodes=created_nodes,
            created_edges=created_edges,
            answer=refiner_result.raw_text,
        )
        markdown_path = self.graph_manager.write_markdown(
            topic_name,
            session_id=session_id,
            source_query=user_query,
            report_markdown=reporter_result,
            session_answer=refiner_result.raw_text,
        )
        cascaded_topic_paths = self.graph_manager.write_concept_topics(cascaded_nodes)
        metrics_record = self.metrics.log_session(
            session_id,
            user_query,
            [asdict(node) for node in self.graph_manager.all_nodes()],
            [asdict(edge) for edge in self.graph_manager.all_edges()],
        )
        self.experiments.log(
            {
                "session_id": session_id,
                "query": user_query,
                "mode": mode,
                "graph_contributes": self.config["graph_contributes"],
                "agents": self.config["agents"],
                "embedder_backend": self.embedder.backend,
            }
        )
        return self._format_response(
            session_id=session_id,
            user_query=user_query,
            answer=refiner_result.raw_text,
            report=reporter_result,
            mode=mode,
            seeds=seeds,
            created_nodes=created_nodes,
            created_edges=created_edges,
            markdown_path=markdown_path,
            cascaded_topic_paths=cascaded_topic_paths,
            metrics_record=metrics_record,
        )

    def _seed_nodes(self, user_query: str) -> list[Node]:
        return self.graph_manager.search(
            user_query,
            self.config["seed_top_k"],
            topic_slug=self.graph_manager._slugify_query(user_query),
        )

    def _seed_payload(self, node: Node) -> dict[str, Any]:
        return {
            "node_id": node.id,
            "content": node.content,
            "confidence": node.confidence,
            "state": node.state,
        }

    def _materialize_entry_nodes(self, entry: dict[str, Any], session_id: str, user_query: str) -> list[Node]:
        created = []
        for proposed in entry.get("proposed_nodes", []):
            node = self.graph_manager.create_node(
                content=proposed["content"],
                node_type=proposed["type"],
                created_session=session_id,
                created_by=entry["agent"],
                source_query=user_query,
                confidence=entry["confidence"],
            )
            if node is not None:
                created.append(node)
        return created

    def _materialize_entry_edges(
        self,
        entry: dict[str, Any],
        seed_payloads: list[dict[str, Any]],
        proposed_lookup: dict[str, str],
        session_id: str,
    ) -> list[dict[str, Any]]:
        seed_lookup = {seed["node_id"]: seed["node_id"] for seed in seed_payloads}
        created = []
        for proposed in entry.get("proposed_edges", []):
            source_id = proposed_lookup.get(proposed["source"], seed_lookup.get(proposed["source"], proposed["source"]))
            target_id = proposed_lookup.get(proposed["target"], seed_lookup.get(proposed["target"], proposed["target"]))
            if not self.graph_manager.get_node(source_id) or not self.graph_manager.get_node(target_id):
                continue
            edge = self.graph_manager.create_edge(
                source_id=source_id,
                target_id=target_id,
                relation=proposed["relation"],
                created_by=entry["agent"],
                created_session=session_id,
                confidence=entry["confidence"],
            )
            if edge is not None:
                created.append(asdict(edge))
        return created

    def _apply_agent_effects(
        self,
        agent_name: str,
        entry: dict[str, Any],
        new_nodes: list[Node],
        current_seeds: list[Node],
    ) -> None:
        if agent_name == "Critic":
            reason = entry.get("content", "Critic challenge")
            for seed in current_seeds[:1]:
                self.graph_manager.challenge_node(seed, "Critic", reason)
            for node in new_nodes:
                node.state = "CONTESTED" if node.type == "conflict" else node.state
                self.graph_manager.update_node(node)
        if agent_name in {"Analyst", "Synthesizer"}:
            for seed in current_seeds[:1]:
                self.graph_manager.confirm_node(seed)

    def _format_response(
        self,
        session_id: str,
        user_query: str,
        answer: str,
        report: str,
        mode: int,
        seeds: list[Node],
        created_nodes: list[Node],
        created_edges: list[dict[str, Any]],
        markdown_path: dict[str, str],
        cascaded_topic_paths: list[str],
        metrics_record: dict[str, Any],
    ) -> dict[str, Any]:
        confidence_band = self._confidence_band(seeds + created_nodes)
        response: dict[str, Any] = {
            "session_id": session_id,
            "query": user_query,
            "mode": mode,
            "answer": answer,
            "report": report,
            "confidence_band": confidence_band,
            "contradiction_count": len([edge for edge in created_edges if edge["relation"] == "contradicts"]),
            "markdown_path": markdown_path["topic"],
            "topic_markdown_path": markdown_path["topic"],
            "session_markdown_path": markdown_path["session"],
            "cascaded_topic_paths": cascaded_topic_paths,
            "metrics": metrics_record,
            "llm_backends": {name: agent.llm.backend for name, agent in self.agents.items()},
            "llm_device": self.shared_llm.execution_device,
            "model_id": self.config["base_model_id"],
        }
        if mode == 2:
            response["citations"] = [node.id for node in seeds]
            response["contested_warnings"] = [
                {"node_id": node.id, "content": node.content} for node in seeds if node.state == "CONTESTED"
            ]
        if mode == 3:
            response["subgraph"] = {
                "nodes": [asdict(node) for node in seeds],
                "edges": created_edges,
                "markdown_path": markdown_path["topic"],
            }
        return response

    def _confidence_band(self, nodes: list[Node]) -> str:
        if not nodes:
            return "low"
        average = sum(node.confidence for node in nodes) / len(nodes)
        if average >= 0.8:
            return "high"
        if average >= 0.6:
            return "medium"
        return "low"

    def _topic_from_query(self, user_query: str) -> str:
        cleaned = " ".join(user_query.split()).strip().rstrip("?.! ")
        return cleaned or self.config["topic_default"]

    def _build_report(
        self,
        user_query: str,
        seeds: list[Node],
        modelspace: dict[str, Any],
        created_nodes: list[Node],
        created_edges: list[dict[str, Any]],
        answer: str,
    ) -> str:
        strongest_seed = seeds[0].content if seeds else "No prior seed was available."
        created_descriptions = [node.content for node in created_nodes[:8]]
        contradiction_count = len([edge for edge in created_edges if edge["relation"] == "contradicts"])
        lines = [
            "## Executive Summary",
            f"This session examined the question: {user_query}",
            f"The strongest prior graph context was: {strongest_seed}",
            "",
            "## Current Best Synthesis",
            answer.strip(),
            "",
            "## Reasoning Trace",
            "The Analyst proposed candidate claims and concepts.",
            "The Critic challenged unsupported assumptions and introduced uncertainty where needed.",
            "The Synthesizer attempted to merge valid parts into a more coherent structure.",
            "",
            "## What Changed In This Session",
        ]
        if created_descriptions:
            lines.extend(f"- {item}" for item in created_descriptions)
        else:
            lines.append("- No new graph nodes were added in this session.")
        lines.extend(
            [
                "",
                "## Challenges And Contradictions",
                f"Contradiction proposals in this session: {contradiction_count}",
            ]
        )
        if contradiction_count:
            lines.append("These contradictions were preserved as explicit uncertainty rather than silently resolved away.")
        lines.extend(
            [
                "",
                "## Open Uncertainties",
                "The current synthesis should be treated as the best available framing from the present graph state, not as final truth.",
            ]
        )
        return "\n".join(lines)
