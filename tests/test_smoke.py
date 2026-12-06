from __future__ import annotations

from pathlib import Path

from engine.embeddings import Embedder
from engine.graph_ops import GraphManager
from engine.storage import GraphStorage, MarkdownStorage, VectorStorage
from engine.orchestrator import CognitiveExternalizer


def test_end_to_end_smoke(tmp_path: Path) -> None:
    app = CognitiveExternalizer(
        {
            "graph_db_path": str(tmp_path / "graph"),
            "vector_db_path": str(tmp_path / "vectors"),
            "markdown_path": str(tmp_path / "markdown"),
            "metrics_log_path": str(tmp_path / "metrics.jsonl"),
            "experiment_log_path": str(tmp_path / "experiments.jsonl"),
            "base_model_id": "heuristic://test",
            "allow_heuristic_llm_fallback": True,
            "prefer_local_base_model": False,
            "graph_contributes": True,
            "max_iterations": 2,
        }
    )

    result = app.run_query("Test how the system preserves contradictory claims.", mode=1, topic="test-topic")

    assert result["answer"]
    assert result["report"]
    assert result["topic_markdown_path"].endswith("test-topic.md")
    assert result["session_markdown_path"].endswith(".md")
    assert (tmp_path / "markdown" / "topics" / "test-topic.md").exists()
    assert Path(result["session_markdown_path"]).exists()
    assert len(app.graph_manager.all_nodes()) >= 1
    topic_markdown = (tmp_path / "markdown" / "topics" / "test-topic.md").read_text(encoding="utf-8")
    session_markdown = Path(result["session_markdown_path"]).read_text(encoding="utf-8")
    assert "## Definition" in topic_markdown
    assert "## Related Concepts" in topic_markdown
    assert "## Human Report" in session_markdown
    assert "## Reader Answer" in session_markdown
    assert "## Cascaded Concepts" in session_markdown


def test_topic_name_uses_full_query(tmp_path: Path) -> None:
    app = CognitiveExternalizer(
        {
            "graph_db_path": str(tmp_path / "graph"),
            "vector_db_path": str(tmp_path / "vectors"),
            "markdown_path": str(tmp_path / "markdown"),
            "metrics_log_path": str(tmp_path / "metrics.jsonl"),
            "experiment_log_path": str(tmp_path / "experiments.jsonl"),
            "base_model_id": "heuristic://test",
            "allow_heuristic_llm_fallback": True,
            "prefer_local_base_model": False,
            "graph_contributes": True,
            "max_iterations": 1,
        }
    )

    result = app.run_query("Are there differences between machine learning and deep learning?", mode=1)

    assert result["topic_markdown_path"].endswith("are-there-differences-between-machine-learning-and-deep-learning.md")


def test_single_concept_promotes_definition(tmp_path: Path) -> None:
    manager = GraphManager(
        graph_storage=GraphStorage(str(tmp_path / "graph")),
        vector_storage=VectorStorage(str(tmp_path / "vectors")),
        markdown_storage=MarkdownStorage(str(tmp_path / "markdown")),
        embedder=Embedder(fallback_dim=16),
    )

    node = manager.create_node(
        content="Neural networks are computational models made of interconnected layers that learn patterns from data.",
        node_type="concept",
        created_session="session-1",
        created_by="Cascade",
        source_query="neural networks",
        confidence=0.85,
        namespace_override="knowledge",
    )

    assert node is not None
    paths = manager.write_markdown("neural networks", session_id="session-1", source_query="neural networks")
    topic_markdown = Path(paths["topic"]).read_text(encoding="utf-8")

    assert "## Definition" in topic_markdown
    assert "No canonical definition has been stabilized" not in topic_markdown
    assert "Neural networks are computational models made of interconnected layers that learn patterns from data." in topic_markdown


def test_controlled_cascade_links_more_than_it_promotes(tmp_path: Path) -> None:
    manager = GraphManager(
        graph_storage=GraphStorage(str(tmp_path / "graph")),
        vector_storage=VectorStorage(str(tmp_path / "vectors")),
        markdown_storage=MarkdownStorage(str(tmp_path / "markdown")),
        embedder=Embedder(fallback_dim=16),
    )

    root = manager.create_node(
        content=(
            "LLMs are language models built with transformers, trained on text corpora, "
            "using deep learning and neural networks for next-token prediction with attention mechanisms."
        ),
        node_type="claim",
        created_session="session-1",
        created_by="Synthesizer",
        source_query="What is an LLM?",
        confidence=0.9,
        namespace_override="knowledge",
    )

    assert root is not None
    cascaded_nodes, _ = manager.cascade_concepts("session-1", "What is an LLM?", [root])
    linked = [node for node in cascaded_nodes if node.namespace == "knowledge"]
    promoted = [node for node in linked if node.topic_promoted]

    assert len(linked) >= 4
    assert len(promoted) <= 3
    paths = manager.write_concept_topics(cascaded_nodes)
    assert len(paths) == len(promoted)


def test_meta_knowledge_is_rejected_from_canonical_storage(tmp_path: Path) -> None:
    manager = GraphManager(
        graph_storage=GraphStorage(str(tmp_path / "graph")),
        vector_storage=VectorStorage(str(tmp_path / "vectors")),
        markdown_storage=MarkdownStorage(str(tmp_path / "markdown")),
        embedder=Embedder(fallback_dim=16),
    )

    node = manager.create_node(
        content="A useful explanation of LLM should describe what it is, how it works, and why it matters.",
        node_type="concept",
        created_session="session-1",
        created_by="Analyst",
        source_query="What is an LLM?",
        confidence=0.8,
    )

    assert node is None
    assert manager.all_nodes() == []


def test_only_real_claim_level_opposition_creates_contradiction(tmp_path: Path) -> None:
    manager = GraphManager(
        graph_storage=GraphStorage(str(tmp_path / "graph")),
        vector_storage=VectorStorage(str(tmp_path / "vectors")),
        markdown_storage=MarkdownStorage(str(tmp_path / "markdown")),
        embedder=Embedder(fallback_dim=16),
    )

    concept = manager.create_node(
        content="Neural networks are computational models made of interconnected layers that learn patterns from data.",
        node_type="claim",
        created_session="session-1",
        created_by="Cascade",
        source_query="neural networks",
        confidence=0.85,
        namespace_override="knowledge",
    )
    rag_claim = manager.create_node(
        content="RAG is fundamentally based on Retrieval-Augmented Generation systems, not neural networks themselves.",
        node_type="claim",
        created_session="session-1",
        created_by="Synthesizer",
        source_query="Is RAG related to neural networks?",
        confidence=0.9,
        namespace_override="knowledge",
    )

    assert concept is not None
    assert rag_claim is not None
    edge = manager.create_edge(
        source_id=concept.id,
        target_id=rag_claim.id,
        relation="contradicts",
        created_by="Critic",
        created_session="session-1",
        confidence=0.9,
    )

    assert edge is None
