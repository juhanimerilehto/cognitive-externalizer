from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_BASE_DIR = PROJECT_ROOT / "models" / "base"


def _looks_like_local_model_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))
    return has_config and has_weights


def resolve_base_model_id() -> str:
    configured = os.getenv("COGNITIVE_EXTERNALIZER_BASE_MODEL")
    if configured:
        return configured
    candidates = sorted(
        [child for child in MODELS_BASE_DIR.glob("*") if _looks_like_local_model_dir(child)],
        key=lambda child: child.name.lower(),
    )
    if candidates:
        return str(candidates[0])
    return "Qwen/Qwen2.5-1.5B-Instruct"


CONFIG = {
    "base_model_id": resolve_base_model_id(),
    "embedding_model_id": "nomic-ai/nomic-embed-text-v1.5",
    "allow_remote_embedding_model": False,
    "model_dtype": "bfloat16",
    "allow_heuristic_llm_fallback": False,
    "prefer_local_base_model": True,
    "require_gpu": True,
    "llm_device_preference": "cuda:0",
    "use_lora": False,
    "max_iterations": 1,
    "agents": ["Analyst", "Critic", "Synthesizer", "Refiner"],
    "graph_contributes": True,
    "controlled_cascade": True,
    "max_linked_concepts_per_session": 6,
    "max_promoted_concepts_per_session": 3,
    "seed_top_k": 5,
    "contradiction_resolve": False,
    "decay_mechanism": "vote",
    "base_confidence": 0.5,
    "confirmation_delta": 0.05,
    "challenge_penalty": 0.08,
    "quorum_threshold": 2,
    "max_new_tokens_inner": 180,
    "max_new_tokens_refiner": 128,
    "modelspace_token_cap": 400,
    "seed_token_cap": 300,
    "graph_db_path": str(PROJECT_ROOT / "storage" / "graph"),
    "vector_db_path": str(PROJECT_ROOT / "storage" / "vectors"),
    "markdown_path": str(PROJECT_ROOT / "storage" / "markdown"),
    "metrics_log_path": str(PROJECT_ROOT / "research" / "session_metrics.jsonl"),
    "experiment_log_path": str(PROJECT_ROOT / "research" / "experiment_log.jsonl"),
    "fallback_embedding_dim": 64,
    "topic_default": "general",
    "stderr_progress": True,
}
