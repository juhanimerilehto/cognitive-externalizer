from __future__ import annotations

import hashlib
import importlib
import math
from pathlib import Path
from typing import Iterable

from ce_config import CONFIG


class Embedder:
    def __init__(self, model_id: str | None = None, fallback_dim: int | None = None) -> None:
        self.model_id = model_id or CONFIG["embedding_model_id"]
        self.fallback_dim = fallback_dim or CONFIG["fallback_embedding_dim"]
        self.backend = "hash"
        self.model = None
        if self._should_attempt_model_load():
            sentence_transformer_cls = self._load_sentence_transformer_class()
        else:
            sentence_transformer_cls = None
        if sentence_transformer_cls is not None:
            try:
                self.model = sentence_transformer_cls(
                    self.model_id,
                    trust_remote_code=True,
                    local_files_only=not CONFIG.get("allow_remote_embedding_model", False),
                )
                self.backend = "sentence-transformers"
            except Exception:
                self.model = None

    def embed(self, text: str) -> list[float]:
        if self.model is not None:
            vector = self.model.encode(text, normalize_embeddings=True)
            return [float(value) for value in vector.tolist()]
        return self._hash_embed(text)

    def batch_embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def similarity(self, first: list[float], second: list[float]) -> float:
        dot = sum(a * b for a, b in zip(first, second))
        norm_a = math.sqrt(sum(a * a for a in first))
        norm_b = math.sqrt(sum(b * b for b in second))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _hash_embed(self, text: str) -> list[float]:
        buckets = [0.0] * self.fallback_dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for index in range(self.fallback_dim):
                buckets[index] += digest[index % len(digest)] / 255.0
        norm = math.sqrt(sum(value * value for value in buckets))
        if norm == 0:
            return buckets
        return [value / norm for value in buckets]

    def _should_attempt_model_load(self) -> bool:
        if CONFIG.get("allow_remote_embedding_model", False):
            return True
        model_path = Path(self.model_id)
        return model_path.exists()

    def _load_sentence_transformer_class(self):
        try:
            module = importlib.import_module("sentence_transformers")
            return getattr(module, "SentenceTransformer", None)
        except Exception:
            return None
