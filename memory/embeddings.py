from __future__ import annotations

import logging
import math
import hashlib
from typing import Iterable, List, Sequence

import numpy as np

try:
    import google.generativeai as genai
except Exception:  # pragma: no cover - optional dependency at runtime
    genai = None

try:
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    try:
        from langchain_community.embeddings import OllamaEmbeddings
    except ImportError:
        OllamaEmbeddings = None

from .config import CONFIG
from .models import MemoryNote, NoteMetadata

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Embedding generator with Google, Ollama, and deterministic local fallbacks."""

    def __init__(
        self,
        google_api_key: str | None = None,
        backend_priority: Sequence[str] | None = None,
        embedding_model: str | None = None,
        ollama_model: str | None = None,
        dimension: int | None = None,
    ):
        # google_api_key kept for signature compatibility but ignored
        self.backend_priority = list(
            backend_priority or CONFIG.embedding_backend_priority
        )
        self.embedding_model = embedding_model or CONFIG.embedding_model
        self.ollama_model = ollama_model or CONFIG.ollama_model
        self.dimension = dimension or CONFIG.embedding_dimension
        self.backend = "ollama"  # Force ollama based on user request "via ollama"

    def _select_backend(self) -> str:
        for backend in self.backend_priority:
            if backend == "ollama" and OllamaEmbeddings is not None:
                return "ollama"
        return "local"

    def generate_embedding(self, text: str) -> List[float]:
        # print(f"DEBUG: generate_embedding called with backend={self.backend}, text='{text[:20]}...'")
        if self.backend == "ollama":
            res = self._ollama_embedding(text)
            if not res:
                 raise RuntimeError(f"DEBUG: Result is EMPTY! Backend: {self.backend}")
            # print(f"DEBUG: _ollama_embedding returned len={len(res)}")
            return res
        return self._local_embedding(text)

    def generate_embeddings(self, texts: Iterable[str]) -> List[List[float]]:
        return [self.generate_embedding(text) for text in texts]

    def create_memory_embedding(self, memory_note: MemoryNote) -> List[float]:
        embedding_text = self._prepare_embedding_text(memory_note.content, memory_note.metadata)
        return self.generate_embedding(embedding_text)


    def _ollama_embedding(self, text: str) -> List[float]:
        assert OllamaEmbeddings is not None  # for type checkers
        model = OllamaEmbeddings(model=self.embedding_model)
        try:
            result = model.embed_query(text)
            if not result:
                logger.error(f"Ollama returned empty embedding for text: {text[:50]}...")
                return [0.0] * self.dimension
            return list(result)
        except Exception as e:
            logger.error(f"Ollama embedding failed: {e}")
            return [0.0] * self.dimension

    def _local_embedding(self, text: str) -> List[float]:
        tokens = text.lower().split()
        vector = [0.0] * self.dimension
        for token in tokens:
            bucket = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    @staticmethod
    def _prepare_embedding_text(content: str, metadata: NoteMetadata) -> str:
        parts = [
            f"content: {content}",
            f"context: {metadata.context}",
            f"tags: {', '.join(metadata.tags)}",
            f"keywords: {', '.join(metadata.keywords)}",
        ]
        if metadata.user_intent:
            parts.append(f"intent: {metadata.user_intent}")
        if metadata.emotional_tone:
            parts.append(f"tone: {metadata.emotional_tone}")
        if metadata.source:
            parts.append(f"source: {metadata.source}")
        return " | ".join(parts)

    @staticmethod
    def calculate_similarity(embedding1: List[float], embedding2: List[float]) -> float:
        vec1 = np.array(embedding1, dtype=float)
        vec2 = np.array(embedding2, dtype=float)
        dot_product = float(np.dot(vec1, vec2))
        norm = float(np.linalg.norm(vec1) * np.linalg.norm(vec2))
        if norm == 0:
            return 0.0
        similarity = dot_product / norm
        return max(0.0, min(1.0, similarity))
