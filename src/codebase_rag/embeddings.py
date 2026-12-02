"""Embedding models.

FastEmbedEmbedder runs a small ONNX model locally, so indexing and evals need no API key.
HashEmbedder is a deterministic stand-in used by the tests and CI (no model download).
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from .chunking import Chunk
from .text import split_identifier

# BGE retrieval models expect this instruction in front of queries (not in front of passages).
_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
_MAX_EMBED_CHARS = 4000


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def embedding_text(path: str, chunk: Chunk) -> str:
    """What gets embedded for a chunk: its location and symbol, then the code itself."""
    header = f"{path} :: {chunk.symbol}" if chunk.symbol else path
    return f"{header}\n{chunk.content}"[:_MAX_EMBED_CHARS]


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 32):
        from fastembed import TextEmbedding  # imported lazily: loading onnxruntime takes a moment

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._batch_size = batch_size
        self._query_prefix = _BGE_QUERY_INSTRUCTION if "bge-" in model_name.lower() else ""
        self.dim = int(self.embed_query("dimension probe").shape[0])

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        vectors = self._model.passage_embed(texts, batch_size=self._batch_size)
        return [np.asarray(v, dtype=np.float32) for v in vectors]

    def embed_query(self, text: str) -> np.ndarray:
        vector = next(iter(self._model.query_embed(self._query_prefix + text)))
        return np.asarray(vector, dtype=np.float32)


class HashEmbedder:
    """Feature-hashed bag of words: similar texts get similar vectors. For tests only."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[A-Za-z0-9_]+", text):
            for part in split_identifier(token) or [token.lower()]:
                digest = int.from_bytes(hashlib.blake2b(part.encode(), digest_size=8).digest())
                vector[digest % self.dim] += 1.0 if digest >> 63 else -1.0
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:  # cosine distance is undefined for a zero vector
            vector[0], norm = 1.0, 1.0
        return vector / norm

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)
