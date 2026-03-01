"""
Embedder: wraps SentenceTransformer to produce L2-normalized float32 vectors.
Singleton pattern so the model loads once per process.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """
    Encode a list of strings into L2-normalized float32 vectors.
    Shape: (len(texts), EMBEDDING_DIM)
    """
    model = _get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2 normalize for cosine via inner product
    ).astype(np.float32)
    return vecs


def embed_one(text: str) -> np.ndarray:
    """Encode a single string. Returns shape (1, EMBEDDING_DIM)."""
    return embed([text])
