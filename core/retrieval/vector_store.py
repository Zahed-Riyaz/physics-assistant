"""
FAISS vector store.
Uses IndexFlatIP (inner product on L2-normalized vectors = cosine similarity).
Persists index + metadata to disk.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np

from config import EMBEDDING_DIM, FAISS_INDEX_PATH, METADATA_PATH
from core.ingestion.chunker import Chunk
from core.retrieval.embedder import embed


class VectorStore:
    def __init__(self) -> None:
        self._index: faiss.Index | None = None
        self._chunks: list[Chunk] = []

    # ------------------------------------------------------------------
    # Index lifecycle
    # ------------------------------------------------------------------

    def _ensure_index(self) -> faiss.Index:
        if self._index is None:
            self._index = faiss.IndexFlatIP(EMBEDDING_DIM)
        return self._index

    def load(self) -> bool:
        """Load index + metadata from disk. Returns True if successful."""
        if FAISS_INDEX_PATH.exists() and METADATA_PATH.exists():
            self._index = faiss.read_index(str(FAISS_INDEX_PATH))
            with open(METADATA_PATH, "rb") as f:
                self._chunks = pickle.load(f)
            return True
        return False

    def save(self) -> None:
        """Persist index + metadata to disk."""
        if self._index is not None:
            faiss.write_index(self._index, str(FAISS_INDEX_PATH))
        with open(METADATA_PATH, "wb") as f:
            pickle.dump(self._chunks, f)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(self, chunks: list[Chunk]) -> int:
        """Embed and add chunks. Returns number of chunks added."""
        if not chunks:
            return 0

        index = self._ensure_index()
        texts = [c.content for c in chunks]
        vecs = embed(texts)
        index.add(vecs)
        self._chunks.extend(chunks)
        self.save()
        return len(chunks)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """
        Return top-k (chunk, score) pairs sorted by cosine similarity descending.
        query_vec shape: (1, EMBEDDING_DIM), already L2-normalized.
        """
        if self._index is None or self._index.ntotal == 0:
            return []
        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self._chunks):
                results.append((self._chunks[idx], float(score)))
        return results

    @property
    def total(self) -> int:
        return len(self._chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self._chunks})


# Module-level singleton
_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
        _store.load()
    return _store
