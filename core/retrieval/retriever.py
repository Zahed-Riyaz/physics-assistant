"""
Hybrid retriever: dense FAISS search + equation-pattern boosting.

Equation boosting: if the query contains LaTeX-like patterns, equation/derivation
chunks that also contain those patterns get a score boost.
"""
from __future__ import annotations

import re

from config import TOP_K
from core.ingestion.chunker import Chunk
from core.retrieval.embedder import embed_one
from core.retrieval.vector_store import VectorStore, get_store

# LaTeX fragments commonly found in physics queries
_LATEX_TOKEN_RE = re.compile(
    r"\\[a-zA-Z]+|"           # \command
    r"\$[^$]+\$|"              # $...$
    r"\\\[.+?\\\]|"            # \[...\]
    r"[A-Z]_\{[^}]+\}|"        # X_{...}
    r"[A-Z]\^\{[^}]+\}",       # X^{...}
)


def _extract_latex_tokens(text: str) -> set[str]:
    return set(_LATEX_TOKEN_RE.findall(text))


def retrieve(query: str, k: int = TOP_K, store: VectorStore | None = None) -> list[Chunk]:
    """
    Retrieve the top-k most relevant chunks for a query.

    Steps:
    1. Dense retrieval via FAISS (2k candidates).
    2. Equation boosting: if query has LaTeX tokens, score chunks containing
       those tokens higher.
    3. Return deduplicated top-k.
    """
    if store is None:
        store = get_store()

    if store.total == 0:
        return []

    query_vec = embed_one(query)
    candidates = store.search(query_vec, k=min(k * 2, store.total))

    if not candidates:
        return []

    # Extract LaTeX tokens from query for boosting
    query_tokens = _extract_latex_tokens(query)

    scored: list[tuple[Chunk, float]] = []
    for chunk, base_score in candidates:
        score = base_score

        # Boost equation/derivation/theorem chunks if query is math-heavy
        if query_tokens and chunk.chunk_type in ("equation", "derivation", "theorem"):
            chunk_tokens = _extract_latex_tokens(chunk.content)
            overlap = len(query_tokens & chunk_tokens)
            score += 0.05 * overlap  # small boost per matching token

        scored.append((chunk, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    # Deduplicate by chunk_id
    seen: set[str] = set()
    results: list[Chunk] = []
    for chunk, _ in scored:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            results.append(chunk)
        if len(results) >= k:
            break

    return results
