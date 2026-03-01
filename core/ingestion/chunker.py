"""
Physics-aware chunker.
Converts RawBlocks into final Chunk objects ready for embedding.

Strategy:
- Equation/theorem/derivation blocks are kept whole (never split mid-equation).
- Text blocks are split by sliding window if they exceed CHUNK_SIZE.
- Adjacent same-section text chunks get a small overlap for continuity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from config import CHUNK_OVERLAP, CHUNK_SIZE
from core.ingestion.pdf_parser import RawBlock


@dataclass
class Chunk:
    content: str
    chunk_type: str          # "text" | "equation" | "theorem" | "derivation"
    source: str              # filename or arxiv_id
    page: int
    section: str
    chunk_id: str = ""       # set after indexing: "source::page::idx"
    metadata: dict = field(default_factory=dict)

    def display_label(self) -> str:
        icons = {"text": "📄", "equation": "⚡", "theorem": "📐", "derivation": "🔗"}
        return f"{icons.get(self.chunk_type, '?')} [{self.chunk_type}] {self.source} p.{self.page} — {self.section[:40]}"


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Sliding-window character split."""
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def chunk_blocks(
    blocks: Iterator[RawBlock],
    source: str,
) -> list[Chunk]:
    """
    Convert an iterable of RawBlocks into Chunks.
    Equation/theorem/derivation blocks are never split.
    """
    chunks: list[Chunk] = []
    idx = 0

    for block in blocks:
        if block.block_type in ("equation", "theorem", "derivation"):
            # Keep intact
            c = Chunk(
                content=block.content,
                chunk_type=block.block_type,
                source=source,
                page=block.page,
                section=block.section,
                chunk_id=f"{source}::{block.page}::{idx}",
            )
            chunks.append(c)
            idx += 1
        else:
            # Text — split if needed
            parts = _split_text(block.content, CHUNK_SIZE, CHUNK_OVERLAP)
            for part in parts:
                if len(part.strip()) < 40:
                    continue
                c = Chunk(
                    content=part.strip(),
                    chunk_type="text",
                    source=source,
                    page=block.page,
                    section=block.section,
                    chunk_id=f"{source}::{block.page}::{idx}",
                )
                chunks.append(c)
                idx += 1

    return chunks
