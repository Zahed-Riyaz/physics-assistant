"""
Main RAG agent pipeline.

Flow:
  query → tool detection → retrieval → prompt build → LLM → structured response
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from config import DOCS_DIR, TOP_K
from core.agent.modes import Mode
from core.ingestion.arxiv_fetcher import download_paper
from core.ingestion.chunker import Chunk, chunk_blocks
from core.ingestion.pdf_parser import parse_pdf
from core.llm.ollama_client import check_ollama, stream_response
from core.llm.prompts import build_prompt
from core.retrieval.retriever import retrieve
from core.retrieval.vector_store import get_store
from core.tools.arxiv_tool import search_and_format, should_use_arxiv
from core.tools.sympy_tool import evaluate, should_use_sympy


@dataclass
class AgentResponse:
    answer: str
    sources: list[Chunk]
    mode: Mode
    tool_outputs: dict[str, str] = field(default_factory=dict)


def ingest_pdf(path: str | Path) -> int:
    """Parse a local PDF and add chunks to the vector store. Returns chunk count."""
    path = Path(path)
    source = path.stem
    blocks = parse_pdf(path)
    chunks = chunk_blocks(blocks, source=source)
    store = get_store()
    return store.add(chunks)


def ingest_arxiv(arxiv_id: str) -> int:
    """Download an arXiv paper and ingest it. Returns chunk count."""
    paper = download_paper(arxiv_id)
    if paper.pdf_path is None:
        raise RuntimeError(f"Failed to download arXiv:{arxiv_id}")
    source = f"arXiv:{arxiv_id}"
    blocks = parse_pdf(paper.pdf_path)
    chunks = chunk_blocks(blocks, source=source)
    store = get_store()
    return store.add(chunks)


def query(
    question: str,
    mode: Mode = Mode.INTUITIVE,
    k: int = TOP_K,
) -> AgentResponse:
    """
    Full pipeline: retrieve → (optional tools) → LLM → response.
    Non-streaming version.
    """
    tool_outputs: dict[str, str] = {}

    # Tool: arXiv search
    if should_use_arxiv(question):
        arxiv_result = search_and_format(question)
        tool_outputs["arxiv"] = arxiv_result

    # Tool: SymPy
    sympy_result = None
    if should_use_sympy(question):
        sympy_result = evaluate(question)
        if not sympy_result.error:
            tool_outputs["sympy"] = f"SymPy result: {sympy_result.latex_out} ({sympy_result.simplified})"

    # Retrieval
    chunks = retrieve(question, k=k)

    # Build prompt
    system_prompt, user_msg = build_prompt(question, chunks, mode)

    # Inject tool outputs into user message
    if tool_outputs:
        tool_block = "\n".join(f"[Tool: {k}]\n{v}" for k, v in tool_outputs.items())
        user_msg = f"--- TOOL OUTPUTS ---\n{tool_block}\n--- END TOOLS ---\n\n{user_msg}"

    # LLM call
    if not check_ollama():
        answer = (
            "[Ollama not running] Install Ollama from https://ollama.com and run:\n"
            "  ollama pull mistral\n"
            "  ollama serve\n\n"
            "Retrieved context:\n" +
            "\n\n".join(f"[{c.display_label()}]\n{c.content}" for c in chunks)
        )
    else:
        answer = "".join(stream_response(system_prompt, user_msg))

    return AgentResponse(
        answer=answer,
        sources=chunks,
        mode=mode,
        tool_outputs=tool_outputs,
    )


def stream_query(
    question: str,
    mode: Mode = Mode.INTUITIVE,
    k: int = TOP_K,
) -> Iterator[str]:
    """
    Streaming version: yields tokens as they arrive from Ollama.
    Also yields a sources block at the end.
    """
    tool_outputs: dict[str, str] = {}

    if should_use_arxiv(question):
        tool_outputs["arxiv"] = search_and_format(question)

    if should_use_sympy(question):
        result = evaluate(question)
        if not result.error:
            tool_outputs["sympy"] = f"SymPy: {result.latex_out} = {result.simplified}"

    chunks = retrieve(question, k=k)
    system_prompt, user_msg = build_prompt(question, chunks, mode)

    if tool_outputs:
        tool_block = "\n".join(f"[Tool: {k}]\n{v}" for k, v in tool_outputs.items())
        user_msg = f"--- TOOL OUTPUTS ---\n{tool_block}\n---\n\n{user_msg}"

    if not check_ollama():
        yield "[Ollama not running] Please install and start Ollama.\n"
        yield "ollama pull mistral && ollama serve\n\n"
        yield "Retrieved context:\n"
        for c in chunks:
            yield f"\n{c.display_label()}\n{c.content[:300]}...\n"
        return

    yield from stream_response(system_prompt, user_msg)

    if chunks:
        yield "\n\n---\n**Sources:**\n"
        for i, c in enumerate(chunks, 1):
            yield f"[{i}] {c.display_label()}\n"

    if tool_outputs:
        for name, out in tool_outputs.items():
            yield f"\n**Tool [{name}]:**\n{out}\n"
