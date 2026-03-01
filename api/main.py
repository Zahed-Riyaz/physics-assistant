"""
FastAPI server for the Physics RAG Agent.

Endpoints:
  POST /ingest          — ingest a local PDF or arXiv paper
  POST /query           — answer a question (non-streaming)
  GET  /query/stream    — streaming answer via Server-Sent Events
  GET  /search/arxiv    — live arXiv search
  GET  /index/stats     — index statistics
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core.agent.modes import Mode
from core.agent.pipeline import ingest_arxiv, ingest_pdf, query, stream_query
from core.retrieval.vector_store import get_store
from core.tools.arxiv_tool import search_and_format

app = FastAPI(
    title="Physics RAG Agent",
    description="Research-grade physics assistant with RAG + Ollama + FAISS",
    version="0.1.0",
)


# ── Request/Response models ─────────────────────────────────────────────────

class IngestRequest(BaseModel):
    path: str | None = None         # local PDF path
    arxiv_id: str | None = None     # e.g. "2301.00001"


class IngestResponse(BaseModel):
    chunks_added: int
    source: str


class QueryRequest(BaseModel):
    question: str
    mode: str = "intuitive"         # intuitive | formal | research | problem


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    mode: str
    tool_outputs: dict[str, str]


class IndexStats(BaseModel):
    total_chunks: int
    sources: list[str]


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    if req.arxiv_id:
        try:
            n = ingest_arxiv(req.arxiv_id)
            return IngestResponse(chunks_added=n, source=f"arXiv:{req.arxiv_id}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    elif req.path:
        try:
            n = ingest_pdf(req.path)
            return IngestResponse(chunks_added=n, source=req.path)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    else:
        raise HTTPException(status_code=422, detail="Provide either 'path' or 'arxiv_id'")


@app.post("/query", response_model=QueryResponse)
def ask(req: QueryRequest):
    mode = Mode.from_str(req.mode)
    resp = query(req.question, mode=mode)
    return QueryResponse(
        answer=resp.answer,
        sources=[
            {
                "id": c.chunk_id,
                "type": c.chunk_type,
                "source": c.source,
                "page": c.page,
                "section": c.section,
                "snippet": c.content[:200],
            }
            for c in resp.sources
        ],
        mode=resp.mode.value,
        tool_outputs=resp.tool_outputs,
    )


@app.get("/query/stream")
def ask_stream(question: str, mode: str = "intuitive"):
    """Server-Sent Events streaming endpoint."""
    resolved_mode = Mode.from_str(mode)

    def event_generator():
        for token in stream_query(question, mode=resolved_mode):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/search/arxiv")
def arxiv_search(q: str, max_results: int = 3):
    result = search_and_format(q, max_results=max_results)
    return {"query": q, "results": result}


@app.get("/index/stats", response_model=IndexStats)
def index_stats():
    store = get_store()
    return IndexStats(total_chunks=store.total, sources=store.sources)


@app.get("/health")
def health():
    from core.llm.ollama_client import check_ollama, list_models
    return {
        "status": "ok",
        "ollama": check_ollama(),
        "models": list_models(),
        "index_chunks": get_store().total,
    }
