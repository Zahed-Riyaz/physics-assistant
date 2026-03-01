"""
arXiv live search tool: used by the agent when the user asks for papers.
"""
from __future__ import annotations

import re

from core.ingestion.arxiv_fetcher import ArxivPaper, search_arxiv

# Trigger phrases for "find papers" intent
_ARXIV_TRIGGERS = re.compile(
    r"\b(find|search|look up|show me|get|fetch|list|recommend|suggest)"
    r"\s+(papers?|articles?|preprints?|publications?|work|literature)\b|"
    r"\blatest\s+(papers?|research|results?)\b|"
    r"\bwho\s+(worked|published|wrote)\b",
    re.IGNORECASE,
)


def should_use_arxiv(query: str) -> bool:
    return bool(_ARXIV_TRIGGERS.search(query))


def format_paper(paper: ArxivPaper) -> str:
    authors = ", ".join(paper.authors[:3])
    if len(paper.authors) > 3:
        authors += " et al."
    abstract_snippet = paper.abstract[:200] + "..." if len(paper.abstract) > 200 else paper.abstract
    return (
        f"**{paper.title}**\n"
        f"Authors: {authors}\n"
        f"arXiv: {paper.arxiv_id} | {paper.url}\n"
        f"Categories: {', '.join(paper.categories)}\n"
        f"Abstract: {abstract_snippet}"
    )


def search_and_format(query: str, max_results: int = 3) -> str:
    """Search arXiv and return formatted markdown string of results."""
    papers = search_arxiv(query, max_results=max_results)
    if not papers:
        return f"No arXiv papers found for: {query!r}"
    formatted = [format_paper(p) for p in papers]
    return "\n\n---\n\n".join(formatted)
