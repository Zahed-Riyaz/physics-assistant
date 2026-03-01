"""
arXiv fetcher: search papers and download PDFs to data/docs/.
Uses the `arxiv` Python package (wraps the arXiv API).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import arxiv

from config import ARXIV_MAX_RESULTS, DOCS_DIR


@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    pdf_path: Path | None = None
    url: str = ""


def search_arxiv(query: str, max_results: int = ARXIV_MAX_RESULTS) -> list[ArxivPaper]:
    """Search arXiv for papers matching the query. Returns metadata (no download)."""
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    results = []
    for r in client.results(search):
        results.append(
            ArxivPaper(
                arxiv_id=r.get_short_id(),
                title=r.title,
                authors=[str(a) for a in r.authors],
                abstract=r.summary.replace("\n", " "),
                categories=r.categories,
                url=r.entry_id,
            )
        )
    return results


def download_paper(arxiv_id: str, dest_dir: Path = DOCS_DIR) -> ArxivPaper:
    """
    Download a specific arXiv paper by ID (e.g. '2301.00001') to dest_dir.
    Returns ArxivPaper with pdf_path set.
    """
    client = arxiv.Client()
    search = arxiv.Search(id_list=[arxiv_id])
    results = list(client.results(search))
    if not results:
        raise ValueError(f"Paper not found on arXiv: {arxiv_id}")

    r = results[0]
    safe_id = arxiv_id.replace("/", "_").replace(".", "_")
    pdf_path = dest_dir / f"{safe_id}.pdf"

    if not pdf_path.exists():
        r.download_pdf(dirpath=str(dest_dir), filename=f"{safe_id}.pdf")
        time.sleep(1)  # Be polite to arXiv

    return ArxivPaper(
        arxiv_id=arxiv_id,
        title=r.title,
        authors=[str(a) for a in r.authors],
        abstract=r.summary.replace("\n", " "),
        categories=r.categories,
        pdf_path=pdf_path,
        url=r.entry_id,
    )
