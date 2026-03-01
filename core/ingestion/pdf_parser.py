"""
PDF parser: extracts text and flags equation-heavy regions using LaTeX pattern detection.
Uses PyMuPDF (fitz) for fast, layout-aware text extraction.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import fitz  # PyMuPDF


# Patterns that indicate a block contains physics equations
_EQ_PATTERNS = [
    r"\$\$.+?\$\$",                         # display math
    r"(?<!\$)\$[^$\n]+\$(?!\$)",            # inline math
    r"\\begin\{(equation|align|eqnarray|gather|multline|array)\*?\}",
    r"\\(frac|int|sum|prod|partial|nabla|hbar|psi|phi|alpha|beta|gamma|delta|"
    r"lambda|mu|nu|sigma|omega|Omega|Gamma|Delta|Sigma|Pi|Phi|Psi|"
    r"epsilon|zeta|eta|theta|kappa|rho|tau|chi|xi|iota|ell)\b",
    r"\\(mathcal|mathbf|mathrm|mathbb|vec|hat|bar|tilde|dot|ddot)\{",
]
_EQ_RE = re.compile("|".join(_EQ_PATTERNS), re.DOTALL)

# Patterns for theorem/definition/lemma/proposition/proof headers
_THEOREM_RE = re.compile(
    r"^(Theorem|Lemma|Proposition|Corollary|Definition|Remark|Proof|"
    r"Claim|Conjecture|Assumption|Notation)\b",
    re.IGNORECASE | re.MULTILINE,
)

# Section/chapter headers
_SECTION_RE = re.compile(
    r"^(\d+\.?\d*\.?\d*\s+[A-Z][^\n]{3,60}|"
    r"(Abstract|Introduction|Conclusion|References|Appendix)[^\n]*)\s*$",
    re.MULTILINE,
)


@dataclass
class RawBlock:
    content: str
    page: int
    block_type: str   # "text" | "equation" | "theorem" | "derivation"
    section: str = ""


def _classify_block(text: str) -> str:
    """Heuristically classify a text block by content type."""
    eq_hits = len(_EQ_RE.findall(text))
    total_lines = max(text.count("\n") + 1, 1)
    eq_density = eq_hits / total_lines

    if _THEOREM_RE.search(text):
        return "theorem"
    if eq_density > 0.6 and total_lines >= 3:
        return "derivation"
    if eq_density > 0.1 or eq_hits >= 2:
        return "equation"
    return "text"


def parse_pdf(path: str | Path) -> Iterator[RawBlock]:
    """
    Yield RawBlocks from a PDF file.
    Each PyMuPDF text block becomes one RawBlock (later chunked by chunker.py).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(str(path))
    current_section = "Introduction"

    for page_num, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks")  # [(x0,y0,x1,y1,text,block_no,block_type)]
        for block in blocks:
            text = block[4].strip()
            if not text or len(text) < 20:
                continue

            # Update section tracker
            sec_match = _SECTION_RE.search(text)
            if sec_match:
                current_section = sec_match.group(0).strip()

            block_type = _classify_block(text)
            yield RawBlock(
                content=text,
                page=page_num,
                block_type=block_type,
                section=current_section,
            )

    doc.close()
