"""
SymPy tool: parse and manipulate physics expressions from LaTeX or plain text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import sympy
from sympy import latex, simplify, expand, factor, symbols
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application


@dataclass
class SympyResult:
    original: str
    simplified: str
    latex_out: str
    error: str | None = None


def _try_parse_latex(expr_str: str) -> sympy.Expr | None:
    """Try parsing as LaTeX first."""
    # Strip surrounding $ signs
    cleaned = expr_str.strip().strip("$")
    try:
        return parse_latex(cleaned)
    except Exception:
        return None


def _try_parse_sympy(expr_str: str) -> sympy.Expr | None:
    """Try parsing as SymPy expression string."""
    transformations = standard_transformations + (implicit_multiplication_application,)
    try:
        return parse_expr(expr_str, transformations=transformations)
    except Exception:
        return None


def evaluate(expression: str, operation: str = "simplify") -> SympyResult:
    """
    Parse and evaluate a mathematical expression.

    Args:
        expression: LaTeX or plain SymPy expression string.
        operation: "simplify" | "expand" | "factor"

    Returns:
        SympyResult with simplified LaTeX output.
    """
    expr = _try_parse_latex(expression) or _try_parse_sympy(expression)

    if expr is None:
        return SympyResult(
            original=expression,
            simplified="",
            latex_out="",
            error=f"Could not parse expression: {expression!r}",
        )

    try:
        ops = {"simplify": simplify, "expand": expand, "factor": factor}
        result = ops.get(operation, simplify)(expr)
        return SympyResult(
            original=expression,
            simplified=str(result),
            latex_out=f"${latex(result)}$",
        )
    except Exception as e:
        return SympyResult(
            original=expression,
            simplified="",
            latex_out="",
            error=str(e),
        )


# Intent detection: does a query need the SymPy tool?
_SYMPY_TRIGGERS = re.compile(
    r"\b(simplif|expand|factor|comput|calculat|evaluat|check|verif|deriv|integrat|"
    r"differenti|solve|eigenval|eigenvektor|trace|determinant)\w*\b",
    re.IGNORECASE,
)

_EXPR_PATTERN = re.compile(
    r"(\$[^$]+\$|\\\([^)]+\\\)|[a-zA-Z]\^[{0-9]|\b(exp|sin|cos|tan|log|sqrt|pi|hbar)\b)",
)


def should_use_sympy(query: str) -> bool:
    """Heuristic: returns True if query likely wants symbolic computation."""
    return bool(_SYMPY_TRIGGERS.search(query) and _EXPR_PATTERN.search(query))
