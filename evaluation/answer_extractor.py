"""
evaluation/answer_extractor.py
==============================
Extract a final answer from raw model output and compare it to the gold
standard.  Multiple extraction heuristics are applied in priority order
because base models do **not** produce clean, structured output.

Public API
----------
    extract_answer(text) -> str | None
    is_correct(extracted, gold, source) -> bool
"""

from __future__ import annotations

import re
from typing import Optional

from sympy import simplify, sympify, N as sympy_N
from sympy.parsing.latex import parse_latex


# =====================================================================
# Extraction
# =====================================================================

def extract_answer(text: str) -> Optional[str]:
    """Try several heuristics to pull a final answer from *text*.

    Priority:
        1. ``\\boxed{…}``
        2. ``#### {answer}``
        3. Verbal patterns ("the answer is …", "therefore …")
        4. Last standalone number in the text
    """
    if not text or not text.strip():
        return None
    for fn in (_boxed, _hash_answer, _verbal, _last_number):
        ans = fn(text)
        if ans is not None:
            return ans
    return None


# ------------------------------------------------------------------

def _boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        m = re.search(r"\\boxed\s+(\S+)", text)
        return m.group(1).strip() if m else None
    start = idx + len("\\boxed{")
    depth, i = 1, start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def _hash_answer(text: str) -> Optional[str]:
    m = re.search(r"####\s*(.+?)(?:\n|$)", text)
    return m.group(1).strip() if m else None


def _verbal(text: str) -> Optional[str]:
    tail = text[-600:]
    patterns = [
        r"(?:the|our|final)\s+answer\s+is\s*:?\s*\$?\\?boxed\{([^}]+)\}",
        r"(?:the|our|final)\s+answer\s+is\s*:?\s*\$?\s*(.+?)(?:\.|$|\n)",
        r"(?:therefore|thus|hence|so)\s*,?\s*(?:the answer is)?\s*\$?\s*(.+?)(?:\.|$|\n)",
        r"=\s*\$?\s*\\?boxed\{([^}]+)\}",
        r"=\s*\$?\s*(-?\d[\d,\.]*(?:/\d+)?)\s*(?:\.|$|\n)",
    ]
    for pat in patterns:
        matches = re.findall(pat, tail, re.IGNORECASE)
        if matches:
            ans = matches[-1].strip().rstrip(".")
            ans = ans.strip("$").strip()
            if ans:
                return ans
    return None


def _last_number(text: str) -> Optional[str]:
    nums = re.findall(r"-?\d[\d,]*\.?\d*(?:/\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


# =====================================================================
# Normalisation
# =====================================================================

def _norm(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^\$(.+)\$$", r"\1", s)
    s = re.sub(r"^\\\((.+)\\\)$", r"\1", s)
    s = s.replace(",", "").rstrip(".").strip()
    return s


def _to_float(s: str) -> Optional[float]:
    s = _norm(s)
    if not s:
        return None
    if "/" in s and "\\" not in s:
        parts = s.split("/")
        if len(parts) == 2:
            try:
                return float(parts[0]) / float(parts[1])
            except (ValueError, ZeroDivisionError):
                pass
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100
        except ValueError:
            pass
    try:
        return float(s)
    except ValueError:
        return None


# =====================================================================
# Comparison
# =====================================================================

def is_correct(extracted: str | None, gold: str, source: str = "gsm8k") -> bool:
    """Compare *extracted* answer to *gold*, using benchmark-appropriate logic."""
    if extracted is None:
        return False
    e, g = _norm(extracted), _norm(gold)
    if not e:
        return False
    if e == g:
        return True
    if source == "aime24":
        return _cmp_int(e, g)
    if source == "gsm8k":
        return _cmp_numeric(e, g)
    # math500: try numeric first, then symbolic
    return _cmp_numeric(e, g) or _cmp_symbolic(e, g)


def _cmp_int(a: str, b: str) -> bool:
    try:
        return int(round(float(a))) == int(round(float(b)))
    except (ValueError, OverflowError):
        return False


def _cmp_numeric(a: str, b: str, tol: float = 1e-3) -> bool:
    fa, fb = _to_float(a), _to_float(b)
    if fa is None or fb is None:
        return False
    if fb == 0:
        return abs(fa) < tol
    return abs(fa - fb) / max(abs(fb), 1e-10) < tol


def _cmp_symbolic(a: str, b: str) -> bool:
    try:
        sa = _safe_parse(a)
        sb = _safe_parse(b)
        return bool(simplify(sa - sb) == 0)
    except Exception:
        return False


def _safe_parse(s: str):
    """Attempt LaTeX parse then fall back to ``sympify``."""
    try:
        return parse_latex(s)
    except Exception:
        return sympify(s)
