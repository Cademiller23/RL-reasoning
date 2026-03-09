"""
inference/prompts.py
====================
Zero-shot, completion-style prompt templates for **base** (non-instruct)
language models.  Base models are next-token predictors — we give them a
prefix that looks like the beginning of a worked math solution so they
continue generating one.
"""

from __future__ import annotations


def format_problem(problem_text: str) -> str:
    """Build a completion prompt from a raw math problem.

    The prompt is intentionally minimal and identical across all benchmarks
    and models for a fair comparison.
    """
    return f"Problem: {problem_text}\n\nSolution: Let me solve this step by step.\n"
