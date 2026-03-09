#!/usr/bin/env python3
"""
data/download_datasets.py
=========================
Download GSM8K, MATH-500 and AIME-2024 from HuggingFace and persist each
in a unified JSONL schema so every downstream script reads one format.

Usage
-----
    python data/download_datasets.py            # download all
    python data/download_datasets.py --only gsm8k math500  # selective
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path regardless of cwd
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from config import DATA_DIR, get_logger  # noqa: E402

log = get_logger("download_datasets")

# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def _extract_gsm8k_answer(raw_answer: str) -> str:
    """Return the numeric answer that follows ``####`` in a GSM8K answer."""
    m = re.search(r"####\s*(.+?)(?:\n|$)", raw_answer)
    if m:
        return m.group(1).strip().replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", raw_answer)
    if nums:
        return nums[-1].replace(",", "")
    return raw_answer.strip()


def _extract_boxed(text: str) -> str:
    """Return the content inside the *last* ``\\boxed{…}`` in *text*."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        m = re.search(r"\\boxed\s+(\S+)", text)
        return m.group(1).strip() if m else text.strip()
    start = idx + len("\\boxed{")
    depth, i = 1, start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else text.strip()


# ---------------------------------------------------------------------------
# Per-dataset download functions
# ---------------------------------------------------------------------------

def download_gsm8k(data_dir: str) -> int:
    """Download the GSM8K test split and return the number of problems."""
    from datasets import load_dataset

    log.info("Downloading GSM8K test split …")
    ds = load_dataset("openai/gsm8k", "main", split="test")
    out_dir = os.path.join(data_dir, "gsm8k")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "test.jsonl")

    count = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, ex in enumerate(ds):
            record = {
                "id": f"gsm8k_{i}",
                "problem": ex["question"],
                "gold_answer": _extract_gsm8k_answer(ex["answer"]),
                "source": "gsm8k",
                "original_solution": ex["answer"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    log.info("  GSM8K: %d problems → %s", count, out_path)
    return count


def download_math500(data_dir: str) -> int:
    """Download MATH-500 and return the number of problems."""
    from datasets import load_dataset

    log.info("Downloading MATH-500 …")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    out_dir = os.path.join(data_dir, "math500")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "test.jsonl")

    count = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, ex in enumerate(ds):
            record = {
                "id": f"math500_{i}",
                "problem": ex["problem"],
                "gold_answer": _extract_boxed(ex["answer"]),
                "source": "math500",
                "original_solution": ex.get("solution", ex["answer"]),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    log.info("  MATH-500: %d problems → %s", count, out_path)
    return count


def download_aime24(data_dir: str) -> int:
    """Download AIME 2024 and return the number of problems."""
    from datasets import load_dataset

    log.info("Downloading AIME 2024 …")
    # This dataset only has a "train" split on HF
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    out_dir = os.path.join(data_dir, "aime24")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "test.jsonl")

    count = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, ex in enumerate(ds):
            record = {
                "id": f"aime24_{i}",
                "problem": ex["problem"],
                "gold_answer": str(ex["answer"]).strip(),
                "source": "aime24",
                "original_solution": ex.get("solution", ""),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    log.info("  AIME-2024: %d problems → %s", count, out_path)
    return count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_DOWNLOADERS: dict[str, Any] = {
    "gsm8k": download_gsm8k,
    "math500": download_math500,
    "aime24": download_aime24,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download evaluation benchmarks")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(_DOWNLOADERS),
        default=None,
        help="Download only these benchmarks (default: all)",
    )
    args = parser.parse_args()

    targets = args.only or list(_DOWNLOADERS)

    t0 = time.perf_counter()
    totals: dict[str, int] = {}
    for name in targets:
        totals[name] = _DOWNLOADERS[name](DATA_DIR)

    elapsed = time.perf_counter() - t0
    log.info("─" * 50)
    log.info("All downloads complete in %.1fs", elapsed)
    for name, n in totals.items():
        log.info("  %-10s %d problems", name, n)


if __name__ == "__main__":
    main()
