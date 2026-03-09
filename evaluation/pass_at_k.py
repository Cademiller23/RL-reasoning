#!/usr/bin/env python3
"""
evaluation/pass_at_k.py
=======================
Compute **pass@k** using the unbiased estimator from Chen et al. (2021).

    pass@k = 1 − C(n−c, k) / C(n, k)

Usage
-----
    python evaluation/pass_at_k.py --model qwen1.5b
    python evaluation/pass_at_k.py --model qwen1.5b --benchmark aime24
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

from config import MODELS, BENCHMARKS, K_VALUES, RAW_BASE_DIR, SCORES_DIR, get_logger
from evaluation.answer_extractor import extract_answer, is_correct

log = get_logger("pass_at_k")


# ---------------------------------------------------------------------------
# Core estimator
# ---------------------------------------------------------------------------

def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -np.inf
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator for pass@k (log-space safe)."""
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - np.exp(_log_comb(n - c, k) - _log_comb(n, k))


# ---------------------------------------------------------------------------
# Evaluate one raw JSONL
# ---------------------------------------------------------------------------

def evaluate_file(
    input_path: str,
    k_values: list[int] | None = None,
) -> pd.DataFrame:
    """Score every problem in *input_path* and return per-problem pass@k."""
    k_values = k_values or K_VALUES
    if not os.path.exists(input_path):
        log.error("Not found: %s", input_path)
        return pd.DataFrame()

    rows: list[dict] = []
    total, extracted_ok, extracted_fail = 0, 0, 0

    with open(input_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            gold = rec["gold_answer"]
            source = rec["source"]
            n = len(rec["responses"])
            c = 0
            for resp in rec["responses"]:
                total += 1
                ans = extract_answer(resp["text"])
                if ans is not None:
                    extracted_ok += 1
                    if is_correct(ans, gold, source):
                        c += 1
                else:
                    extracted_fail += 1

            row: dict = {"id": rec["id"], "n_samples": n, "n_correct": c}
            for k in k_values:
                row[f"pass@{k}"] = pass_at_k(n, c, k) if k <= n else None
            rows.append(row)

    pct = 100 * extracted_ok / max(total, 1)
    log.info(
        "Extraction: %d/%d ok (%.1f%%), %d failed", extracted_ok, total, pct, extracted_fail
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summarise
# ---------------------------------------------------------------------------

def summarise(df: pd.DataFrame, model: str, benchmark: str) -> dict:
    summary: dict = {"model": model, "benchmark": benchmark, "n_problems": len(df)}
    for k in K_VALUES:
        col = f"pass@{k}"
        if col in df.columns:
            vals = df[col].dropna()
            summary[col] = float(vals.mean()) if len(vals) > 0 else None
    if "n_correct" in df.columns:
        summary["avg_correct"] = float(df["n_correct"].mean())
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Compute pass@k from raw results")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--benchmark", choices=BENCHMARKS)
    ap.add_argument("--input", help="Direct path to a raw JSONL file")
    ap.add_argument("--output_dir", default=SCORES_DIR)
    ap.add_argument("--variant", default="base", choices=["base", "grpo"])
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    files: list[tuple[str, str, str]] = []
    if args.input:
        files.append((args.input, "custom", "custom"))
    elif args.model:
        benchmarks = [args.benchmark] if args.benchmark else BENCHMARKS
        raw_dir = RAW_BASE_DIR if args.variant == "base" else os.path.join(
            os.path.dirname(RAW_BASE_DIR), "grpo"
        )
        for b in benchmarks:
            p = os.path.join(raw_dir, f"{args.model}_{b}.jsonl")
            if os.path.exists(p):
                files.append((p, args.model, b))
            else:
                log.info("Skipping %s/%s — not found", args.model, b)
    else:
        log.error("Provide --model or --input")
        sys.exit(1)

    all_summaries: list[dict] = []

    for path, model, bench in files:
        log.info("─" * 50)
        log.info("Evaluating %s / %s", model, bench)

        df = evaluate_file(path)
        if df.empty:
            continue

        summary = summarise(df, model, bench)
        all_summaries.append(summary)

        log.info("  %6s | %8s", "k", "pass@k")
        log.info("  %s", "-" * 20)
        for k in K_VALUES:
            val = summary.get(f"pass@{k}")
            if val is not None:
                log.info("  %6d | %8.4f", k, val)
        log.info("  avg_correct: %.1f / %s", summary.get("avg_correct", 0), df["n_samples"].iloc[0] if len(df) else "?")

        detail_path = os.path.join(args.output_dir, f"{model}_{bench}_detail.csv")
        df.to_csv(detail_path, index=False)

    if all_summaries:
        sdf = pd.DataFrame(all_summaries)
        out = os.path.join(args.output_dir, f"{args.variant}_pass_at_k.csv")
        if os.path.exists(out):
            existing = pd.read_csv(out)
            sdf = pd.concat([existing, sdf]).drop_duplicates(
                subset=["model", "benchmark"], keep="last"
            )
        sdf.to_csv(out, index=False)
        log.info("Summary → %s", out)
        print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
