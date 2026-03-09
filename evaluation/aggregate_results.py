#!/usr/bin/env python3
"""
evaluation/aggregate_results.py
===============================
Read pass@k CSVs, print master table, generate plots.

    python evaluation/aggregate_results.py
    python evaluation/aggregate_results.py --compare   # base vs GRPO
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

from config import K_VALUES, SCORES_DIR, PLOTS_DIR, get_logger

log = get_logger("aggregate")

COLORS = {"qwen1.5b": "#2196F3", "qwen7b": "#4CAF50", "llama8b": "#FF9800"}


def _load(variant: str) -> pd.DataFrame:
    p = os.path.join(SCORES_DIR, f"{variant}_pass_at_k.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    return pd.read_csv(p)


def plot_curves(df: pd.DataFrame, variant: str) -> None:
    benchmarks = sorted(df["benchmark"].unique())
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(6 * len(benchmarks), 5), squeeze=False)
    for ax, bench in zip(axes[0], benchmarks):
        for _, row in df[df["benchmark"] == bench].iterrows():
            ks, vals = [], []
            for k in K_VALUES:
                c = f"pass@{k}"
                if c in row and pd.notna(row[c]):
                    ks.append(k)
                    vals.append(row[c])
            if ks:
                ax.plot(ks, vals, "o-", label=row["model"],
                        color=COLORS.get(row["model"], "gray"), lw=2, ms=4)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("k (log₂)")
        ax.set_ylabel("pass@k")
        ax.set_title(f"{bench} — {variant}")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(PLOTS_DIR, exist_ok=True)
    out = os.path.join(PLOTS_DIR, f"{variant}_pass_at_k_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


def plot_compare(base: pd.DataFrame, grpo: pd.DataFrame) -> None:
    benchmarks = sorted(set(base["benchmark"]) & set(grpo["benchmark"]))
    models = sorted(set(base["model"]) & set(grpo["model"]))
    fig, axes = plt.subplots(len(models), len(benchmarks),
                              figsize=(6 * len(benchmarks), 5 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        for j, b in enumerate(benchmarks):
            ax = axes[i][j]
            for src, label, style, color in [
                (base, "Base", "o-", "#2196F3"), (grpo, "GRPO", "s-", "#F44336")
            ]:
                r = src[(src["model"] == m) & (src["benchmark"] == b)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ks, vs = [], []
                for k in K_VALUES:
                    c = f"pass@{k}"
                    if c in r and pd.notna(r[c]):
                        ks.append(k)
                        vs.append(r[c])
                ax.plot(ks, vs, style, label=label, color=color, lw=2)
            ax.set_xscale("log", base=2)
            ax.set_title(f"{m} — {b}")
            ax.set_ylim(0, 1.05)
            ax.legend()
            ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "base_vs_grpo.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)

    if args.compare:
        b, g = _load("base"), _load("grpo")
        if b.empty or g.empty:
            log.error("Need both base and grpo CSVs for comparison.")
            sys.exit(1)
        plot_compare(b, g)
    else:
        df = _load(args.variant)
        if df.empty:
            log.error("No results for '%s'. Run pass_at_k.py first.", args.variant)
            sys.exit(1)
        print(df.to_string(index=False))
        plot_curves(df, args.variant)


if __name__ == "__main__":
    main()
