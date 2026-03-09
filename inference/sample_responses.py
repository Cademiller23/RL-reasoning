#!/usr/bin/env python3
"""
inference/sample_responses.py
=============================
Generate K completions per problem for pass@k evaluation.

Features
--------
* Crash-safe: writes one JSONL line per problem **immediately**.
* Resume-safe: skips problems whose IDs already exist in the output file.
* Progress bars via ``tqdm``.

Usage
-----
    python inference/sample_responses.py --model qwen1.5b --benchmark aime24
    python inference/sample_responses.py --model qwen1.5b --benchmark gsm8k --subset 200 --max_k 256
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

from tqdm import tqdm

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

from config import (
    MODELS,
    MAX_K,
    BATCH_SIZE,
    BENCHMARKS,
    DATA_DIR,
    RAW_BASE_DIR,
    SUBSET_SIZES,
    RANDOM_SEED,
    get_logger,
)
from inference.prompts import format_problem
from inference.lm_studio_client import LMStudioClient, test_connection

log = get_logger("sample_responses")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_benchmark(benchmark: str, subset: int | None) -> list[dict]:
    path = os.path.join(DATA_DIR, benchmark, "test.jsonl")
    if not os.path.exists(path):
        log.error("File not found: %s  — run data/download_datasets.py first", path)
        sys.exit(1)
    with open(path, encoding="utf-8") as fh:
        problems = [json.loads(line) for line in fh if line.strip()]
    log.info("Loaded %d problems from %s", len(problems), benchmark)
    if subset is not None and subset < len(problems):
        random.seed(RANDOM_SEED)
        problems = random.sample(problems, subset)
        log.info("  Sub-sampled to %d problems (seed=%d)", len(problems), RANDOM_SEED)
    return problems


def _load_completed_ids(output_path: str) -> set[str]:
    if not os.path.exists(output_path):
        return set()
    ids: set[str] = set()
    with open(output_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


# ---------------------------------------------------------------------------
# Core sampling loop
# ---------------------------------------------------------------------------

async def _sample_one_problem(
    client: LMStudioClient,
    problem: dict,
    max_k: int,
    pbar_samples: tqdm,
) -> dict:
    prompt = format_problem(problem["problem"])

    def _on_progress(done: int) -> None:
        pbar_samples.update(1)

    results = await client.generate_n(prompt, n=max_k, progress_callback=_on_progress)

    errors = sum(1 for r in results if r.error)
    return {
        "id": problem["id"],
        "problem": problem["problem"],
        "gold_answer": problem["gold_answer"],
        "source": problem["source"],
        "num_errors": errors,
        "responses": [
            {"text": r.text, "finish_reason": r.finish_reason, "tokens_used": r.tokens_used}
            for r in results
        ],
    }


async def run(
    model_key: str,
    benchmark: str,
    max_k: int,
    subset: int | None,
    batch_size: int,
    output_dir: str,
) -> None:
    if model_key not in MODELS:
        log.error("Unknown model key '%s'. Choose from %s", model_key, list(MODELS))
        sys.exit(1)

    model_id = MODELS[model_key]
    log.info("=" * 60)
    log.info("  Model     : %s (%s)", model_key, model_id)
    log.info("  Benchmark : %s", benchmark)
    log.info("  K         : %d", max_k)
    log.info("  Batch     : %d", batch_size)
    log.info("=" * 60)

    if not test_connection(model_id):
        sys.exit(1)

    problems = _load_benchmark(benchmark, subset)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{model_key}_{benchmark}.jsonl")

    done_ids = _load_completed_ids(output_path)
    remaining = [p for p in problems if p["id"] not in done_ids]
    log.info("Resume check: %d done, %d remaining", len(done_ids), len(remaining))

    if not remaining:
        log.info("All problems already completed.")
        return

    client = LMStudioClient(model_id=model_id, batch_size=batch_size)

    t0 = time.perf_counter()
    total_errors = 0

    pbar = tqdm(remaining, desc=f"{model_key}/{benchmark}", unit="prob")
    for problem in pbar:
        pt = time.perf_counter()

        pbar_samples = tqdm(
            total=max_k,
            desc=f"  {problem['id']}",
            unit="samp",
            leave=False,
        )

        record = await _sample_one_problem(client, problem, max_k, pbar_samples)
        pbar_samples.close()

        # Persist immediately (crash-safe)
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        total_errors += record["num_errors"]
        elapsed = time.perf_counter() - pt
        pbar.set_postfix(
            t=f"{elapsed:.1f}s",
            err=total_errors,
        )

    pbar.close()
    await client.close()

    wall = time.perf_counter() - t0
    log.info("─" * 60)
    log.info("Done. %d problems, %d total errors, %.1f min", len(remaining), total_errors, wall / 60)
    log.info("Output: %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Generate pass@k samples via LM Studio")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    ap.add_argument("--max_k", type=int, default=MAX_K)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--output_dir", default=RAW_BASE_DIR)
    args = ap.parse_args()

    subset = args.subset if args.subset is not None else SUBSET_SIZES.get(args.benchmark)

    asyncio.run(run(
        model_key=args.model,
        benchmark=args.benchmark,
        max_k=args.max_k,
        subset=subset,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    ))


if __name__ == "__main__":
    main()
