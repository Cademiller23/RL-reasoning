"""
Judge robustness validation: re-judge a stratified sample with Claude Opus 4.6,
compare agreement with Sonnet 4.5.

Sample: 50 VALID + 50 LUCKY + 50 INVALID traces drawn from base + GRPO judged files.
Cost: ~$5-15 for 150 judgments. Completes in ~3-5 min.
"""
import asyncio
import json
import random
import time
from pathlib import Path

import anthropic
from tqdm.asyncio import tqdm_asyncio

JUDGE_MODEL = "claude-opus-4-5"  # Anthropic's latest Opus
CONCURRENCY = 4
MAX_RETRIES = 5

JUDGE_PROMPT = """You are grading a student's math solution.

PROBLEM:
{question}

GOLD ANSWER: {gold_answer}

STUDENT'S SOLUTION:
{solution}

The student's final answer matches the gold answer. Judge whether the REASONING is valid.

Classify as exactly ONE of:

VALID - Mathematically correct reasoning. Each step follows logically. Answer is derived, not guessed.
INVALID - Contains mathematical errors, logical gaps, or uses incorrect methods, even though final answer matches.
LUCKY - The solution lacks real derivation. Answer is stated without showing valid work.

Reply with exactly one word: VALID, INVALID, or LUCKY."""


async def judge_one(client, question, gold, solution, sem):
    async with sem:
        for attempt in range(MAX_RETRIES):
            try:
                resp = await client.messages.create(
                    model=JUDGE_MODEL,
                    max_tokens=15,
                    messages=[{
                        "role": "user",
                        "content": JUDGE_PROMPT.format(
                            question=question[:2000],
                            gold_answer=gold,
                            solution=solution[:5000],
                        ),
                    }],
                )
                text = resp.content[0].text.strip().upper()
                for label in ("VALID", "INVALID", "LUCKY"):
                    if label in text:
                        return label
                return "INVALID"
            except (anthropic.RateLimitError, anthropic.APIConnectionError,
                    anthropic.APITimeoutError):
                await asyncio.sleep(5 * (2 ** attempt))
            except Exception as e:
                await asyncio.sleep(3)
        return "ERROR"


def collect_samples(judged_dirs, n_per_category=50, seed=42):
    """Collect stratified sample across base + GRPO judged files."""
    random.seed(seed)
    by_category = {"VALID": [], "INVALID": [], "LUCKY": []}

    all_files = []
    for d in judged_dirs:
        all_files.extend(Path(d).glob("*_judged.jsonl"))

    print(f"Scanning {len(all_files)} judged files...")
    for f in all_files:
        with open(f) as fh:
            for line in fh:
                p = json.loads(line)
                for comp in p["completions"]:
                    j = comp.get("cot_judgment")
                    if j in by_category and comp.get("correct"):
                        by_category[j].append({
                            "source_file": f.name,
                            "question": p["question"],
                            "gold_answer": p["gold_answer"],
                            "solution": comp["text"],
                            "sonnet_judgment": j,
                        })

    print(f"\nAvailable per category:")
    for cat in by_category:
        print(f"  {cat}: {len(by_category[cat]):,}")

    samples = []
    for cat, items in by_category.items():
        n = min(n_per_category, len(items))
        if n < n_per_category:
            print(f"  WARNING: only {n} {cat} samples available, requested {n_per_category}")
        sampled = random.sample(items, n)
        samples.extend(sampled)

    return samples


async def main():
    samples = collect_samples(
        ["results/judged/base", "results/judged/grpo"],
        n_per_category=50,
    )

    print(f"\nTotal samples: {len(samples)}")
    print(f"Estimated time: ~{len(samples) / CONCURRENCY * 5 / 60:.1f} min")
    print(f"Estimated cost (Opus 4): ~${len(samples) * 0.015:.2f}")
    print()

    client = anthropic.AsyncAnthropic(timeout=90.0)
    sem = asyncio.Semaphore(CONCURRENCY)

    async def run(s):
        label = await judge_one(client, s["question"], s["gold_answer"], s["solution"], sem)
        return {**s, "opus_judgment": label}

    print("Starting Opus judging...")
    t0 = time.time()
    tasks = [run(s) for s in samples]
    results = await tqdm_asyncio.gather(*tasks, desc="Opus judging")
    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.1f}s")

    # Save results
    out_path = Path("results/judge_validation.jsonl")
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved to {out_path}")

    # Filter out ERROR results
    valid_results = [r for r in results if r["opus_judgment"] != "ERROR"]
    print(f"\nUsable results: {len(valid_results)}/{len(results)} (excluding {len(results)-len(valid_results)} errors)")

    # Agreement analysis
    if valid_results:
        agreement = sum(1 for r in valid_results if r["sonnet_judgment"] == r["opus_judgment"])
        print(f"\n{'='*60}")
        print(f"AGREEMENT: {agreement}/{len(valid_results)} ({100*agreement/len(valid_results):.1f}%)")
        print('='*60)

        # Confusion matrix
        cats = ["VALID", "INVALID", "LUCKY"]
        print(f"\nConfusion matrix (rows=Sonnet 4.5, cols=Opus 4):")
        print(f"{'':<10} " + "  ".join(f"{c:>8}" for c in cats))
        for s_cat in cats:
            row = [sum(1 for r in valid_results if r["sonnet_judgment"] == s_cat and r["opus_judgment"] == o_cat) for o_cat in cats]
            total = sum(row)
            row_str = "  ".join(f"{c:>8}" for c in row)
            agreement_pct = f"({100*row[cats.index(s_cat)]/total:.0f}% agree)" if total > 0 else ""
            print(f"  {s_cat:<8}: {row_str}  {agreement_pct}")

        # Cohen's kappa for inter-rater reliability
        try:
            from collections import Counter
            n = len(valid_results)
            po = agreement / n  # observed agreement
            sonnet_counts = Counter(r["sonnet_judgment"] for r in valid_results)
            opus_counts = Counter(r["opus_judgment"] for r in valid_results)
            pe = sum((sonnet_counts[c]/n) * (opus_counts[c]/n) for c in cats)
            kappa = (po - pe) / (1 - pe) if pe < 1 else 0
            print(f"\nCohen's kappa: {kappa:.3f}")
            if kappa >= 0.81: interp = "ALMOST PERFECT agreement"
            elif kappa >= 0.61: interp = "SUBSTANTIAL agreement"
            elif kappa >= 0.41: interp = "MODERATE agreement"
            elif kappa >= 0.21: interp = "FAIR agreement"
            else: interp = "SLIGHT agreement"
            print(f"Interpretation: {interp}")
        except Exception as e:
            print(f"(Could not compute kappa: {e})")


if __name__ == "__main__":
    asyncio.run(main())
