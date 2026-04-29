"""
Judge base-model CoT traces using Claude Sonnet 4.5.
Patched: concurrency=8, 5 retries with exponential backoff, diagnostic logging.
On resume, re-judges ERRORs automatically.
"""
import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import anthropic
from tqdm import tqdm

DATA_DIR = Path("./results/raw/grpo")
OUT_DIR = Path("./results/judged/grpo")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "claude-sonnet-4-5"
CONCURRENCY = 8
MAX_RETRIES = 5
BASE_BACKOFF = 5

N_JUDGE_PER_PROBLEM = 50

JUDGE_PROMPT = """You are grading a student's math solution.

PROBLEM:
{question}

GOLD ANSWER: {gold_answer}

STUDENT'S SOLUTION:
{solution}

The student's final answer matches the gold answer. Judge whether the REASONING is valid.

Classify as exactly ONE of:

VALID - Mathematically correct reasoning. Each step follows logically. Answer is derived, not guessed.

INVALID - Contains mathematical errors, logical gaps, or uses incorrect methods, even though final answer matches (e.g., errors canceled, or lucky guess).

LUCKY - The solution lacks real derivation. Answer is stated without showing valid work, or jumps to answer with only superficial justification.

Reply with exactly one word: VALID, INVALID, or LUCKY. No other text."""

ERROR_COUNTS = {"rate_limit": 0, "timeout": 0, "connection": 0, "parse": 0, "other": 0}

async def judge_one(client, question, gold, solution, sem, diag_log):
    async with sem:
        last_err = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = await client.messages.create(
                    model=MODEL,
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
                ERROR_COUNTS["parse"] += 1
                if len(diag_log) < 10:
                    diag_log.append(f"Unparseable: {repr(text)}")
                return "INVALID"
            except anthropic.RateLimitError as e:
                ERROR_COUNTS["rate_limit"] += 1
                last_err = f"RateLimit"
                await asyncio.sleep(BASE_BACKOFF * (2 ** attempt) + random.random() * 2)
            except anthropic.APIConnectionError as e:
                ERROR_COUNTS["connection"] += 1
                last_err = f"Connection: {e}"
                await asyncio.sleep(BASE_BACKOFF * (2 ** attempt))
            except anthropic.APITimeoutError as e:
                ERROR_COUNTS["timeout"] += 1
                last_err = f"Timeout"
                await asyncio.sleep(BASE_BACKOFF * (2 ** attempt))
            except Exception as e:
                ERROR_COUNTS["other"] += 1
                last_err = f"{type(e).__name__}: {str(e)[:200]}"
                await asyncio.sleep(BASE_BACKOFF * (2 ** attempt))
        if len(diag_log) < 10:
            diag_log.append(f"Gave up after {MAX_RETRIES}: {last_err}")
        return "ERROR"


async def judge_file(raw_path, out_path, max_per_problem):
    client = anthropic.AsyncAnthropic(timeout=90.0)

    judged = {}
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                row = json.loads(line)
                for i, c in enumerate(row.get("completions", [])):
                    # Re-judge ERRORs on resume
                    if "cot_judgment" in c and c["cot_judgment"] != "ERROR":
                        judged[(row["_idx"], i)] = c["cot_judgment"]
        print(f"  Resumed: {len(judged)} valid judgments (ERRORs will retry)")

    problems = []
    with open(raw_path) as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            row["_idx"] = i
            problems.append(row)

    tasks = []
    for prob_idx, prob in enumerate(problems):
        correct_indices = [i for i, c in enumerate(prob["completions"]) if c["correct"]]
        if len(correct_indices) > max_per_problem:
            random.seed(42 + prob_idx)
            correct_indices = random.sample(correct_indices, max_per_problem)
        for ci in correct_indices:
            if (prob_idx, ci) in judged:
                continue
            tasks.append((prob_idx, ci, prob["question"], prob["gold_answer"], prob["completions"][ci]["text"]))

    print(f"  Need to judge {len(tasks)} correct completions")

    if tasks:
        sem = asyncio.Semaphore(CONCURRENCY)
        diag_log = []

        async def run(args):
            prob_idx, ci, q, gold, sol = args
            label = await judge_one(client, q, gold, sol, sem, diag_log)
            return (prob_idx, ci, label)

        start = time.time()
        with tqdm(total=len(tasks), desc=raw_path.stem[:28]) as pbar:
            for fut in asyncio.as_completed([run(t) for t in tasks]):
                prob_idx, ci, label = await fut
                judged[(prob_idx, ci)] = label
                pbar.update(1)
        elapsed = time.time() - start
        rate = len(tasks) / elapsed if elapsed > 0 else 0
        print(f"  Completed in {elapsed:.1f}s ({rate:.1f} req/s)")
        nonzero = {k: v for k, v in ERROR_COUNTS.items() if v > 0}
        if nonzero:
            print(f"  Errors by type: {nonzero}")
        if diag_log:
            print(f"  Sample diagnostic messages:")
            for m in diag_log[:5]:
                print(f"    {m}")

    with open(out_path, "w") as fout:
        for prob_idx, prob in enumerate(problems):
            for ci, comp in enumerate(prob["completions"]):
                if (prob_idx, ci) in judged:
                    comp["cot_judgment"] = judged[(prob_idx, ci)]
            fout.write(json.dumps(prob) + "\n")

    counts = {}
    for lbl in judged.values():
        counts[lbl] = counts.get(lbl, 0) + 1
    total = sum(counts.values())
    if total > 0:
        pretty = " | ".join(f"{k}={v} ({v/total*100:.1f}%)" for k, v in sorted(counts.items()))
        print(f"  Summary: {pretty}")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=None)
    parser.add_argument("--max-per-problem", type=int, default=N_JUDGE_PER_PROBLEM)
    parser.add_argument("--benchmarks", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()

    files = sorted(DATA_DIR.glob("*_raw.jsonl"))
    if args.file:
        files = [Path(args.file)]
    if args.benchmarks:
        files = [f for f in files if any(b in f.stem for b in args.benchmarks)]
    if args.models:
        files = [f for f in files if any(m in f.stem for m in args.models)]

    print(f"Judging {len(files)} files at concurrency={CONCURRENCY}")

    for raw_path in files:
        out_path = OUT_DIR / raw_path.name.replace("_raw.jsonl", "_judged.jsonl")
        print(f"\n{'='*70}\n{raw_path.name}\n{'='*70}")
        for k in ERROR_COUNTS:
            ERROR_COUNTS[k] = 0
        await judge_file(raw_path, out_path, args.max_per_problem)

    print("\n" + "=" * 70)
    print(f"DONE. Output: {OUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
