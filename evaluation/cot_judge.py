#!/usr/bin/env python3
"""
evaluation/cot_judge.py
=======================
Send correct-answer responses to a judge model to validate reasoning quality,
yielding the **CoT-pass@k** metric.

Usage
-----
    python evaluation/cot_judge.py --model qwen1.5b --benchmark aime24
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm
from openai import AsyncOpenAI

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

from config import (
    MODELS, BENCHMARKS, K_VALUES, RAW_BASE_DIR, SCORES_DIR,
    LM_STUDIO_BASE_URL, LM_STUDIO_API_KEY, JUDGE_MODEL, get_logger,
)
from evaluation.answer_extractor import extract_answer, is_correct
from evaluation.cot_prompts import SYSTEM_PROMPT, format_judge_prompt
from evaluation.pass_at_k import pass_at_k

log = get_logger("cot_judge")


class CoTJudge:
    def __init__(self, model_id: str = JUDGE_MODEL, batch_size: int = 4) -> None:
        self.model_id = model_id
        self._sem = asyncio.Semaphore(batch_size)
        self._client = AsyncOpenAI(
            base_url=LM_STUDIO_BASE_URL, api_key=LM_STUDIO_API_KEY, timeout=120.0,
        )

    async def judge(self, problem: str, gold: str, output: str) -> bool:
        async with self._sem:
            try:
                resp = await self._client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": format_judge_prompt(problem, gold, output)},
                    ],
                    max_tokens=200,
                    temperature=0.0,
                )
                text = resp.choices[0].message.content.strip().upper(); return "VALID" in text and "INVALID" not in text
            except Exception as exc:
                log.warning("Judge error: %s", exc)
                return False

    async def close(self) -> None:
        await self._client.close()


async def _run(input_path: str, model: str, bench: str, judge: CoTJudge) -> None:
    log.info("CoT-pass@k: %s / %s", model, bench)
    with open(input_path, encoding="utf-8") as fh:
        records = [json.loads(l) for l in fh if l.strip()]

    judged_path = input_path.replace(".jsonl", "_cot_judged.jsonl")
    done_ids: set[str] = set()
    if os.path.exists(judged_path):
        with open(judged_path, encoding="utf-8") as fh:
            for l in fh:
                try:
                    done_ids.add(json.loads(l)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass
        log.info("  Resuming — %d already judged", len(done_ids))

    for rec in tqdm(records, desc="Problems"):
        if rec["id"] in done_ids:
            continue
        gold, source = rec["gold_answer"], rec["source"]
        n = len(rec["responses"])
        c_ans, c_cot = 0, 0
        correct_idxs: list[int] = []
        for i, r in enumerate(rec["responses"]):
            ans = extract_answer(r["text"])
            if ans is not None and is_correct(ans, gold, source):
                c_ans += 1
                correct_idxs.append(i)

        if correct_idxs:
            verdicts = await asyncio.gather(
                *[judge.judge(rec["problem"], gold, rec["responses"][i]["text"])
                  for i in correct_idxs]
            )
            c_cot = sum(verdicts)

        row: dict = {"id": rec["id"], "n": n, "c_ans": c_ans, "c_cot": c_cot}
        for k in K_VALUES:
            if k <= n:
                row[f"pass@{k}"] = pass_at_k(n, c_ans, k)
                row[f"cot_pass@{k}"] = pass_at_k(n, c_cot, k)
        with open(judged_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    log.info("  Saved → %s", judged_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--benchmark", choices=BENCHMARKS)
    ap.add_argument("--input")
    ap.add_argument("--judge_model", default=JUDGE_MODEL)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--variant", default="base")
    args = ap.parse_args()

    judge = CoTJudge(model_id=args.judge_model, batch_size=args.batch_size)

    if args.input:
        asyncio.run(_run(args.input, "custom", "custom", judge))
    elif args.model:
        benchmarks = [args.benchmark] if args.benchmark else BENCHMARKS
        raw_dir = RAW_BASE_DIR if args.variant == "base" else os.path.join(os.path.dirname(RAW_BASE_DIR), "grpo")
        for b in benchmarks:
            p = os.path.join(raw_dir, f"{args.model}_{b}.jsonl")
            if os.path.exists(p):
                asyncio.run(_run(p, args.model, b, judge))
    asyncio.run(judge.close())


if __name__ == "__main__":
    main()
