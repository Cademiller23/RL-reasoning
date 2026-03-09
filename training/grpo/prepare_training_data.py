#!/usr/bin/env python3
"""Prepare GSM8K-train + competition_math for GRPO training (Phase 2)."""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config import TRAINING_DIR, get_logger
log = get_logger("prepare_training_data")

def _gsm_answer(s):
    m = re.search(r"####\s*(.+)", s)
    return m.group(1).strip().replace(",","") if m else s.strip()

def _boxed(s):
    i = s.rfind("\\boxed{")
    if i == -1: return s.strip()
    st = i + len("\\boxed{"); d = 1; j = st
    while j < len(s) and d > 0:
        if s[j] == "{": d += 1
        elif s[j] == "}": d -= 1
        j += 1
    return s[st:j-1].strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(TRAINING_DIR, "grpo", "train_data.jsonl"))
    args = ap.parse_args()
    from datasets import load_dataset
    recs = []
    log.info("Loading GSM8K train …")
    for i, ex in enumerate(load_dataset("openai/gsm8k","main",split="train")):
        recs.append({"id":f"gsm_t_{i}","problem":ex["question"],"answer":_gsm_answer(ex["answer"]),"source":"gsm8k"})
    log.info("Loading competition_math train …")
    for i, ex in enumerate(load_dataset("hendrycks/competition_math",split="train")):
        recs.append({"id":f"cmath_t_{i}","problem":ex["problem"],"answer":_boxed(ex["solution"]),"source":"competition_math"})
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output,"w") as f:
        for r in recs: f.write(json.dumps(r)+"\n")
    log.info("Saved %d examples → %s", len(recs), args.output)

if __name__ == "__main__":
    main()
