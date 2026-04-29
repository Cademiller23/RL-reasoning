"""
Compute k*(t) saturation curve from base + GRPO pass@k data.

For each (model, benchmark, checkpoint), finds the crossover k*:
  k* = smallest k such that base_pass@k >= GRPO_pass@k

Interpretation:
  - Large k* = GRPO is genuinely better (base needs many samples to catch up)
  - Small k* = GRPO has collapsed to a narrow distribution (base catches up fast)
  - k* > max_k = GRPO is strictly better in the tested range
  - k* = 1 = base is as good as or better than GRPO at all k
"""
import json
import glob
import numpy as np
import pandas as pd
from pathlib import Path

# Training step counts per tag (Qwen 1.5B was 500 steps full FT; others 400 steps LoRA)
STEPS = {
    "qwen2.5-1.5b": {"25pct": 125, "50pct": 250, "75pct": 375, "100pct": 500},
    "qwen2.5-7b":   {"25pct": 100, "50pct": 200, "75pct": 300, "100pct": 400},
    "llama-3.1-8b": {"25pct": 100, "50pct": 200, "75pct": 300, "100pct": 400},
}

# Load base pass@k from agg files
base_lookup = {}  # (model, bench) -> {k: pass_rate}
for f in sorted(glob.glob("results/raw/base/*_agg.json")):
    d = json.load(open(f))
    base_lookup[(d["model"], d["benchmark"])] = d["pass_at_k"]

# Load GRPO pass@k
grpo_lookup = {}  # (model, bench, tag) -> {k: pass_rate}
for f in sorted(glob.glob("results/raw/grpo/*_agg.json")):
    d = json.load(open(f))
    grpo_lookup[(d["model"], d["benchmark"], d["tag"])] = d["pass_at_k"]

# Compute k* for each (model, bench, tag)
rows = []
for (model, bench, tag), grpo_passk in grpo_lookup.items():
    base_passk = base_lookup.get((model, bench), {})
    if not base_passk:
        continue

    # Find smallest k where base >= GRPO
    shared_ks = sorted(set(int(k) for k in grpo_passk) & set(int(k) for k in base_passk))

    k_star = None
    for k in shared_ks:
        b = base_passk[str(k)]
        g = grpo_passk[str(k)]
        if b >= g:
            k_star = k
            break

    # If base never catches up within tested range, k_star = ">max_k"
    max_k = max(shared_ks) if shared_ks else 0
    k_star_display = str(k_star) if k_star else f">{max_k}"

    rows.append({
        "model": model,
        "benchmark": bench,
        "tag": tag,
        "training_steps": STEPS[model][tag],
        "k_star": k_star_display,
        "k_star_numeric": k_star if k_star else max_k * 2,  # for plotting
        "max_k_tested": max_k,
        "grpo_passk_max": round(grpo_passk[str(max_k)] * 100, 1) if shared_ks else 0,
        "base_passk_max": round(base_passk[str(max_k)] * 100, 1) if shared_ks else 0,
    })

df = pd.DataFrame(rows).sort_values(["model", "benchmark", "training_steps"])
df.to_csv("results/k_star_saturation.csv", index=False)

# Pretty print by model
for model in ["qwen2.5-1.5b", "qwen2.5-7b", "llama-3.1-8b"]:
    sub = df[df.model == model]
    print(f"\n{'='*90}")
    print(f"k*(t) SATURATION FOR {model}")
    print("Small k* = fast coverage collapse; Large k* or '>max' = GRPO wins in range")
    print('='*90)
    for bench in ["aime24", "math500", "gsm8k"]:
        bsub = sub[sub.benchmark == bench]
        if bsub.empty: continue
        print(f"\n  {bench}:")
        print(f"    {'Steps':<8} {'k*':<10} {'GRPO pass@max':<16} {'Base pass@max':<16} {'Verdict'}")
        for _, r in bsub.iterrows():
            # Verdict
            ks = r["k_star"]
            g = r["grpo_passk_max"]
            b = r["base_passk_max"]
            if ks.startswith(">"):
                verdict = f"GRPO wins at all k ≤ {r['max_k_tested']}"
            elif int(ks) <= 1:
                verdict = "Base ≥ GRPO everywhere"
            elif int(ks) < r["max_k_tested"] // 4:
                verdict = "Fast collapse — base catches quickly"
            elif int(ks) < r["max_k_tested"] // 2:
                verdict = "Moderate collapse"
            else:
                verdict = "Slow collapse — GRPO holds up"
            print(f"    {r['training_steps']:<8} {ks:<10} {g:<16} {b:<16} {verdict}")

# Final summary
print(f"\n\n{'='*90}")
print("SATURATION INTERPRETATION: does k* grow with training steps?")
print('='*90)

for model in ["qwen2.5-1.5b", "qwen2.5-7b", "llama-3.1-8b"]:
    for bench in ["aime24", "math500", "gsm8k"]:
        sub = df[(df.model == model) & (df.benchmark == bench)].sort_values("training_steps")
        if len(sub) < 2: continue
        k_stars = sub["k_star_numeric"].tolist()
        steps = sub["training_steps"].tolist()
        # Simple trend: is the last k* smaller than the first?
        first_k = k_stars[0]
        last_k = k_stars[-1]
        if last_k < first_k:
            trend = f"↓ DIMINISHING RETURNS (k* dropped from {first_k} at {steps[0]} steps to {last_k} at {steps[-1]} steps)"
        elif last_k > first_k:
            trend = f"↑ STILL EXPANDING (k* grew from {first_k} at {steps[0]} steps to {last_k} at {steps[-1]} steps)"
        else:
            trend = f"→ PLATEAU (k* stayed at {first_k})"
        print(f"  {model:<15} {bench:<10} {trend}")

print(f"\nSaved full table to: results/k_star_saturation.csv")
