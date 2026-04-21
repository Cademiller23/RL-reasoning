"""Compute CoT-pass@k from judged files and save summary CSV.
Two estimators are computed:
 - pass_at_k: standard (any correct answer counts)
 - cot_pass_at_k: only VALID reasoning counts (scales correct count by VALID rate of judged subset)
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import gammaln
import pandas as pd

def pass_at_k(n, c, k):
    """Chen et al. 2021 unbiased estimator via log-space gamma."""
    if n - c < k:
        return 1.0
    log_num = gammaln(n - c + 1) - gammaln(n - c - k + 1) - gammaln(k + 1)
    log_den = gammaln(n + 1) - gammaln(n - k + 1) - gammaln(k + 1)
    return 1.0 - np.exp(log_num - log_den)

JUDGED = Path("./results/judged/base")
OUT = Path("./results")
OUT.mkdir(parents=True, exist_ok=True)

K_VALUES = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

rows = []
summary_by_file = []

for f in sorted(JUDGED.glob("*_judged.jsonl")):
    stem = f.stem.replace("_judged", "")
    # stem format: {model}_{bench}
    parts = stem.rsplit("_", 1)
    if len(parts) != 2:
        print(f"Skipping malformed filename: {f.name}")
        continue
    model, bench = parts[0], parts[1]

    per_prob_std = []
    per_prob_cot = []
    n = None
    total_judged = 0
    total_valid = 0
    total_invalid = 0
    total_lucky = 0
    total_error = 0

    with open(f) as fh:
        for line in fh:
            p = json.loads(line)
            n = p["n_samples"]
            c_standard = p["n_correct"]

            c_valid = 0
            c_invalid = 0
            c_lucky = 0
            c_error = 0
            judged_count = 0
            for comp in p["completions"]:
                j = comp.get("cot_judgment")
                if j is None:
                    continue
                judged_count += 1
                if j == "VALID":
                    c_valid += 1
                elif j == "INVALID":
                    c_invalid += 1
                elif j == "LUCKY":
                    c_lucky += 1
                elif j == "ERROR":
                    c_error += 1

            if judged_count > 0:
                valid_rate = c_valid / judged_count
                c_cot_est = int(round(c_standard * valid_rate))
            else:
                c_cot_est = c_standard

            per_prob_std.append((n, c_standard))
            per_prob_cot.append((n, c_cot_est))

            total_judged += judged_count
            total_valid += c_valid
            total_invalid += c_invalid
            total_lucky += c_lucky
            total_error += c_error

    # File-level summary
    summary_by_file.append({
        "file": f.name,
        "model": model,
        "benchmark": bench,
        "n_problems": len(per_prob_std),
        "judged_total": total_judged,
        "valid_pct": round(100 * total_valid / max(total_judged, 1), 1),
        "invalid_pct": round(100 * total_invalid / max(total_judged, 1), 1),
        "lucky_pct": round(100 * total_lucky / max(total_judged, 1), 1),
        "error_pct": round(100 * total_error / max(total_judged, 1), 1),
    })

    # Per-k rows
    for k in K_VALUES:
        if n is None or k > n:
            continue
        std_passk = np.mean([pass_at_k(nn, cc, k) for nn, cc in per_prob_std])
        cot_passk = np.mean([pass_at_k(nn, cc, k) for nn, cc in per_prob_cot])
        rows.append({
            "model": model,
            "benchmark": bench,
            "k": k,
            "pass_at_k": round(std_passk * 100, 2),
            "cot_pass_at_k": round(cot_passk * 100, 2),
            "lucky_rate_pp": round((std_passk - cot_passk) * 100, 2),
        })

df = pd.DataFrame(rows)
df.to_csv(OUT / "cot_pass_k_summary.csv", index=False)
print(f"Saved {OUT/'cot_pass_k_summary.csv'} with {len(df)} rows\n")

# Print pretty summary by file
print("=" * 80)
print("JUDGMENT DISTRIBUTION PER FILE")
print("=" * 80)
sdf = pd.DataFrame(summary_by_file)
print(sdf.to_string(index=False))

if len(df) > 0:
    print("\n" + "=" * 80)
    print("STANDARD pass@k (%)")
    print("=" * 80)
    print(df.pivot_table(index=["model", "benchmark"], columns="k",
                        values="pass_at_k").round(1).to_string())

    print("\n" + "=" * 80)
    print("CoT-pass@k (only VALID reasoning) (%)")
    print("=" * 80)
    print(df.pivot_table(index=["model", "benchmark"], columns="k",
                        values="cot_pass_at_k").round(1).to_string())

    print("\n" + "=" * 80)
    print("LUCKY-GUESS RATE (pp = pass@k - CoT-pass@k)")
    print("=" * 80)
    print(df.pivot_table(index=["model", "benchmark"], columns="k",
                        values="lucky_rate_pp").round(1).to_string())
