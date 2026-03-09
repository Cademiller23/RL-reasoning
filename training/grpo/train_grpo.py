#!/usr/bin/env python3
"""GRPO training with MLX-GRPO. Phase 2 — implement after base evaluation."""
import argparse, yaml, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Model: {cfg['model']['name']}")
    print(f"LR:    {cfg['training']['learning_rate']}")
    print("Phase 2 — complete base evaluation first.")
    sys.exit(0)

if __name__ == "__main__":
    main()
