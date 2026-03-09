#!/bin/bash
# Usage: nohup bash scripts/run_overnight.sh qwen7b > logs/overnight.log 2>&1 &
MODEL=${1:-qwen7b}
echo "[$(date)] Overnight: ${MODEL}"
python inference/sample_responses.py --model ${MODEL} --benchmark aime24 --max_k 256
python inference/sample_responses.py --model ${MODEL} --benchmark math500 --max_k 256
python inference/sample_responses.py --model ${MODEL} --benchmark gsm8k --max_k 256
python evaluation/pass_at_k.py --model ${MODEL}
echo "[$(date)] Done: ${MODEL}"
