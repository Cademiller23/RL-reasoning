#!/bin/bash
set -e
echo "═══════════════════════════════════════════"
echo "  RL Reasoning — Base Model Evaluation"
echo "═══════════════════════════════════════════"

echo ">>> Load Qwen2.5-1.5B BASE in LM Studio, then press ENTER"
read -p ""
python inference/sample_responses.py --model qwen1.5b --benchmark aime24 --max_k 256
python inference/sample_responses.py --model qwen1.5b --benchmark math500 --max_k 256
python inference/sample_responses.py --model qwen1.5b --benchmark gsm8k --max_k 256
python evaluation/pass_at_k.py --model qwen1.5b
echo "✅ Qwen 1.5B done"

echo ">>> Load Qwen2.5-7B BASE in LM Studio, then press ENTER"
read -p ""
python inference/sample_responses.py --model qwen7b --benchmark aime24 --max_k 256
python inference/sample_responses.py --model qwen7b --benchmark math500 --max_k 256
python inference/sample_responses.py --model qwen7b --benchmark gsm8k --max_k 256
python evaluation/pass_at_k.py --model qwen7b
echo "✅ Qwen 7B done"

echo ">>> Load Llama-3.1-8B BASE in LM Studio, then press ENTER"
read -p ""
python inference/sample_responses.py --model llama8b --benchmark aime24 --max_k 256
python inference/sample_responses.py --model llama8b --benchmark math500 --max_k 256
python inference/sample_responses.py --model llama8b --benchmark gsm8k --max_k 256
python evaluation/pass_at_k.py --model llama8b
echo "✅ Llama 8B done"

python evaluation/aggregate_results.py --variant base
echo "═══ ALL BASE EVALUATIONS COMPLETE ═══"
