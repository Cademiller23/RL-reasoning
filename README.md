# Does RL Actually Teach LLMs to Reason?

Pass@k and CoT-pass@k evaluation across GSM8K, MATH-500, AIME-2024.

## 3-Hour Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python data/download_datasets.py

# Load Qwen2.5-1.5B BASE in LM Studio → start server on port 1234
# Update MODELS["qwen1.5b"] in config.py with exact model ID
python scripts/smoke_test.py qwen1.5b

python inference/sample_responses.py --model qwen1.5b --benchmark aime24 --max_k 256
python evaluation/pass_at_k.py --model qwen1.5b --benchmark aime24
```
# RL-reasoning
