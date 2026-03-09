"""
config.py — Single source of truth for the RL Reasoning Research project.

Every script imports from here. Edit model IDs after loading in LM Studio.
"""

import os
import logging
from typing import Final

PROJECT_ROOT: Final[str] = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: Final[str] = os.environ.get("LOG_LEVEL", "INFO")
LOG_FORMAT: Final[str] = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str) -> logging.Logger:
    """Return a consistently configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(LOG_LEVEL)
    return logger


# ---------------------------------------------------------------------------
# LM Studio
# ---------------------------------------------------------------------------
LM_STUDIO_BASE_URL: Final[str] = os.environ.get(
    "LM_STUDIO_BASE_URL", "http://localhost:1234/v1"
)
LM_STUDIO_API_KEY: Final[str] = "lm-studio"

# ---------------------------------------------------------------------------
# Models  — UPDATE these after loading each model in LM Studio.
# Run http://localhost:1234/v1/models to see the exact identifier.
# ---------------------------------------------------------------------------
MODELS: dict[str, str] = {
    "qwen1.5b": os.environ.get("MODEL_QWEN1_5B", "qwen2.5-1.5b"),
    "qwen7b": os.environ.get("MODEL_QWEN7B", "qwen2.5-7b"),
    "llama8b": os.environ.get("MODEL_LLAMA8B", "llama-3.1-8b"),
}

JUDGE_MODEL: str = os.environ.get(
    "JUDGE_MODEL", "deepseek-r1-distill-qwen-14b"
)

# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
MAX_K: Final[int] = 256
TEMPERATURE: Final[float] = 0.8
TOP_P: Final[float] = 0.95
MAX_TOKENS = 512       # was 1024 — AIME solutions don't need 1024 tokens from a 1.5B base model
BATCH_SIZE = 4         # was 8 — LM Studio is choking on 8 concurrent requests
REQUEST_TIMEOUT = 300
MAX_RETRIES: Final[int] = 3

K_VALUES: Final[list[int]] = [1, 2, 4, 8, 16, 32, 64, 128, 256]

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
BENCHMARKS: Final[list[str]] = ["gsm8k", "math500", "aime24"]

SUBSET_SIZES: dict[str, int | None] = {
    "gsm8k": 200,
    "math500": 100,
    "aime24": None,
}

RANDOM_SEED: Final[int] = 42

# ---------------------------------------------------------------------------
# Stop sequences — prevent base models from generating new problems
# ---------------------------------------------------------------------------
STOP_SEQUENCES: Final[list[str]] = [
    "\n\nProblem:",
    "\n\n---",
    "\nProblem ",
    "\nQuestion:",
    "\nQ:",
]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR: Final[str] = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR: Final[str] = os.path.join(PROJECT_ROOT, "results")
RAW_DIR: Final[str] = os.path.join(RESULTS_DIR, "raw")
RAW_BASE_DIR: Final[str] = os.path.join(RAW_DIR, "base")
RAW_GRPO_DIR: Final[str] = os.path.join(RAW_DIR, "grpo")
SCORES_DIR: Final[str] = os.path.join(RESULTS_DIR, "scores")
PLOTS_DIR: Final[str] = os.path.join(RESULTS_DIR, "plots")
TRAINING_DIR: Final[str] = os.path.join(PROJECT_ROOT, "training")
CHECKPOINTS_DIR: Final[str] = os.path.join(TRAINING_DIR, "checkpoints")
