#!/usr/bin/env python3
"""Quick verification that LM Studio is running and the model responds."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MODELS, LM_STUDIO_BASE_URL, LM_STUDIO_API_KEY, get_logger
from inference.lm_studio_client import test_connection
from openai import OpenAI

log = get_logger("smoke_test")

def main() -> None:
    model_key = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        client = OpenAI(base_url=LM_STUDIO_BASE_URL, api_key=LM_STUDIO_API_KEY)
        available = [m.id for m in client.models.list().data]
        log.info("Models in LM Studio: %s", available)
    except Exception as e:
        log.error("Cannot reach LM Studio: %s", e)
        sys.exit(1)

    keys = [model_key] if model_key else list(MODELS)
    for k in keys:
        mid = MODELS.get(k, k)
        log.info("Testing %s (%s) …", k, mid)
        if mid not in available:
            log.warning("  NOT loaded. Available: %s", available)
            continue
        ok = test_connection(mid)
        log.info("  %s", "PASS" if ok else "FAIL")

if __name__ == "__main__":
    main()
