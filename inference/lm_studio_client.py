"""
inference/lm_studio_client.py
=============================
Async client for LM Studio's OpenAI-compatible ``/v1/completions`` endpoint.

* Semaphore-based concurrency control keeps *BATCH_SIZE* requests in-flight.
* Exponential-backoff retry on transient errors.
* Returns structured ``CompletionResult`` dataclass objects.
"""

from __future__ import annotations

import asyncio
import sys
import os
from dataclasses import dataclass, field
from typing import Callable

from openai import AsyncOpenAI, OpenAI

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from config import (
    LM_STUDIO_BASE_URL,
    LM_STUDIO_API_KEY,
    TEMPERATURE,
    TOP_P,
    MAX_TOKENS,
    STOP_SEQUENCES,
    BATCH_SIZE,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    get_logger,
)

log = get_logger("lm_studio_client")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CompletionResult:
    """Immutable result of a single completion request."""
    text: str
    finish_reason: str
    tokens_used: int
    error: str | None = None


# ---------------------------------------------------------------------------
# Async client
# ---------------------------------------------------------------------------

class LMStudioClient:
    """Thin async wrapper around the LM Studio completions API."""

    def __init__(
        self,
        model_id: str,
        batch_size: int = BATCH_SIZE,
        base_url: str = LM_STUDIO_BASE_URL,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        self.model_id = model_id
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self._sem = asyncio.Semaphore(batch_size)
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=LM_STUDIO_API_KEY,
            timeout=float(REQUEST_TIMEOUT),
        )

    # ------------------------------------------------------------------
    # Internal: single completion with retry
    # ------------------------------------------------------------------

    async def _complete_once(self, prompt: str, attempt: int = 0) -> CompletionResult:
        async with self._sem:
            try:
                resp = await self._client.completions.create(
                    model=self.model_id,
                    prompt=prompt,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    stop=STOP_SEQUENCES,
                )
                choice = resp.choices[0]
                return CompletionResult(
                    text=choice.text,
                    finish_reason=choice.finish_reason or "unknown",
                    tokens_used=resp.usage.completion_tokens if resp.usage else 0,
                )
            except Exception as exc:
                if attempt < MAX_RETRIES:
                    wait = 2 ** attempt
                    log.warning(
                        "Request failed (attempt %d/%d), retrying in %ds: %s",
                        attempt + 1, MAX_RETRIES, wait, exc,
                    )
                    await asyncio.sleep(wait)
                    return await self._complete_once(prompt, attempt + 1)
                log.error("Request permanently failed: %s", exc)
                return CompletionResult(
                    text="", finish_reason="error", tokens_used=0, error=str(exc)
                )

    # ------------------------------------------------------------------
    # Public: generate N completions concurrently
    # ------------------------------------------------------------------

    async def generate_n(
        self,
        prompt: str,
        n: int,
        progress_callback: Callable[[int], None] | None = None,
    ) -> list[CompletionResult]:
        """Fire *n* completion requests with concurrency bounded by semaphore.

        Parameters
        ----------
        prompt : str
            The completion prompt.
        n : int
            How many independent completions to generate.
        progress_callback : callable, optional
            Called with the running count of completed requests.
        """
        completed = 0

        async def _task(_idx: int) -> CompletionResult:
            nonlocal completed
            result = await self._complete_once(prompt)
            completed += 1
            if progress_callback is not None:
                progress_callback(completed)
            return result

        tasks = [_task(i) for i in range(n)]
        return list(await asyncio.gather(*tasks))

    async def close(self) -> None:
        await self._client.close()


# ---------------------------------------------------------------------------
# Synchronous smoke test
# ---------------------------------------------------------------------------

def test_connection(model_id: str) -> bool:
    """Quick blocking check that LM Studio is reachable and model is loaded."""
    try:
        client = OpenAI(base_url=LM_STUDIO_BASE_URL, api_key=LM_STUDIO_API_KEY)
        models = client.models.list()
        available = [m.id for m in models.data]
        log.info("LM Studio models: %s", available)

        if model_id not in available:
            log.warning(
                "Model '%s' not loaded. Available: %s  → update config.py",
                model_id, available,
            )
            return False

        resp = client.completions.create(
            model=model_id,
            prompt="What is 2 + 2? The answer is",
            max_tokens=20,
            temperature=0.0,
        )
        log.info("Smoke-test response: '%s'", resp.choices[0].text.strip())
        return True
    except Exception as exc:
        log.error("Connection failed: %s — is LM Studio running on port 1234?", exc)
        return False
