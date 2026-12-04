"""Shared Google GenAI client builder with fast-fail timeouts and model fallbacks."""

from __future__ import annotations

from google import genai
from google.genai import types

FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
)


def build_genai_client(api_key: str, timeout_ms: int = 20000) -> genai.Client:
    """Create a GenAI client bounded by explicit timeout and single-attempt fast failover."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def candidate_models(primary_model: str) -> list[str]:
    """Return deduplicated list starting with configured primary model then fast fallbacks."""
    ordered = [primary_model, *FALLBACK_MODELS]
    seen: set[str] = set()
    result: list[str] = []
    for m in ordered:
        if m and m not in seen:
            seen.add(m)
            result.append(m)
    return result
