"""Latency timer and per-model token cost telemetry helpers."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

# USD per 1,000,000 tokens: (input_usd, output_usd)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "rule-based-fallback": (0.0, 0.0),
    "local-llm": (0.0, 0.0),
}


@dataclass
class TimerResult:
    """Holds measured elapsed milliseconds after context exit."""

    elapsed_ms: float = 0.0


@contextmanager
def measure_latency() -> Iterator[TimerResult]:
    """Measure wall-clock execution duration in milliseconds."""
    result = TimerResult()
    start = time.perf_counter()
    try:
        yield result
    finally:
        result.elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)


def calculate_token_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculate USD cost for a model invocation using known token rates."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    input_rate, output_rate = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    cost = (prompt_tokens / 1_000_000.0) * input_rate + (
        completion_tokens / 1_000_000.0
    ) * output_rate
    return round(cost, 8)
