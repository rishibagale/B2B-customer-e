"""Wall-clock timing and model token-cost calculation."""

import importlib
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

try:
    from opentelemetry import trace as _otel_trace
except ImportError:  # pragma: no cover
    _otel_trace = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)
_OTEL_INITIALIZED = False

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


def configure_telemetry() -> bool:
    """Initialize opt-in OTLP tracing if ``OTEL_EXPORTER_OTLP_ENDPOINT`` and SDK exist."""
    global _OTEL_INITIALIZED  # noqa: PLW0603
    if _OTEL_INITIALIZED:
        return True
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint:
        return False
    try:
        trace_mod = importlib.import_module("opentelemetry.trace")
        otlp_mod = importlib.import_module("opentelemetry.exporter.otlp.proto.http.trace_exporter")
        resources_mod = importlib.import_module("opentelemetry.sdk.resources")
        sdk_trace_mod = importlib.import_module("opentelemetry.sdk.trace")
        export_mod = importlib.import_module("opentelemetry.sdk.trace.export")
    except ImportError:
        logger.debug("OTEL_EXPORTER_OTLP_ENDPOINT set but opentelemetry-sdk is unavailable; using no-op tracer.")
        return False

    provider = sdk_trace_mod.TracerProvider(
        resource=resources_mod.Resource.create({"service.name": "escalation-sync-engine"})
    )
    provider.add_span_processor(
        export_mod.BatchSpanProcessor(otlp_mod.OTLPSpanExporter(endpoint=endpoint))
    )
    trace_mod.set_tracer_provider(provider)
    _OTEL_INITIALIZED = True
    return True


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
    """Emit an OpenTelemetry span (lightweight no-op unless an SDK provider is configured)."""
    if _otel_trace is None:
        yield None
        return

    tracer = _otel_trace.get_tracer("escalation_sync_engine")
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if isinstance(value, str | bool | int | float):
                    span.set_attribute(key, value)
                elif value is not None:
                    span.set_attribute(key, str(value))
        yield span
