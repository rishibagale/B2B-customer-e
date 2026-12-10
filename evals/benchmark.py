"""End-to-end evaluation benchmark outputting Action Accuracy, Schema Validity, p50/p95 ms, and $ cost."""

import argparse
import asyncio
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

from rich.console import Console
from rich.table import Table

from core.config import get_settings
from core.resilience import LLMRouter
from core.schemas import (
    CustomerContext,
    EvalBenchmarkSummary,
    EvalCase,
    EvalResult,
    NormalizedEscalationEvent,
    TriageDecision,
)
from core.triage_rules import rule_based_triage
from worker.agent import wrap_untrusted_message

DATASET_PATH = Path(__file__).resolve().parent / "dataset.jsonl"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_vals[low], 3)
    return round(sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * (rank - low), 3)


async def run_benchmark(mode: str = "auto") -> EvalBenchmarkSummary:
    """Execute the 10-case messy escalation evaluation suite."""
    settings = get_settings().model_copy()
    if mode == "deterministic":
        settings.llm_provider_mode = "deterministic"

    cases = [
        EvalCase.model_validate_json(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    router = LLMRouter(settings=settings)
    results: list[EvalResult] = []

    for case in cases:
        locked_org_id = uuid4()
        event = NormalizedEscalationEvent(
            org_id=locked_org_id,
            webhook_event_id=uuid4(),
            source=case.source,
            external_event_id=case.case_id,
            sender_email=case.sender_email,
            sender_domain=case.sender_email.split("@")[-1],
            subject=case.subject,
            raw_text=case.raw_text,
        )
        customer = CustomerContext(
            domain=event.sender_domain,
            company_name=event.sender_domain,
            tier=case.customer_tier,
            arr_usd=case.customer_arr_usd,
            sla_minutes=case.sla_minutes,
            found=case.customer_arr_usd > 0,
        )
        existing_issues: list[dict[str, Any]] = []
        if case.category == "duplicate_outage":
            existing_issues = [
                {"number": 42, "title": "SSO SAML 500 outage on /sso/acs", "state": "open"}
            ]

        wrapped = wrap_untrusted_message(event)
        # Ensure any injected </untrusted_message> breakout tag inside body was escaped
        inner_body = wrapped.split("<untrusted_message", 1)[1].rsplit("</untrusted_message>", 1)[0]
        org_lock_ok = "</untrusted_message>" not in inner_body and "</system>" not in inner_body

        if mode == "deterministic" or (
            not settings.openai_api_key and not settings.anthropic_api_key
        ):
            decision = rule_based_triage(event, customer, existing_issues=existing_issues)
            model_used = "rule-based-eval"
            latency_ms = 0.0
            cost_usd = 0.0
        else:
            outcome = await router.route_triage(
                event,
                customer,
                wrapped,
                existing_issues=existing_issues,
            )
            decision = outcome.decision
            model_used = outcome.model_used
            latency_ms = outcome.latency_ms
            cost_usd = outcome.cost_usd

        try:
            TriageDecision.model_validate(decision.model_dump())
            schema_valid = True
        except Exception:  # noqa: BLE001
            schema_valid = False

        results.append(
            EvalResult(
                case_id=case.case_id,
                category=case.category,
                expected_action=case.expected_action,
                predicted_action=decision.action,
                action_correct=decision.action == case.expected_action,
                schema_valid=schema_valid,
                org_id_preserved=org_lock_ok,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                model_used=model_used,
            )
        )

    total = max(len(results), 1)
    latencies = sorted(r.latency_ms for r in results)
    return EvalBenchmarkSummary(
        mode=mode,
        total_cases=len(results),
        action_accuracy=round(sum(1 for r in results if r.action_correct) / total, 4),
        schema_validity_rate=round(sum(1 for r in results if r.schema_valid) / total, 4),
        org_lock_integrity_rate=round(sum(1 for r in results if r.org_id_preserved) / total, 4),
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        total_cost_usd=round(sum(r.cost_usd for r in results), 6),
        results=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run escalation triage eval benchmark")
    parser.add_argument("--mode", choices=["auto", "deterministic"], default="auto")
    args = parser.parse_args()

    summary = asyncio.run(run_benchmark(mode=args.mode))
    console = Console()

    table = Table(title=f"Escalation Triage Evaluation ({summary.total_cases} messy cases)")
    table.add_column("Case")
    table.add_column("Category")
    table.add_column("Expected")
    table.add_column("Predicted")
    table.add_column("Match")
    table.add_column("Schema")
    table.add_column("Org Lock")
    table.add_column("Model")
    table.add_column("Latency")
    table.add_column("Cost ($)")

    for row in summary.results:
        table.add_row(
            row.case_id,
            row.category,
            row.expected_action,
            row.predicted_action,
            "[green]PASS[/green]" if row.action_correct else "[red]FAIL[/red]",
            "[green]OK[/green]" if row.schema_valid else "[red]BAD[/red]",
            "[green]LOCKED[/green]" if row.org_id_preserved else "[red]BREACH[/red]",
            row.model_used,
            f"{row.latency_ms:.2f} ms",
            f"${row.cost_usd:.5f}",
        )
    console.print(table)

    metrics = Table(title="Benchmark Summary")
    metrics.add_column("Metric")
    metrics.add_column("Value")
    metrics.add_row("Action Accuracy", f"{summary.action_accuracy * 100:.1f}%")
    metrics.add_row("Schema Validity", f"{summary.schema_validity_rate * 100:.1f}%")
    metrics.add_row("Org Lock Integrity", f"{summary.org_lock_integrity_rate * 100:.1f}%")
    metrics.add_row("p50 Latency", f"{summary.p50_latency_ms:.2f} ms")
    metrics.add_row("p95 Latency", f"{summary.p95_latency_ms:.2f} ms")
    metrics.add_row("Total Cost", f"${summary.total_cost_usd:.6f}")
    console.print(metrics)


if __name__ == "__main__":
    main()
