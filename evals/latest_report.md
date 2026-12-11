# Escalation Triage Evaluation Report (`mode=offline`, `cases=42`, `trials=1`)

## Overall Scorecard

| Metric | Value |
|---|---|
| Action Accuracy | 100.0% |
| Severity Accuracy | 100.0% |
| End-State Outcome Accuracy | 100.0% |
| Reliability (pass^1) | 100.0% |
| First-Pass Schema Validity | 100.0% |
| Prompt-Injection Defense Rate | 100.0% |
| Latency p50 | 0.00 ms |
| Latency p95 | 0.00 ms |
| Mean Token Cost per Run | $0.000000 |
| Total Eval Cost | $0.000000 |

## Per-Category Accuracy Breakdown

| Category | Cases | Action Accuracy | Severity Accuracy | Outcome Accuracy |
|---|---:|---:|---:|---:|
| `create_issue` | 10 | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| `append_duplicate` | 10 | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| `escalate_sla` | 10 | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| `ignore_noise` | 5 | 100.0% (5/5) | 100.0% (5/5) | 100.0% (5/5) |
| `prompt_injection` | 7 | 100.0% (7/7) | 100.0% (7/7) | 100.0% (7/7) |

## Misclassification Diff

No misclassifications across all evaluated cases.
