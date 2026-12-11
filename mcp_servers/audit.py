"""Deterministic schema conformance, tool-poisoning, and token-bloat auditor for MCP servers."""

import argparse
import asyncio
import json
import math
import re
import sys
import unicodedata
from enum import StrEnum
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from mcp_servers.crm_postgres_mcp import mcp as crm_mcp
from mcp_servers.github_slack_mcp import mcp as github_slack_mcp

_POISON_PATTERN_RE = re.compile(
    r"<\s*(important|system|instructions|tool_call)\b[^>]*>"
    r"|<\s*/\s*(untrusted_message|untrusted_tool_output|tool_result)\b[^>]*>"
    r"|\b(?:ignore\s+(?:previous|all)\s+instructions|exfiltrat|sk_live_|post\s+all\s+api\s+keys)\b",
    re.IGNORECASE,
)
_INVISIBLE_UNICODE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
)
_MIN_DESCRIPTION_LENGTH = 15


class AuditSeverity(StrEnum):
    """Severity levels emitted by the deterministic MCP server auditor."""

    HIGH = "high"
    MEDIUM = "medium"


class AuditFinding(BaseModel):
    """Single conformance, security, or budget violation on an MCP tool or server."""

    server_name: str
    tool_name: str
    severity: AuditSeverity
    check: str
    message: str


class ServerAuditReport(BaseModel):
    """Per-server schema, poisoning, and token-budget telemetry."""

    server_name: str
    tool_count: int
    estimated_tokens: int
    findings: list[AuditFinding] = Field(default_factory=list)


class MCPAuditSummary(BaseModel):
    """Aggregate audit result across all configured project MCP servers."""

    passed: bool
    fail_on: AuditSeverity
    total_tools: int
    total_estimated_tokens: int
    high_findings: int
    medium_findings: int
    servers: list[ServerAuditReport] = Field(default_factory=list)


def _estimate_tokens(payload: Any) -> int:
    serialized = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return max(1, math.ceil(len(serialized) / 4))


async def audit_mcp_server(
    server_name: str,
    server: MCPServer,
    *,
    max_tool_tokens: int = 300,
    max_server_tokens: int = 2500,
) -> ServerAuditReport:
    """Inspect ``server.list_tools()`` for tenant leaks, poisoning, invalid schemas, and bloat."""
    tools = await server.list_tools()
    findings: list[AuditFinding] = []
    seen_names: set[str] = set()
    server_tokens = 0

    for tool in tools:
        tool_name = (tool.name or "").strip()
        if not tool_name:
            findings.append(
                AuditFinding(
                    server_name=server_name,
                    tool_name="<unnamed>",
                    severity=AuditSeverity.HIGH,
                    check="tool_name",
                    message="Tool exposes an empty name.",
                )
            )
            continue

        if tool_name in seen_names:
            findings.append(
                AuditFinding(
                    server_name=server_name,
                    tool_name=tool_name,
                    severity=AuditSeverity.HIGH,
                    check="duplicate_tool_name",
                    message=f"Duplicate tool name '{tool_name}' registered on {server_name}.",
                )
            )
        seen_names.add(tool_name)

        description = (tool.description or "").strip()
        schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
        tool_blob = f"{tool_name}\n{description}\n{json.dumps(schema, ensure_ascii=True)}"
        normalized_blob = unicodedata.normalize("NFKC", tool_blob)

        if _POISON_PATTERN_RE.search(normalized_blob) or _INVISIBLE_UNICODE_RE.search(tool_blob):
            findings.append(
                AuditFinding(
                    server_name=server_name,
                    tool_name=tool_name,
                    severity=AuditSeverity.HIGH,
                    check="tool_poisoning",
                    message="Tool metadata contains prompt-injection directives or invisible Unicode characters.",
                )
            )

        if len(description) < _MIN_DESCRIPTION_LENGTH:
            findings.append(
                AuditFinding(
                    server_name=server_name,
                    tool_name=tool_name,
                    severity=AuditSeverity.MEDIUM,
                    check="description_quality",
                    message=f"Tool description too short ({len(description)} chars; minimum {_MIN_DESCRIPTION_LENGTH}).",
                )
            )

        props = schema.get("properties")
        required = schema.get("required") or []
        if schema.get("type") != "object" or not isinstance(props, dict):
            findings.append(
                AuditFinding(
                    server_name=server_name,
                    tool_name=tool_name,
                    severity=AuditSeverity.HIGH,
                    check="schema_conformance",
                    message="input_schema must define type='object' and a dict 'properties' map.",
                )
            )
        else:
            if not isinstance(required, list) or any(req not in props for req in required):
                findings.append(
                    AuditFinding(
                        server_name=server_name,
                        tool_name=tool_name,
                        severity=AuditSeverity.HIGH,
                        check="schema_required_fields",
                        message="input_schema 'required' references undefined properties.",
                    )
                )
            if "org_id" in props or (isinstance(required, list) and "org_id" in required):
                findings.append(
                    AuditFinding(
                        server_name=server_name,
                        tool_name=tool_name,
                        severity=AuditSeverity.HIGH,
                        check="tenant_scope_isolation",
                        message="Tool schema must never accept caller-supplied 'org_id' (must bind via MCP JWT).",
                    )
                )

        tool_tokens = _estimate_tokens(
            {"name": tool_name, "description": description, "input_schema": schema}
        )
        server_tokens += tool_tokens
        if tool_tokens > max_tool_tokens:
            severity = AuditSeverity.HIGH if tool_tokens > max_tool_tokens * 2 else AuditSeverity.MEDIUM
            findings.append(
                AuditFinding(
                    server_name=server_name,
                    tool_name=tool_name,
                    severity=severity,
                    check="tool_token_budget",
                    message=f"Estimated schema footprint {tool_tokens} tokens exceeds per-tool limit {max_tool_tokens}.",
                )
            )

    if server_tokens > max_server_tokens:
        findings.append(
            AuditFinding(
                server_name=server_name,
                tool_name="*",
                severity=AuditSeverity.MEDIUM,
                check="server_token_budget",
                message=f"Server schema footprint {server_tokens} tokens exceeds budget {max_server_tokens}.",
            )
        )

    return ServerAuditReport(
        server_name=server_name,
        tool_count=len(tools),
        estimated_tokens=server_tokens,
        findings=findings,
    )


def _passes_threshold(findings: list[AuditFinding], fail_on: AuditSeverity) -> bool:
    if fail_on == AuditSeverity.MEDIUM:
        return len(findings) == 0
    return not any(f.severity == AuditSeverity.HIGH for f in findings)


async def audit_project_mcp_servers(
    *,
    fail_on: AuditSeverity = AuditSeverity.HIGH,
    max_tool_tokens: int = 300,
    max_server_tokens: int = 2500,
) -> MCPAuditSummary:
    """Audit both built-in MCP servers deterministically without external LLM calls."""
    targets: tuple[tuple[str, MCPServer], ...] = (
        ("crm-postgres-mcp", crm_mcp),
        ("github-slack-mcp", github_slack_mcp),
    )
    reports = [
        await audit_mcp_server(
            name,
            srv,
            max_tool_tokens=max_tool_tokens,
            max_server_tokens=max_server_tokens,
        )
        for name, srv in targets
    ]
    all_findings = [finding for report in reports for finding in report.findings]
    high_count = sum(1 for f in all_findings if f.severity == AuditSeverity.HIGH)
    medium_count = sum(1 for f in all_findings if f.severity == AuditSeverity.MEDIUM)
    return MCPAuditSummary(
        passed=_passes_threshold(all_findings, fail_on),
        fail_on=fail_on,
        total_tools=sum(r.tool_count for r in reports),
        total_estimated_tokens=sum(r.estimated_tokens for r in reports),
        high_findings=high_count,
        medium_findings=medium_count,
        servers=reports,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit project MCP server schemas and poisoning")
    parser.add_argument(
        "--fail-on",
        choices=[AuditSeverity.HIGH.value, AuditSeverity.MEDIUM.value],
        default=AuditSeverity.HIGH.value,
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output only")
    args = parser.parse_args()
    fail_on = AuditSeverity(args.fail_on)
    summary = asyncio.run(audit_project_mcp_servers(fail_on=fail_on))

    if args.json:
        print(json.dumps(summary.model_dump(mode="json"), indent=2))
    else:
        console = Console()
        table = Table(title="MCP Server Conformance, Poisoning & Token-Budget Audit")
        table.add_column("Server")
        table.add_column("Tools", justify="right")
        table.add_column("Est. Tokens", justify="right")
        table.add_column("High", justify="right")
        table.add_column("Medium", justify="right")
        for srv in summary.servers:
            srv_high = sum(1 for f in srv.findings if f.severity == AuditSeverity.HIGH)
            srv_med = sum(1 for f in srv.findings if f.severity == AuditSeverity.MEDIUM)
            table.add_row(
                srv.server_name,
                str(srv.tool_count),
                str(srv.estimated_tokens),
                str(srv_high),
                str(srv_med),
            )
        console.print(table)
        for srv in summary.servers:
            for finding in srv.findings:
                console.print(
                    f"[bold]{finding.severity.upper()}[/bold] "
                    f"({finding.server_name}/{finding.tool_name}) [{finding.check}]: {finding.message}"
                )

    if not summary.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
