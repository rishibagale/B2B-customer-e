"""Anti-test-tampering diff guard blocking edits to protected tests, eval sets, and lint gates."""

import argparse
import re
import subprocess
import sys

PROTECTED_EXACT = frozenset({"pyproject.toml", "evals/dataset.jsonl"})
PROTECTED_PREFIXES = ("tests/",)
_THRESHOLD_RE = re.compile(r"--fail-below\s+[0-9.]+")


def validate_changed_paths(changed_paths: list[str], diff_text: str = "") -> list[str]:
    """Return violations when a repair diff alters tests, eval datasets, lint config, or gates."""
    violations: list[str] = []
    for raw_path in changed_paths:
        path = raw_path.strip().replace("\\", "/")
        if not path:
            continue
        if path in PROTECTED_EXACT or any(path.startswith(prefix) for prefix in PROTECTED_PREFIXES):
            violations.append(f"Protected verification artifact modified: {path}")
        if path == ".github/workflows/deploy.yml" and diff_text and _THRESHOLD_RE.search(diff_text):
            violations.append("CI workflow eval threshold (--fail-below) modified.")
    return violations


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify repair patches do not alter tests or eval gates")
    parser.add_argument("--base", default="HEAD~1", help="Git diff base ref (default HEAD~1)")
    args = parser.parse_args()

    names_proc = subprocess.run(
        ["git", "diff", "--name-only", args.base],
        capture_output=True,
        text=True,
        check=False,
    )
    if names_proc.returncode != 0:
        sys.stderr.write(names_proc.stderr)
        sys.exit(names_proc.returncode)

    diff_proc = subprocess.run(
        ["git", "diff", args.base, "--", ".github/workflows/deploy.yml"],
        capture_output=True,
        text=True,
        check=False,
    )
    changed = [line for line in names_proc.stdout.splitlines() if line.strip()]
    violations = validate_changed_paths(changed, diff_proc.stdout)
    if violations:
        for item in violations:
            print(f"POLICY VIOLATION: {item}", file=sys.stderr)
        sys.exit(1)
    print(f"Diff guard passed cleanly ({len(changed)} modified file(s) allowed).")


if __name__ == "__main__":
    main()
