"""CI evaluation gate: compare a results file against evals/thresholds.yaml.

Usage:
    python -m evals.gate --tier cpu --results evals/results/cpu.json

Results file format: {"metric_name": value, ...}. A value of the string "skipped"
(e.g. the free LLM API was down) fails the gate: skipped is never a pass.

Exit codes: 0 pass, 1 a metric failed or was skipped, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

THRESHOLDS = Path(__file__).resolve().parent / "thresholds.yaml"


def check(results: dict[str, object], thresholds: dict[str, dict], tier: str) -> list[str]:
    """Return a list of failure messages; empty means the gate passes."""
    failures: list[str] = []
    for name, spec in thresholds.items():
        if spec.get("tier") != tier:
            continue
        minimum = spec.get("min")
        if name not in results:
            if minimum is not None:
                failures.append(f"{name}: missing from results (threshold {minimum})")
            continue
        value = results[name]
        if value == "skipped":
            failures.append(f"{name}: skipped, re-run before merge")
            continue
        if minimum is None:
            print(f"  {name} = {value} (no threshold set yet)")
            continue
        if not isinstance(value, (int, float)):
            failures.append(f"{name}: non-numeric value {value!r}")
        elif value < minimum:
            failures.append(f"{name}: {value:.4f} < {minimum}")
        else:
            print(f"  {name} = {value:.4f} >= {minimum} ok")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=["cpu", "llm"], required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    args = parser.parse_args(argv)

    if not args.results.exists():
        print(f"results file not found: {args.results}", file=sys.stderr)
        return 2
    results = json.loads(args.results.read_text())
    thresholds = yaml.safe_load(args.thresholds.read_text())["metrics"]

    print(f"Eval gate ({args.tier}):")
    failures = check(results, thresholds, args.tier)
    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
