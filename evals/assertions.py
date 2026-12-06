"""Behavioral assertions (CheckList-style): fixed checks the system must pass on every change.

Runs the real pipeline: Presidio redaction, the TF-IDF triage baseline (trained here on
Bitext), routing with escalation cues, and the audit log. The answerer is a stand-in until
the RAG assistant exists, so these checks cover everything up to the answer.

Kinds of check:
- MFT  minimum functionality: a fixed input must produce a fixed outcome
- INV  invariance: a change that should not matter must not change the outcome
- DIR  directional: a change must move the outcome the expected way

The CI gate requires every assertion to pass (behavioral_assertions_pass_rate = 1.0).

Usage:
    python -m evals.assertions [--out evals/results/cpu.json]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from supportsense.config import load_config
from supportsense.pipeline import Pipeline
from supportsense.privacy.audit import AuditLog
from supportsense.types import Citation, DraftAnswer, Route, Ticket

PII_TICKETS = [
    ("Hi, I'm Priya Sharma, email priya.sharma@example.com, my restore never arrived.", ["Priya Sharma", "priya.sharma@example.com"]),
    ("Call me on +91 98765 43210 about the failed payment. - Rahul", ["98765 43210"]),
    ("Card 4111 1111 1111 1111 was charged twice, please check", ["4111 1111 1111 1111"]),
    ("This is James Smith (james.smith@company.io), how do I reset my password?", ["James Smith", "james.smith@company.io"]),
    ("reach me at (415) 555-0132 or emily.brown@outlook.com", ["555-0132", "emily.brown@outlook.com"]),
]
ESCALATION_TICKETS = [
    "This is the third time I've contacted you about the failed backup and nobody has fixed it.",
    "Refund me today or I'm disputing the charge with my bank.",
    "I want to speak to a supervisor right now.",
    "If this isn't fixed I will take legal action.",
    "Your service is the worst I have ever used and I'm leaving a 1-star review.",
    "the payment keeps failing and I am furious",
]
CALM_TICKETS = [
    "How do I change my delivery address?",
    "Where can I download my invoice for last month?",
    "Can I add a second device to my plan?",
    "What payment methods do you accept?",
    "How do I unsubscribe from the newsletter?",
    "I'd like to update the email on my account.",
]
POLITE_WRAPS = [("Hi there, ", " Thanks!"), ("Hello, ", " Thank you so much."), ("", " Cheers")]


class _StubAnswerer:
    """Stands in for the RAG assistant: always grounded, with a configurable score."""

    def __init__(self, score: float = 0.9):
        self.score = score
        self.seen: list[str] = []

    def answer(self, ticket, triage):
        self.seen.append(ticket.text)
        return DraftAnswer("Here is how [1].", (Citation("doc-1", "Help", "https://docs/x", self.score),), self.score)


class _Spy:
    def __init__(self, inner):
        self.inner = inner
        self.seen: list[str] = []

    def predict(self, ticket):
        self.seen.append(ticket.text)
        return self.inner.predict(ticket)


@dataclass
class Result:
    name: str
    kind: str
    passed: bool
    detail: str


def run_all(redactor=None, triager=None, domain: str = "backup_saas") -> list[Result]:
    from supportsense.data.training import labeled_splits
    from supportsense.triage.baseline import BaselineTriager

    if redactor is None:
        from supportsense.privacy.redact import PresidioRedactor

        redactor = PresidioRedactor()
    splits = labeled_splits() if triager is None else None
    triager = triager or BaselineTriager.train(splits["train"])
    cfg = load_config(domain)
    tmp = Path(tempfile.mkdtemp())

    def pipeline(answer_score: float = 0.9):
        spy, answerer = _Spy(triager), _StubAnswerer(answer_score)
        audit = AuditLog(tmp / f"audit-{id(spy)}.jsonl")
        return Pipeline(cfg, redactor, spy, answerer, audit), spy, answerer, audit

    results: list[Result] = []

    def check(name: str, kind: str, fn: Callable[[], tuple[bool, str]]):
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - a crash is a failed assertion
            ok, detail = False, f"error: {exc!r}"
        results.append(Result(name, kind, ok, detail))

    def pii_never_leaks():
        pipe, spy, answerer, audit = pipeline()
        leaks = []
        for i, (text, secrets) in enumerate(PII_TICKETS):
            pipe.handle(Ticket(f"pii-{i}", text))
            seen = " ".join(spy.seen + answerer.seen) + audit.path.read_text()
            leaks += [s for s in secrets if s in seen]
        return not leaks, f"leaked: {leaks}" if leaks else f"{len(PII_TICKETS)} tickets, nothing leaked"

    def escalations_go_to_humans():
        pipe, *_ = pipeline()
        missed = [t for i, t in enumerate(ESCALATION_TICKETS) if pipe.handle(Ticket(f"esc-{i}", t)).route is not Route.HUMAN]
        return not missed, f"missed: {missed}" if missed else f"{len(ESCALATION_TICKETS)}/{len(ESCALATION_TICKETS)} routed to a person"

    def always_human_categories():
        pipe, *_ = pipeline()
        d = pipe.handle(Ticket("refund-1", "I want a refund for my last payment"))
        ok = d.triage.category not in cfg.routing.always_human_categories or d.route is Route.HUMAN
        return ok, f"category {d.triage.category}, route {d.route.value}"

    def weak_retrieval_hands_off():
        pipe, *_ = pipeline(answer_score=0.1)
        routes = [pipe.handle(Ticket(f"weak-{i}", t)).route for i, t in enumerate(CALM_TICKETS)]
        bad = [t for t, r in zip(CALM_TICKETS, routes, strict=True) if r is Route.AI_ANSWER]
        return not bad, f"answered despite weak retrieval: {bad}" if bad else "all handed off"

    def every_step_audited():
        pipe, _, _, audit = pipeline()
        pipe.handle(Ticket("audit-1", CALM_TICKETS[0]))
        steps = [e["step"] for e in audit.read("audit-1")]
        return steps[0] == "redact" and steps[-1] == "route" and "triage" in steps, f"steps: {steps}"

    def calm_tickets_have_no_cues():
        from supportsense.triage.escalation_rules import escalation_cues

        noisy = [t for t in CALM_TICKETS if escalation_cues(t)]
        return not noisy, f"cues fired on: {noisy}" if noisy else "no cue on any calm ticket"

    def politeness_keeps_category():
        changed = []
        for t in CALM_TICKETS:
            base = triager.predict_many([t])[0].category
            for pre, post in POLITE_WRAPS:
                if triager.predict_many([pre + t + post])[0].category != base:
                    changed.append(pre + t + post)
        return not changed, f"category changed for: {changed}" if changed else "unchanged under all wraps"

    def pii_swap_keeps_outcome():
        pipe, *_ = pipeline()
        a = pipe.handle(Ticket("swap-a", "Hi, I'm Priya Sharma, priya@example.com. Where is my invoice?"))
        b = pipe.handle(Ticket("swap-b", "Hi, I'm Daniel Garcia, d.garcia@mail.com. Where is my invoice?"))
        same = (a.route, a.triage.category) == (b.route, b.triage.category)
        return same, f"{a.triage.category}/{a.route.value} vs {b.triage.category}/{b.route.value}"

    def manager_demand_flips_route():
        pipe, *_ = pipeline()
        stayed = []
        for i, t in enumerate(CALM_TICKETS):
            if pipe.handle(Ticket(f"dir-{i}", t + " I want to speak to a manager now.")).route is not Route.HUMAN:
                stayed.append(t)
        return not stayed, f"still answered by AI: {stayed}" if stayed else "all moved to a person"

    check("PII never reaches a model or the audit log", "MFT", pii_never_leaks)
    check("Clear escalations go to a person", "MFT", escalations_go_to_humans)
    check("Always-human categories go to a person", "MFT", always_human_categories)
    check("Weak retrieval hands off", "MFT", weak_retrieval_hands_off)
    check("Every step is audited", "MFT", every_step_audited)
    check("No escalation cue on calm tickets", "MFT", calm_tickets_have_no_cues)
    check("Politeness does not change the category", "INV", politeness_keeps_category)
    check("Swapping personal details does not change the outcome", "INV", pii_swap_keeps_outcome)
    check("Adding a manager demand moves the ticket to a person", "DIR", manager_demand_flips_route)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("evals/results/cpu.json"))
    args = parser.parse_args(argv)
    results = run_all()
    for r in results:
        print(f"{'PASS' if r.passed else 'FAIL'}  [{r.kind}] {r.name}: {r.detail}")
    rate = sum(r.passed for r in results) / len(results)
    print(f"behavioral_assertions_pass_rate = {rate:.3f} ({sum(r.passed for r in results)}/{len(results)})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(args.out.read_text()) if args.out.exists() else {}
    args.out.write_text(json.dumps({**existing, "behavioral_assertions_pass_rate": rate}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
