"""Handoff rules: decide whether the AI may answer or a person must.

Pure functions, driven only by the domain config, so thresholds can be tuned
per product and tested without any model.
"""

from __future__ import annotations

from supportsense.config import RoutingRules
from supportsense.triage.escalation_rules import escalation_cues
from supportsense.types import DraftAnswer, Route, TriageResult


def route_after_triage(
    triage: TriageResult, rules: RoutingRules, text: str | None = None
) -> tuple[Route, list[str]]:
    """First gate, before retrieval. Returns the route and the reasons for it.

    `text` (the redacted ticket) enables the rule-based escalation cues, a safety net for
    escalations the model misses; any cue routes to a human.
    """
    reasons: list[str] = []
    if text is not None and rules.escalation_cues:
        for cue in escalation_cues(text):
            reasons.append(f"escalation cue {cue.cue}: '{cue.text}'")
    if triage.escalation_risk >= rules.escalation_threshold:
        reasons.append(
            f"escalation_proxy {triage.escalation_risk:.2f} >= {rules.escalation_threshold:.2f}"
        )
    if triage.category in rules.always_human_categories:
        reasons.append(f"category {triage.category} is always handled by a human")
    if triage.category_confidence < rules.min_triage_confidence:
        reasons.append(
            f"triage confidence {triage.category_confidence:.2f} < "
            f"{rules.min_triage_confidence:.2f}"
        )
    return (Route.HUMAN, reasons) if reasons else (Route.AI_ANSWER, ["passed triage gate"])


def route_after_retrieval(answer: DraftAnswer, rules: RoutingRules) -> tuple[Route, list[str]]:
    """Second gate, after retrieval: no grounded answer means no AI answer."""
    if not answer.citations:
        return Route.HUMAN, ["no citations retrieved"]
    if answer.retrieval_score < rules.min_retrieval_score:
        return Route.HUMAN, [
            f"retrieval score {answer.retrieval_score:.2f} < {rules.min_retrieval_score:.2f}"
        ]
    return Route.AI_ANSWER, ["passed retrieval gate"]
