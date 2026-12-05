"""Shared data types passed between pipeline steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    text: str


@dataclass(frozen=True)
class RedactedTicket:
    ticket_id: str
    text: str
    entities_found: tuple[str, ...] = ()  # entity types only, never the raw values


@dataclass(frozen=True)
class TriageResult:
    category: str
    category_confidence: float
    sentiment: str                 # negative | neutral | positive
    escalation_risk: float         # proxy score in [0, 1], learned from wording


@dataclass(frozen=True)
class Citation:
    doc_id: str
    title: str
    url: str
    score: float


@dataclass(frozen=True)
class DraftAnswer:
    text: str
    citations: tuple[Citation, ...]
    retrieval_score: float         # best retrieved chunk score, used for handoff


class Route(str, Enum):
    AI_ANSWER = "ai_answer"
    HUMAN = "human"


@dataclass(frozen=True)
class Decision:
    ticket_id: str
    route: Route
    reasons: tuple[str, ...]
    triage: TriageResult
    answer: DraftAnswer | None = None
    next_best_action: str | None = None
    extra: dict[str, str] = field(default_factory=dict)
