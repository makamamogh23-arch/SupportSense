"""ticket -> redact -> triage -> route -> answer or human, with an audit event at every step."""

from __future__ import annotations

from typing import Protocol

from supportsense.config import DomainConfig
from supportsense.privacy.audit import AuditLog
from supportsense.privacy.redact import Redactor
from supportsense.routing import route_after_retrieval, route_after_triage
from supportsense.types import (
    Decision,
    DraftAnswer,
    RedactedTicket,
    Route,
    Ticket,
    TriageResult,
)


class Triager(Protocol):
    def predict(self, ticket: RedactedTicket) -> TriageResult: ...


class Answerer(Protocol):
    def answer(self, ticket: RedactedTicket, triage: TriageResult) -> DraftAnswer: ...


class ActionPolicy(Protocol):
    def choose(self, ticket: RedactedTicket, triage: TriageResult, actions: tuple[str, ...]) -> str: ...


class Pipeline:
    def __init__(
        self,
        config: DomainConfig,
        redactor: Redactor,
        triager: Triager,
        answerer: Answerer,
        audit: AuditLog,
        action_policy: ActionPolicy | None = None,
    ) -> None:
        self.config = config
        self.redactor = redactor
        self.triager = triager
        self.answerer = answerer
        self.audit = audit
        self.action_policy = action_policy

    def handle(self, ticket: Ticket) -> Decision:
        rules = self.config.routing

        # 1. Redact first. Nothing below this line sees raw text.
        redacted = self.redactor.redact(ticket)
        self.audit.record(
            ticket.ticket_id, "redact", domain=self.config.name, entities=redacted.entities_found
        )

        # 2. Triage.
        triage = self.triager.predict(redacted)
        self.audit.record(
            ticket.ticket_id,
            "triage",
            category=triage.category,
            category_confidence=triage.category_confidence,
            sentiment=triage.sentiment,
            escalation_proxy=triage.escalation_risk,
        )

        # 3. Next-best-action runs alongside, whatever the route.
        nba = None
        if self.action_policy is not None and self.config.actions:
            nba = self.action_policy.choose(redacted, triage, self.config.actions)
            self.audit.record(ticket.ticket_id, "next_best_action", action=nba)

        # 4. First gate: may the AI answer at all?
        route, reasons = route_after_triage(triage, rules, redacted.text)
        if route is Route.HUMAN:
            return self._finish(ticket.ticket_id, route, reasons, triage, None, nba)

        # 5. Retrieve and draft, then the second gate on retrieval confidence.
        answer = self.answerer.answer(redacted, triage)
        self.audit.record(
            ticket.ticket_id,
            "retrieve",
            retrieval_score=answer.retrieval_score,
            citations=[c.doc_id for c in answer.citations],
        )
        route, reasons = route_after_retrieval(answer, rules)
        return self._finish(
            ticket.ticket_id, route, reasons, triage, answer if route is Route.AI_ANSWER else None, nba
        )

    def _finish(
        self,
        ticket_id: str,
        route: Route,
        reasons: list[str],
        triage: TriageResult,
        answer: DraftAnswer | None,
        nba: str | None,
    ) -> Decision:
        self.audit.record(ticket_id, "route", route=route.value, reasons=reasons)
        return Decision(
            ticket_id=ticket_id,
            route=route,
            reasons=tuple(reasons),
            triage=triage,
            answer=answer,
            next_best_action=nba,
        )
