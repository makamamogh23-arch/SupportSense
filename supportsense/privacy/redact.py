"""PII redaction with Microsoft Presidio. Runs before triage, retrieval or any LLM call."""

from __future__ import annotations

from typing import Protocol

from supportsense.types import RedactedTicket, Ticket

# Entities the brief requires: names, emails, phone numbers, card numbers.
DEFAULT_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
)


class Redactor(Protocol):
    def redact(self, ticket: Ticket) -> RedactedTicket: ...


class PresidioRedactor:
    """Replaces each PII span with a typed placeholder such as <EMAIL_ADDRESS>.

    Needs the `privacy` extra and a spaCy model:
        uv sync --extra privacy
        uv run python -m spacy download en_core_web_lg
    """

    def __init__(
        self,
        entities: tuple[str, ...] = DEFAULT_ENTITIES,
        score_threshold: float = 0.35,
        language: str = "en",
    ) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "PresidioRedactor needs the privacy extra: uv sync --extra privacy"
            ) from exc

        self._analyzer = AnalyzerEngine()
        self._anonymizer = AnonymizerEngine()
        self._entities = list(entities)
        self._threshold = score_threshold
        self._language = language

    def redact(self, ticket: Ticket) -> RedactedTicket:
        findings = self._analyzer.analyze(
            text=ticket.text,
            entities=self._entities,
            language=self._language,
            score_threshold=self._threshold,
        )
        result = self._anonymizer.anonymize(text=ticket.text, analyzer_results=findings)
        return RedactedTicket(
            ticket_id=ticket.ticket_id,
            text=result.text,
            entities_found=tuple(sorted({f.entity_type for f in findings})),
        )
