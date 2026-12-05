import re

import pytest

from supportsense.config import load_config
from supportsense.pipeline import Pipeline
from supportsense.privacy.audit import AuditLog
from supportsense.types import Citation, DraftAnswer, RedactedTicket, Route, Ticket, TriageResult

RAW_EMAIL = "jane.doe@example.com"


class FakeRedactor:
    def redact(self, ticket):
        text = re.sub(r"\S+@\S+", "<EMAIL_ADDRESS>", ticket.text)
        found = ("EMAIL_ADDRESS",) if text != ticket.text else ()
        return RedactedTicket(ticket.ticket_id, text, found)


class FakeTriager:
    def __init__(self, result):
        self.result = result
        self.seen = []

    def predict(self, ticket):
        self.seen.append(ticket.text)
        return self.result


class FakeAnswerer:
    def __init__(self, score=0.9, citations=True):
        self.score = score
        self.citations = citations
        self.seen = []

    def answer(self, ticket, triage):
        self.seen.append(ticket.text)
        cites = (Citation("doc-1", "Reset password", "https://docs/x", self.score),) if self.citations else ()
        return DraftAnswer("Try resetting it [1].", cites, self.score)


class FakePolicy:
    def choose(self, ticket, triage, actions):
        return actions[0]


def make(tmp_path, triage, answerer=None, domain="backup_saas"):
    answerer = answerer or FakeAnswerer()
    triager = FakeTriager(triage)
    audit = AuditLog(tmp_path / "audit.jsonl")
    pipe = Pipeline(load_config(domain), FakeRedactor(), triager, answerer, audit, FakePolicy())
    return pipe, triager, answerer, audit


CALM = TriageResult("ACCOUNT", 0.9, "neutral", 0.1)


def test_confident_low_risk_ticket_gets_ai_answer(tmp_path):
    pipe, *_ = make(tmp_path, CALM)
    decision = pipe.handle(Ticket("t1", "How do I reset my password?"))
    assert decision.route is Route.AI_ANSWER
    assert decision.answer is not None and decision.answer.citations
    assert decision.next_best_action == "send_guide_link"


@pytest.mark.parametrize(
    "triage, reason",
    [
        (TriageResult("ACCOUNT", 0.9, "negative", 0.95), "escalation_proxy"),
        (TriageResult("REFUND", 0.9, "neutral", 0.1), "always handled by a human"),
        (TriageResult("ACCOUNT", 0.3, "neutral", 0.1), "triage confidence"),
    ],
)
def test_triage_gate_hands_off_without_retrieval(tmp_path, triage, reason):
    pipe, _, answerer, _ = make(tmp_path, triage)
    decision = pipe.handle(Ticket("t2", "text"))
    assert decision.route is Route.HUMAN
    assert any(reason in r for r in decision.reasons)
    assert answerer.seen == []  # never retrieved


def test_weak_retrieval_hands_off_and_drops_answer(tmp_path):
    pipe, *_ = make(tmp_path, CALM, FakeAnswerer(score=0.2))
    decision = pipe.handle(Ticket("t3", "obscure question"))
    assert decision.route is Route.HUMAN
    assert decision.answer is None


def test_no_citations_hands_off(tmp_path):
    pipe, *_ = make(tmp_path, CALM, FakeAnswerer(citations=False))
    assert pipe.handle(Ticket("t4", "q")).route is Route.HUMAN


def test_payments_domain_is_stricter(tmp_path):
    # 0.65 escalation passes backup_saas (0.7) but not payments_app (0.6).
    triage = TriageResult("ORDER", 0.9, "negative", 0.65)
    assert make(tmp_path, triage, domain="backup_saas")[0].handle(Ticket("a", "x")).route is Route.AI_ANSWER
    assert make(tmp_path, triage, domain="payments_app")[0].handle(Ticket("b", "x")).route is Route.HUMAN


def test_models_and_audit_never_see_raw_pii(tmp_path):
    pipe, triager, answerer, audit = make(tmp_path, CALM)
    pipe.handle(Ticket("t5", f"I am locked out, email me at {RAW_EMAIL}"))
    assert all(RAW_EMAIL not in t for t in triager.seen + answerer.seen)
    assert RAW_EMAIL not in audit.path.read_text()


def test_every_step_is_audited(tmp_path):
    pipe, *_, audit = make(tmp_path, CALM)
    pipe.handle(Ticket("t6", "help"))
    steps = [e["step"] for e in audit.read("t6")]
    assert steps == ["redact", "triage", "next_best_action", "retrieve", "route"]
