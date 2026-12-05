import re

from evals.pii_recall import make_cases, score
from supportsense.types import RedactedTicket


def test_cases_are_deterministic():
    a = [t.text for t, _ in make_cases(30, seed=1)]
    b = [t.text for t, _ in make_cases(30, seed=1)]
    assert a == b


def test_every_planted_value_is_in_its_ticket():
    for ticket, planted in make_cases(100, seed=3):
        assert planted
        for p in planted:
            assert p.value in ticket.text


class EmailOnlyRedactor:
    def redact(self, ticket):
        return RedactedTicket(ticket.ticket_id, re.sub(r"\S+@\S+", "<EMAIL_ADDRESS>", ticket.text))


def test_score_counts_leaks_per_entity():
    results = score(EmailOnlyRedactor(), make_cases(100, seed=3))
    assert results["pii_recall_email_address"] == 1.0
    assert results["pii_recall_person"] == 0.0
    assert 0.0 < results["pii_recall"] < 1.0
