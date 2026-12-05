"""Real Presidio test. Needs: uv sync --extra privacy && python -m spacy download en_core_web_lg"""

import pytest

from supportsense.types import Ticket

pytestmark = pytest.mark.presidio
pytest.importorskip("presidio_analyzer")
pytest.importorskip("en_core_web_lg")


@pytest.fixture(scope="module")
def redactor():
    from supportsense.privacy.redact import PresidioRedactor

    return PresidioRedactor()


def test_planted_pii_is_removed(redactor):
    text = (
        "Hi, I'm Priya Sharma. Email priya.sharma@example.com or call +1 415 555 0132. "
        "Card 4111 1111 1111 1111 was charged twice."
    )
    out = redactor.redact(Ticket("p1", text))
    for value in ("Priya Sharma", "priya.sharma@example.com", "555 0132", "4111 1111 1111 1111"):
        assert value not in out.text
    assert {"EMAIL_ADDRESS", "CREDIT_CARD"} <= set(out.entities_found)


@pytest.mark.parametrize(
    "text, leaked",
    [
        ("call 98765 43210 pls", "98765 43210"),
        ("my no is +91-98765-43210", "98765-43210"),
        ("reach me at +1 155 166 7788", "155 166 7788"),  # not a valid number, still PII
    ],
)
def test_phone_shaped_numbers_are_redacted(redactor, text, leaked):
    assert leaked not in redactor.redact(Ticket("p", text)).text


@pytest.mark.parametrize(
    "text",
    [
        "Invoice INV-20261205-0042 is wrong",
        "ref 2026/12/05-778812",
        "Order 1234567 arrived on 2026-12-05, total 4599 rupees",
    ],
)
def test_ids_and_dates_are_not_redacted(redactor, text):
    assert redactor.redact(Ticket("p", text)).text == text
