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
