import pandas as pd
import pytest

pytest.importorskip("sklearn")

from supportsense.triage.baseline import (
    FAILSAFE_ESCALATION,
    FAILSAFE_SENTIMENT,
    BaselineTriager,
)
from supportsense.types import RedactedTicket

ROWS = [
    ("I want a refund for my order", "REFUND", "negative", 1),
    ("refund my money now", "REFUND", "negative", 1),
    ("where is my refund", "REFUND", "neutral", 0),
    ("how do I get my money back", "REFUND", "neutral", 0),
    ("change my shipping address", "SHIPPING", "neutral", 0),
    ("update the delivery address please", "SHIPPING", "neutral", 0),
    ("set up a new shipping address", "SHIPPING", "positive", 0),
    ("my shipping address is wrong, this is ridiculous", "SHIPPING", "negative", 1),
] * 3


def _df(with_labels: bool) -> pd.DataFrame:
    df = pd.DataFrame(ROWS, columns=["text", "category", "sentiment", "escalation"])
    return df if with_labels else df[["text", "category"]]


def test_category_only_model_fails_safe():
    triager = BaselineTriager.train(_df(with_labels=False))
    out = triager.predict(RedactedTicket("t", "I need a refund"))
    assert out.category == "REFUND"
    assert out.sentiment == FAILSAFE_SENTIMENT
    assert out.escalation_risk == FAILSAFE_ESCALATION  # routes to a human


def test_all_heads_trained_when_labels_present():
    triager = BaselineTriager.train(_df(with_labels=True))
    assert set(triager.heads) == {"category", "sentiment", "escalation"}
    out = triager.predict(RedactedTicket("t", "change my shipping address"))
    assert out.category == "SHIPPING"
    assert 0.0 <= out.escalation_risk <= 1.0


def test_save_and_load_roundtrip(tmp_path):
    triager = BaselineTriager.train(_df(with_labels=False))
    triager.save(tmp_path / "m.joblib")
    loaded = BaselineTriager.load(tmp_path / "m.joblib")
    text = "where is my refund"
    assert loaded.predict(RedactedTicket("t", text)) == triager.predict(RedactedTicket("t", text))
