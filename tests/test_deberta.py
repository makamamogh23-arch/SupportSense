"""Smoke test of the DeBERTa training code on a tiny random model (CPU, seconds).

Skipped unless the `deberta` extra is installed and the tiny model can be downloaded.
"""

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from supportsense.triage.deberta import DebertaTriager, TrainConfig, train
from supportsense.types import RedactedTicket

TINY = "hf-internal-testing/tiny-random-DebertaV2Model"


def _df(n=48):
    rows = []
    for i in range(n):
        if i % 3 == 0:
            rows.append((f"refund my money now {i}", "REFUND", "negative", 1))
        elif i % 3 == 1:
            rows.append((f"change my shipping address {i}", "SHIPPING", "neutral", 0))
        else:
            rows.append((f"where is my invoice {i}", "INVOICE", "neutral", 0))
    return pd.DataFrame(rows, columns=["text", "category", "sentiment", "escalation"])


def test_train_save_and_reload(tmp_path):
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(TINY)
    except Exception as exc:  # noqa: BLE001 - offline or hub unavailable
        pytest.skip(f"tiny model unavailable: {exc}")
    cfg = TrainConfig(base_model=TINY, epochs=1, batch_size=16, max_length=16)
    result = train(_df(), _df(12), tmp_path / "m", cfg)
    assert len(result["history"]) == 1
    triager = DebertaTriager(tmp_path / "m")
    out = triager.predict(RedactedTicket("t", "please refund my money"))
    assert out.category in {"REFUND", "SHIPPING", "INVOICE"}
    assert out.sentiment in {"negative", "neutral"}
    assert 0.0 <= out.escalation_risk <= 1.0


def test_adaptation_grows_sentiment_head_and_scores(tmp_path):
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(TINY)
    except Exception as exc:  # noqa: BLE001 - offline or hub unavailable
        pytest.skip(f"tiny model unavailable: {exc}")
    from evals.domain_shift_deberta import run, summarize

    cfg = TrainConfig(base_model=TINY, epochs=1, batch_size=16, max_length=16)
    train(_df(), _df(12), tmp_path / "base", cfg)  # base has no "positive" sentiment

    rows = []
    for i in range(150):
        cat = ("REFUND", "SHIPPING", "INVOICE")[i % 3]
        sent, esc = (("positive", 0), ("negative", 1), ("neutral", 0))[i % 3]
        rows.append({"text": f"target ticket {i} about {cat.lower()}", "category": cat, "sentiment": sent, "escalation": esc})
    dom = tmp_path / "toy_domain.jsonl"
    pd.DataFrame(rows).to_json(dom, orient="records", lines=True)

    out = run(tmp_path / "base", _df(), _df(12), tmp_path / "work", sizes=(0, 5), draws=1, repeat=2,
              bitext_sample=20, cfg=cfg, domains=[dom])
    assert [r["n"] for r in out] == [0, 5]
    assert all(0.0 <= r["category_macro_f1"] <= 1.0 for r in out)
    assert not any((tmp_path / "work").glob("*-n5-*"))  # adapted models are cleaned up
    assert len(summarize(out)) == 2
