import pandas as pd
import pytest

pytest.importorskip("sklearn")

from supportsense.config import load_config
from supportsense.data.bitext import normalize_slots, prepare


def test_slots_become_presidio_style_tokens():
    assert normalize_slots("cancel order {{Order Number}}") == "cancel order <ORDER_NUMBER>"
    assert normalize_slots("I am {{Person Name}}") == "I am <PERSON>"
    assert normalize_slots("refund {{Currency Symbol}}{{Refund Amount}}") == (
        "refund <CURRENCY_SYMBOL><REFUND_AMOUNT>"
    )


def _fake_raw(per_intent=20):
    cats = load_config("retail_bitext").categories
    rows = []
    for c in cats:
        for intent in (f"{c.lower()}_a", f"{c.lower()}_b"):
            for i in range(per_intent):
                rows.append({"instruction": f"{intent} text {i}", "category": c, "intent": intent, "flags": "B"})
    return pd.DataFrame(rows)


def test_splits_are_disjoint_and_deduped():
    raw = _fake_raw()
    raw = pd.concat([raw, raw.head(50)])  # plant exact duplicates
    splits = prepare(raw)
    texts = [set(s["text"]) for s in splits.values()]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
    assert sum(len(s) for s in splits.values()) == len(raw) - 50


def test_category_mismatch_with_config_is_rejected():
    raw = _fake_raw()
    raw.loc[0, "category"] = "NEWSLETTER"
    with pytest.raises(ValueError, match="NEWSLETTER"):
        prepare(raw)
