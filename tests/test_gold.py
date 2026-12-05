import pandas as pd
import pytest

pytest.importorskip("sklearn")

from supportsense.data.gold import build_sheet, load_gold


def _test_split():
    texts = [f"plain question {i}" for i in range(300)] + [f"this damn thing broke {i}" for i in range(300)]
    return pd.DataFrame({"ticket_id": [f"t{i}" for i in range(600)], "text": texts, "category": "ORDER"})


def test_sheet_has_both_strata_and_no_overlap():
    sheet = build_sheet(_test_split())
    assert sheet["stratum"].value_counts().to_dict() == {"random": 200, "emotional": 100}
    assert sheet["ticket_id"].is_unique
    assert (sheet[sheet.stratum == "emotional"]["text"].str.contains("damn")).all()


def test_load_gold_keeps_labeled_rows_and_validates(tmp_path):
    pd.DataFrame({"ticket_id": ["a", "b", "c"], "stratum": ["random"] * 3}).to_csv(tmp_path / "gold_strata.csv", index=False)
    sheet = pd.DataFrame({
        "ticket_id": ["a", "b", "c"], "text": ["x", "y", "z"],
        "sentiment": ["Negative ", "", "neutral"], "escalation": ["1", "", "0"], "notes": ["", "", ""],
    })
    sheet.to_csv(tmp_path / "gold_sheet.csv", index=False)
    gold = load_gold(tmp_path / "gold_sheet.csv")
    assert gold["ticket_id"].tolist() == ["a", "c"]
    assert gold["sentiment"].tolist() == ["negative", "neutral"]
    assert gold["stratum"].tolist() == ["random", "random"]

    sheet.loc[2, "escalation"] = "yes"
    sheet.to_csv(tmp_path / "gold_sheet.csv", index=False)
    with pytest.raises(ValueError, match="c"):
        load_gold(tmp_path / "gold_sheet.csv")
