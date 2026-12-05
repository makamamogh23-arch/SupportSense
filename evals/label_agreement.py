"""Agreement between LLM labels and the hand-checked gold set.

Reports accuracy and Cohen's kappa for sentiment and escalation, per stratum, and lists
every disagreement so the labeling prompt can be fixed before the full run.

Usage:
    python -m evals.label_agreement
"""

from __future__ import annotations

import pandas as pd

from supportsense.data.gold import load_gold
from supportsense.data.label_llm import load_labels


def agreement(gold: pd.DataFrame, llm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.metrics import cohen_kappa_score

    df = gold.merge(llm[["ticket_id", "sentiment", "escalation"]], on="ticket_id", suffixes=("_gold", "_llm"))
    rows = []
    for stratum, part in [("all", df), *df.groupby("stratum")]:
        for field in ("sentiment", "escalation"):
            g, m = part[f"{field}_gold"], part[f"{field}_llm"]
            kappa = cohen_kappa_score(g, m) if g.nunique() > 1 or m.nunique() > 1 else float("nan")
            rows.append({
                "stratum": stratum, "field": field, "n": len(part),
                "accuracy": (g == m).mean(), "kappa": kappa,
                "gold_pos_or_neg": int((g == 1).sum() if field == "escalation" else (g == "negative").sum()),
            })
    disagreements = df[(df["sentiment_gold"] != df["sentiment_llm"]) | (df["escalation_gold"] != df["escalation_llm"])]
    return pd.DataFrame(rows), disagreements


def main() -> int:
    gold = load_gold()
    llm = load_labels()
    missing = set(gold["ticket_id"]) - set(llm["ticket_id"])
    if missing:
        print(f"{len(missing)} gold rows have no LLM label yet; run: python -m supportsense.data.label_llm --gold")
    table, dis = agreement(gold, llm)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n{len(dis)} disagreements:")
    cols = ["stratum", "text", "sentiment_gold", "sentiment_llm", "escalation_gold", "escalation_llm", "notes"]
    print(dis[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
