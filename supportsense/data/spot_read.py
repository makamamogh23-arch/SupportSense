"""Blind human spot-read of the synthetic test sets.

A person labels 100 synthetic tickets (50 per domain) without seeing the intended labels.
Agreement between their labels and the generation targets is the label-noise estimate
reported next to every cross-domain number.

Usage:
    python -m supportsense.data.spot_read --build   # write the blank sheet (refuses to overwrite)
    python -m supportsense.data.spot_read           # score a filled sheet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SYN_DIR = ROOT / "data" / "synthetic"
SHEET = SYN_DIR / "spot_read" / "spot_read_sheet.csv"
DOMAINS = ("backup_saas", "payments_app")

# Per domain: how many tickets of each intended (sentiment, escalation) profile to draw.
# Escalations are over-sampled (14 of 50 vs ~10% of the set) so there are enough to check.
DRAW = {("neutral", 0): 20, ("negative", 0): 13, ("negative", 1): 14, ("positive", 0): 3}


def build(seed: int = 5) -> pd.DataFrame:
    parts = []
    for dom in DOMAINS:
        df = pd.read_json(SYN_DIR / f"{dom}.jsonl", lines=True)
        for (sent, esc), n in DRAW.items():
            pool = df[(df.sentiment == sent) & (df.escalation == esc)]
            parts.append(pool.sample(n=n, random_state=seed).assign(domain=dom))
    sheet = pd.concat(parts).sample(frac=1, random_state=seed)[["ticket_id", "domain", "text"]]
    sheet["category"] = ""
    sheet["sentiment"] = ""
    sheet["escalation"] = ""
    sheet["notes"] = ""
    return sheet.reset_index(drop=True)


def score(sheet: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agreement of filled rows with the intended labels, per domain and field."""
    filled = sheet[(sheet.category.str.strip() != "") & (sheet.sentiment.str.strip() != "")
                   & (sheet.escalation.astype(str).str.strip() != "")].copy()
    filled["category"] = filled.category.str.strip().str.upper()
    filled["sentiment"] = filled.sentiment.str.strip().str.lower()
    filled["escalation"] = filled.escalation.astype(str).str.strip().astype(int)
    truth = pd.concat(pd.read_json(SYN_DIR / f"{d}.jsonl", lines=True) for d in DOMAINS)
    m = filled.merge(truth[["ticket_id", "category", "sentiment", "escalation"]], on="ticket_id",
                     suffixes=("_human", "_intended"))
    # A human may list two categories ("FEEDBACK & PAYMENT") for a mixed ticket: strict
    # agreement needs an exact match, lenient agreement needs the intended one among them.
    m["category_lenient"] = [
        c in [x.strip() for x in h.split("&")] for h, c in zip(m["category_human"], m["category_intended"], strict=True)
    ]
    rows = []
    for dom, part in [("all", m), *m.groupby("domain")]:
        r = {"domain": dom, "n": len(part)}
        for f in ("category", "sentiment", "escalation"):
            r[f"{f}_agree"] = round((part[f + "_human"] == part[f + "_intended"]).mean(), 3)
        r["category_agree_lenient"] = round(part["category_lenient"].mean(), 3)
        r["unclear"] = int((part["category_human"] == "UNCLEAR").sum())
        rows.append(r)
    fields = ("category", "sentiment", "escalation")
    off = m[~(m[[f + "_human" for f in fields]].values == m[[f + "_intended" for f in fields]].values).all(axis=1)]
    return pd.DataFrame(rows), off


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args(argv)
    if args.build:
        if SHEET.exists():
            print(f"{SHEET} exists; not overwriting.")
            return 1
        SHEET.parent.mkdir(parents=True, exist_ok=True)
        build().to_csv(SHEET, index=False)
        print(f"wrote {SHEET}")
        return 0
    table, off = score(pd.read_csv(SHEET, dtype=str, keep_default_na=False))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    print(table.to_string(index=False))
    cols = ["domain", "text", "category_human", "category_intended", "sentiment_human",
            "sentiment_intended", "escalation_human", "escalation_intended", "notes"]
    print(f"\n{len(off)} tickets with any disagreement:")
    print(off[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
