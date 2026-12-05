"""Hand-checked gold set for sentiment and the escalation-risk proxy.

The gold set doubles as the evaluation set for those two heads, so it is drawn from the
Bitext TEST split only. It is labeled BLIND: the sheet never shows the LLM's labels.

Bitext is mostly neutral (~94% in a pilot) with ~2.5% escalation, so a plain random sample
would hold too few escalation cases to measure anything. The sheet has two strata:
- random:    a plain random sample of the test split
- emotional: rows whose wording suggests emotion (swearing, anger, complaints)
Agreement is reported per stratum, and the emotional stratum is always labeled as enriched.

Usage:
    python -m supportsense.data.gold            # write data/gold/gold_sheet.csv (refuses to overwrite)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from supportsense.data.bitext import load_splits

GOLD_DIR = Path(__file__).resolve().parents[2] / "data" / "gold"
SHEET = GOLD_DIR / "gold_sheet.csv"
STRATA = GOLD_DIR / "gold_strata.csv"  # kept out of the sheet so labeling stays blind to it

EMOTION = re.compile(
    r"\b(?:f+u+c+k\w*|shit\w*|damn\w*|goddamn\w*|bloody|hell|crap\w*|"
    r"angry|furious|upset|annoy\w*|frustrat\w*|unacceptable|terrible|awful|worst|"
    r"not happy|unhappy|disappoint\w*|complain\w*|complaint|reclamation|"
    r"ridiculous|useless|again|still|never)\b",
    re.IGNORECASE,
)


def build_sheet(test: pd.DataFrame, n_random: int = 200, n_emotional: int = 100, seed: int = 11) -> pd.DataFrame:
    rand = test.sample(n=n_random, random_state=seed).assign(stratum="random")
    pool = test[~test["ticket_id"].isin(rand["ticket_id"]) & test["text"].str.contains(EMOTION)]
    emo = pool.sample(n=min(n_emotional, len(pool)), random_state=seed).assign(stratum="emotional")
    sheet = pd.concat([rand, emo]).sample(frac=1, random_state=seed)  # mix strata so labeling is blind to them too
    sheet = sheet[["ticket_id", "stratum", "text"]].reset_index(drop=True)
    sheet["sentiment"] = ""      # negative | neutral | positive
    sheet["escalation"] = ""     # 0 | 1
    sheet["notes"] = ""
    return sheet


def load_gold(path: Path = SHEET) -> pd.DataFrame:
    """Return only rows that have been hand-labeled, with validated values."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    strata = pd.read_csv(path.parent / STRATA.name, dtype=str)
    df = df.merge(strata, on="ticket_id", how="left")
    df["sentiment"] = df["sentiment"].str.strip().str.lower()
    df["escalation"] = df["escalation"].str.strip()
    done = df[(df["sentiment"] != "") & (df["escalation"] != "")].copy()
    bad_s = ~done["sentiment"].isin(["negative", "neutral", "positive"])
    bad_e = ~done["escalation"].isin(["0", "1"])
    if bad_s.any() or bad_e.any():
        rows = done[bad_s | bad_e]["ticket_id"].tolist()
        raise ValueError(f"invalid labels in gold sheet for: {rows[:10]}")
    done["escalation"] = done["escalation"].astype(int)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet (loses hand labels)")
    args = parser.parse_args(argv)
    if SHEET.exists() and not args.force:
        print(f"{SHEET} exists; not overwriting hand labels. Use --force to rebuild.")
        return 1
    sheet = build_sheet(load_splits()["test"])
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    sheet[["ticket_id", "stratum"]].to_csv(STRATA, index=False)
    sheet.drop(columns="stratum").to_csv(SHEET, index=False)
    print(f"wrote {len(sheet)} rows to {SHEET}: {sheet['stratum'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
