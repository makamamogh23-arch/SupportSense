"""Domain shift and recovery: how much the baseline loses on a new product, and how much
a few labeled tickets from that product win back.

For each synthetic held-out domain:
- a fixed adaptation pool (100 tickets, balanced by category) is set aside; the rest is
  the evaluation set, identical for every run
- the baseline is retrained on Bitext train + N pool tickets, N in {0, 25, 50, 100},
  with 5 random draws per N (N=0 needs one run), and target rows weighted 1x and 10x
- scored on the evaluation set: category macro-F1, sentiment macro-F1, escalation recall

Synthetic labels are the generation targets (see data/synthetic); results are only as
good as those labels, which a human spot-read checks.

Usage:
    python -m evals.domain_shift [--draws 5] [--out evals/results/domain_shift.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evals.triage_eval import SYNTHETIC_DIR, score
from supportsense.data.training import labeled_splits
from supportsense.triage.baseline import BaselineTriager

POOL_SIZE = 100
SIZES = (0, 25, 50, 100)
WEIGHTS = (1.0, 10.0)
COLS = ["text", "category", "sentiment", "escalation"]


def split_pool(dom: pd.DataFrame, pool_size: int = POOL_SIZE, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Balanced-by-category adaptation pool and the remaining evaluation set."""
    per_cat = max(1, pool_size // dom["category"].nunique())
    pool = dom.groupby("category", group_keys=False).sample(n=per_cat, random_state=seed)
    extra = pool_size - len(pool)
    if extra > 0:
        rest = dom.drop(pool.index)
        pool = pd.concat([pool, rest.sample(n=extra, random_state=seed)])
    return pool, dom.drop(pool.index)


def run_domain(train: pd.DataFrame, dom: pd.DataFrame, draws: int = 5) -> list[dict]:
    pool, eval_df = split_pool(dom)
    rows = []
    for n in SIZES:
        for weight in (WEIGHTS if n else (1.0,)):
            for draw in range(draws if n else 1):
                add = pool.sample(n=n, random_state=draw)[COLS] if n else pool.iloc[:0][COLS]
                data = pd.concat([train[COLS], add], ignore_index=True)
                w = np.r_[np.ones(len(train)), np.full(len(add), weight)]
                triager = BaselineTriager.train(data, sample_weight=w)
                s = score(eval_df[["category", "sentiment", "escalation"]], triager.predict_many(eval_df["text"].tolist()))
                rows.append({"n": n, "weight": weight, "draw": draw, **s})
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = ["category_macro_f1", "sentiment_macro_f1", "escalation_proxy_recall"]
    g = df.groupby(["n", "weight"])[metrics]
    out = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    return out.reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("evals/results/domain_shift.json"))
    args = parser.parse_args(argv)

    train = labeled_splits()["train"]
    results = {}
    for path in sorted(SYNTHETIC_DIR.glob("*.jsonl")):
        dom = pd.read_json(path, lines=True)
        rows = run_domain(train, dom, args.draws)
        results[path.stem] = rows
        print(f"\n== {path.stem} (eval on {len(dom) - POOL_SIZE} tickets)")
        print(summarize(rows).to_string(index=False))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
