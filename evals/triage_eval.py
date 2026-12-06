"""Evaluate a triage model in-domain, on the hand-labeled gold set, and across domains.

Reports (written to the results JSON the CI gate reads):
- triage_category_macro_f1_bitext            Bitext val/test, sanity check only (near ceiling)
- sentiment_macro_f1, escalation_proxy_recall  vs the HAND labels in data/gold (Bitext test rows)
- escalation_proxy_precision                 same set, reported, not gated
- triage_category_macro_f1_<domain>, sentiment_macro_f1_<domain>, escalation_proxy_recall_<domain>
                                             on each synthetic held-out domain, if its set exists

The baseline is trained here on Bitext train (Claude Haiku labels for sentiment and
escalation). DeBERTa is trained on Kaggle and only evaluated here (--triager deberta).

Usage:
    python -m evals.triage_eval [--split val] [--triager baseline|deberta] [--model-dir models/deberta-triage]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from supportsense.data.training import LABELS_FILE, labeled_splits

SYNTHETIC_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic"
THRESHOLD = 0.5


def score(df: pd.DataFrame, preds: list, suffix: str = "", texts: list[str] | None = None) -> dict[str, float]:
    """Category / sentiment macro-F1 and escalation recall + precision for one labeled frame.

    With `texts`, also scores what the router does: a ticket goes to a person when the model
    flags it OR a rule-based escalation cue fires (escalation_routed_*)."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    out = {}
    if "category" in df:
        out[f"category_macro_f1{suffix}"] = f1_score(df["category"], [p.category for p in preds], average="macro")
    if "sentiment" in df:
        labels = sorted(df["sentiment"].unique())
        out[f"sentiment_macro_f1{suffix}"] = f1_score(
            df["sentiment"], [p.sentiment for p in preds], labels=labels, average="macro", zero_division=0
        )
    if "escalation" in df:
        flagged = [int(p.escalation_risk >= THRESHOLD) for p in preds]
        out[f"escalation_proxy_recall{suffix}"] = recall_score(df["escalation"], flagged, zero_division=0)
        out[f"escalation_proxy_precision{suffix}"] = precision_score(df["escalation"], flagged, zero_division=0)
        if texts is not None:
            from supportsense.triage.escalation_rules import escalation_cues

            routed = [int(f or bool(escalation_cues(t))) for f, t in zip(flagged, texts, strict=True)]
            out[f"escalation_routed_recall{suffix}"] = recall_score(df["escalation"], routed, zero_division=0)
            out[f"escalation_routed_precision{suffix}"] = precision_score(df["escalation"], routed, zero_division=0)
    return out


def evaluate(triager, splits: dict[str, pd.DataFrame], split: str, gold: pd.DataFrame | None) -> dict[str, float]:
    results = {}
    eval_df = splits[split]
    s = score(eval_df[["category"]], triager.predict_many(eval_df["text"].tolist()))
    results["triage_category_macro_f1_bitext"] = s["category_macro_f1"]

    if gold is not None and len(gold):
        results.update(score(gold[["sentiment", "escalation"]], triager.predict_many(gold["text"].tolist()),
                             texts=gold["text"].tolist()))
        results["gold_n"] = len(gold)
        results["gold_escalation_n"] = int(gold["escalation"].sum())

    for path in sorted(SYNTHETIC_DIR.glob("*.jsonl")):
        dom = pd.read_json(path, lines=True)
        s = score(dom[["category", "sentiment", "escalation"]], triager.predict_many(dom["text"].tolist()),
                  f"_{path.stem}", texts=dom["text"].tolist())
        results[f"triage_category_macro_f1_{path.stem}"] = s.pop(f"category_macro_f1_{path.stem}")
        results.update(s)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--triager", choices=["baseline", "deberta"], default="baseline")
    parser.add_argument("--model-dir", type=Path, default=Path("models/deberta-triage"))
    parser.add_argument("--out", type=Path, default=Path("evals/results/cpu.json"))
    parser.add_argument("--save", type=Path, default=None, help="save the trained baseline")
    args = parser.parse_args(argv)

    if not LABELS_FILE.exists():
        raise SystemExit(f"labels file missing: {LABELS_FILE}")
    splits = labeled_splits()

    from supportsense.data.gold import load_gold

    gold = load_gold()
    if args.triager == "baseline":
        from supportsense.triage.baseline import BaselineTriager

        triager = BaselineTriager.train(splits["train"])
        if args.save:
            triager.save(args.save)
    else:
        from supportsense.triage.deberta import DebertaTriager

        triager = DebertaTriager(args.model_dir)

    results = evaluate(triager, splits, args.split, gold)
    for k, v in results.items():
        print(f"{k:45s} {v:.4f}" if isinstance(v, float) else f"{k:45s} {v}")

    if args.triager == "baseline":  # the CI gate tracks the baseline
        args.out.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(args.out.read_text()) if args.out.exists() else {}
        args.out.write_text(json.dumps({**existing, **results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
