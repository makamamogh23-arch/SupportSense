"""Train the TF-IDF baseline on Bitext train and report category macro-F1.

In-domain Bitext F1 is a sanity check only (templated data sits near the ceiling).
The headline numbers are cross-domain F1 on the synthetic domains, added in Weekend 2.

Usage:
    python -m evals.triage_eval [--split test] [--out evals/results/cpu.json] [--save models/baseline.joblib]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from supportsense.data.bitext import load_splits
from supportsense.triage.baseline import BaselineTriager


def main(argv: list[str] | None = None) -> int:
    from sklearn.metrics import classification_report, f1_score

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--out", type=Path, default=Path("evals/results/cpu.json"))
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args(argv)

    splits = load_splits()
    triager = BaselineTriager.train(splits["train"])
    eval_df = splits[args.split]
    preds = [r.category for r in triager.predict_many(eval_df["text"].tolist())]

    f1 = f1_score(eval_df["category"], preds, average="macro")
    print(classification_report(eval_df["category"], preds, digits=4))
    print(f"triage_category_macro_f1_bitext ({args.split}) = {f1:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(args.out.read_text()) if args.out.exists() else {}
    args.out.write_text(
        json.dumps({**existing, "triage_category_macro_f1_bitext": f1}, indent=2) + "\n"
    )
    if args.save:
        triager.save(args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
