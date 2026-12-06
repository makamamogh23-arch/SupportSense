"""DeBERTa recovery: how much a few labeled target tickets win back, starting from the
Bitext-trained model. Mirrors evals/domain_shift.py (same pools, same evaluation sets).

For each synthetic domain and N in {25, 50, 100}, with several random draws:
continue fine-tuning the Bitext model on the N target tickets repeated `repeat` times
(the counterpart of the baseline's 10x weight) mixed with a Bitext sample, so it does not
forget Bitext; then score the held-out rest. N = 0 scores the Bitext model as is.

Needs a GPU in practice; run it from notebooks/recovery_deberta.ipynb on Kaggle.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from evals.domain_shift import POOL_SIZE, split_pool
from evals.triage_eval import SYNTHETIC_DIR, score
from supportsense.triage.deberta import DebertaTriager, TrainConfig, train

COLS = ["text", "category", "sentiment", "escalation"]


def run(
    base_dir: str | Path,
    bitext_train: pd.DataFrame,
    bitext_val: pd.DataFrame,
    work_dir: str | Path,
    sizes: tuple[int, ...] = (0, 25, 50, 100),
    draws: int = 3,
    repeat: int = 10,
    bitext_sample: int = 2000,
    cfg: TrainConfig | None = None,
    domains: list[Path] | None = None,
) -> list[dict]:
    cfg = cfg or TrainConfig(epochs=2, lr=1e-5)
    work = Path(work_dir)
    rows = []
    base = DebertaTriager(base_dir)
    for path in domains or sorted(SYNTHETIC_DIR.glob("*.jsonl")):
        dom = pd.read_json(path, lines=True)
        pool, eval_df = split_pool(dom)
        labels = eval_df[["category", "sentiment", "escalation"]]
        texts = eval_df["text"].tolist()
        for n in sizes:
            for draw in range(draws if n else 1):
                if n == 0:
                    triager = base
                else:
                    add = pool.sample(n=min(n, len(pool)), random_state=draw)[COLS]
                    mix = pd.concat(
                        [bitext_train.sample(n=min(bitext_sample, len(bitext_train)), random_state=draw)[COLS]]
                        + [add] * repeat,
                        ignore_index=True,
                    )
                    out = work / f"{path.stem}-n{n}-d{draw}"
                    train(mix, bitext_val, out, cfg, init_dir=base_dir, keep_last=True)
                    triager = DebertaTriager(out)
                s = score(labels, triager.predict_many(texts))
                row = {"domain": path.stem, "n": n, "draw": draw, "eval_n": len(eval_df), **s}
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                if n:
                    del triager
                    shutil.rmtree(work / f"{path.stem}-n{n}-d{draw}", ignore_errors=True)  # 700 MB each
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = ["category_macro_f1", "sentiment_macro_f1", "escalation_proxy_recall", "escalation_proxy_precision"]
    g = df.groupby(["domain", "n"])[metrics]
    out = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    return out.reset_index()


__all__ = ["POOL_SIZE", "run", "summarize"]
