"""Load the Bitext customer-support dataset as the training domain.

- Category names are checked against configs/domains/retail_bitext.yaml.
- Template slots like {{Order Number}} become Presidio-style tokens like <ORDER_NUMBER>,
  so training text looks like redacted production text.
- Exact duplicate texts are dropped before splitting, so no text sits in two splits.
- Splits are stratified by intent with a fixed seed and cached as parquet.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from supportsense.config import load_config

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "generated"
SPLITS = ("train", "val", "test")

# Bitext slot -> the entity type Presidio would emit for the same thing.
_SLOT_TO_ENTITY = {"Person Name": "PERSON"}
_SLOT = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")


def normalize_slots(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        name = m.group(1)
        entity = _SLOT_TO_ENTITY.get(name, re.sub(r"\W+", "_", name).strip("_").upper())
        return f"<{entity}>"

    return _SLOT.sub(repl, text)


def _load_raw() -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="train")
    return ds.to_pandas()[["instruction", "category", "intent", "flags"]]


def prepare(raw: pd.DataFrame, seed: int = 42, val_frac: float = 0.1, test_frac: float = 0.1):
    """Normalize, dedupe and split. Returns {split: DataFrame}."""
    from sklearn.model_selection import train_test_split

    expected = set(load_config("retail_bitext").categories)
    found = set(raw["category"].unique())
    if found != expected:
        raise ValueError(
            f"Bitext categories differ from retail_bitext.yaml: "
            f"missing in config {sorted(found - expected)}, missing in data {sorted(expected - found)}"
        )

    df = raw.rename(columns={"instruction": "text"}).copy()
    df["text"] = df["text"].map(normalize_slots).str.strip()
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    df.insert(0, "ticket_id", [f"bitext-{i:05d}" for i in range(len(df))])

    rest, test = train_test_split(df, test_size=test_frac, stratify=df["intent"], random_state=seed)
    train, val = train_test_split(
        rest, test_size=val_frac / (1 - test_frac), stratify=rest["intent"], random_state=seed
    )
    return {
        name: part.sort_values("ticket_id").reset_index(drop=True)
        for name, part in (("train", train), ("val", val), ("test", test))
    }


def load_splits(refresh: bool = False, cache_dir: Path = CACHE_DIR) -> dict[str, pd.DataFrame]:
    paths = {s: cache_dir / f"bitext_{s}.parquet" for s in SPLITS}
    if not refresh and all(p.exists() for p in paths.values()):
        return {s: pd.read_parquet(p) for s, p in paths.items()}
    splits = prepare(_load_raw())
    cache_dir.mkdir(parents=True, exist_ok=True)
    for s, part in splits.items():
        part.to_parquet(paths[s], index=False)
    return splits


if __name__ == "__main__":
    for name, part in load_splits(refresh=True).items():
        print(f"{name:5s} {len(part):6d} rows")
