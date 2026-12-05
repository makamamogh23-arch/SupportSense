"""Training data: Bitext splits joined with LLM sentiment / escalation labels.

The committed labels file (data/labels/) holds one row per ticket with the labeling
model and prompt version. Only labels from the expected prompt version are used.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from supportsense.data.bitext import load_splits

ROOT = Path(__file__).resolve().parents[2]
LABELS_FILE = ROOT / "data" / "labels" / "bitext_labels.jsonl"
PROMPT_VERSION = "v4"


def load_label_file(path: Path = LABELS_FILE, prompt_version: str = PROMPT_VERSION) -> pd.DataFrame:
    labels = pd.read_json(path, lines=True, dtype={"ticket_id": str})
    labels = labels[labels["prompt_version"] == prompt_version]
    return labels.drop_duplicates("ticket_id", keep="last")[["ticket_id", "sentiment", "escalation"]]


def labeled_splits(path: Path = LABELS_FILE, splits: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """Each Bitext split with sentiment and escalation columns; unlabeled rows are dropped."""
    splits = splits or load_splits()
    labels = load_label_file(path)
    out = {}
    for name, df in splits.items():
        merged = df.merge(labels, on="ticket_id", how="inner")
        merged["escalation"] = merged["escalation"].astype(int)
        out[name] = merged
    return out
