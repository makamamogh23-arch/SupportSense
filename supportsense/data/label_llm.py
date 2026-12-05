"""LLM-label sentiment and the escalation-risk proxy for Bitext tickets.

- Default labeler: Claude Haiku 5.5 at medium effort (matched gpt-oss-120b on the gold set).
  Batches 25 tickets per request; the Groq path (--provider groq) still works for ₹0 runs.
- Appends each label to a JSONL cache with the model, prompt version and date, and skips
  tickets already labeled, so a run stopped by the daily limit resumes where it left off.
- The escalation label is a PROXY from wording only: Bitext records no real outcomes.

Usage:
    python -m supportsense.data.label_llm [--gold | --subset] [--provider anthropic|groq] [--model ...] [--reasoning medium]
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from supportsense.data.bitext import CACHE_DIR, load_splits

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_PROVIDER = "anthropic"
LABELS_PATH = CACHE_DIR / "labels_haiku.jsonl"
PROMPT_VERSION = "v4"
SENTIMENTS = ("negative", "neutral", "positive")

SYSTEM = """You label customer-support messages. For each message return:

sentiment: the customer's emotional tone.
  - negative: frustrated, angry, upset, disappointed, worried, sarcastic
  - neutral: plain request or question with no clear emotion
  - positive: thankful, pleased, friendly enthusiasm
  Politeness alone ("please", "could you") is neutral, not positive.
  A complaint, claim or reclamation, or a report that something is broken, failed or
  wrong, is negative even when worded calmly ("help me file a complaint", "I can't
  log in", "report a sign-up error"). A plain question or request with no problem in it
  is neutral ("how do I change my address", "I want to cancel order X").

escalation: 1 if the message shows a real risk of turning into a formal complaint,
otherwise 0. Mark 1 only when the wording shows at least one of:
  - strong profanity (e.g. the f-word) or insults aimed at the company or its staff
  - explicit anger ("I am furious", "this is unacceptable", "worst service")
  - a threat to cancel, leave, dispute a charge, post a public review, or take legal action
  - a demand for a manager or supervisor
  - the customer says the problem keeps happening or they have already tried and failed
    ("I can't do X" on its own is a plain problem report, not a repeated failure)
  Mild swear words on their own ("damn", "goddamn", "bloody", "hell") are 0; they still make the
  sentiment negative. A plain request to cancel, get a refund or file a complaint is 0
  unless one of the above is also present. Apply these rules the same way to every message.

Placeholders like <ORDER_NUMBER> or <PERSON> stand for redacted details; ignore them.

Return JSON: {"labels": [{"i": <index>, "sentiment": "...", "escalation": 0 or 1}, ...]}
with exactly one entry per input message, using the given indexes."""


def _user_prompt(texts: list[str]) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(texts))


def parse_labels(response: dict, n: int) -> dict[int, tuple[str, int]]:
    """Validate a batch response; keep only well-formed entries for valid indexes."""
    out: dict[int, tuple[str, int]] = {}
    for item in response.get("labels", []):
        try:
            i, s, e = int(item["i"]), str(item["sentiment"]).lower(), int(item["escalation"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < n and s in SENTIMENTS and e in (0, 1):
            out[i] = (s, e)
    return out


def load_labels(path: Path = LABELS_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["ticket_id", "sentiment", "escalation", "model", "prompt_version", "labeled_at"])
    return pd.read_json(path, lines=True, dtype={"ticket_id": str})


SUBSET_SIZE = 6000


def training_subset(splits: dict[str, pd.DataFrame], n_total: int = SUBSET_SIZE, seed: int = 0) -> pd.DataFrame:
    """Train rows to label for the sentiment and escalation heads.

    The free Groq tier labels about 2,300 tickets a day, so the heads train on a subset:
    every train row with emotional wording (where escalation lives), plus train rows in a
    seeded random order until n_total. The random order matches the shuffle the full run
    used, so rows labeled earlier count toward the subset. Adds a `stratum` column
    (emotional | random) for importance weighting at training time.
    """
    from supportsense.data.gold import EMOTION

    everything = pd.concat(splits.values(), ignore_index=True).sample(frac=1, random_state=seed)
    train_ids = set(splits["train"]["ticket_id"])
    ordered = everything[everything["ticket_id"].isin(train_ids)]
    emotional = ordered[ordered["text"].str.contains(EMOTION)]
    rest = ordered[~ordered["ticket_id"].isin(emotional["ticket_id"])]
    random_part = rest.head(max(n_total - len(emotional), 0))
    return pd.concat(
        [emotional.assign(stratum="emotional"), random_part.assign(stratum="random")]
    ).reset_index(drop=True)


def _done_ids(path: Path = LABELS_PATH) -> set[str]:
    """Tickets already labeled with the CURRENT prompt version; older versions are redone."""
    labels = load_labels(path)
    if "prompt_version" not in labels:
        return set()
    return set(labels.loc[labels["prompt_version"] == PROMPT_VERSION, "ticket_id"])


def label(
    df: pd.DataFrame,
    model: str = DEFAULT_MODEL,
    batch: int = 25,
    path: Path = LABELS_PATH,
    chat=None,
    reasoning_effort: str = "medium",
) -> int:
    """Label rows of df not yet in the cache. Returns how many new labels were written."""
    from supportsense.llm import DailyLimitReached, chat_json

    chat = chat or chat_json
    done = _done_ids(path)
    todo = df[~df["ticket_id"].isin(done)].reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    for start in range(0, len(todo), batch):
        chunk = todo.iloc[start : start + batch]
        texts = chunk["text"].tolist()
        try:
            response = chat(model, SYSTEM, _user_prompt(texts), reasoning_effort=reasoning_effort)
        except DailyLimitReached as exc:
            print(f"Stopping: {exc}. {written} labeled this run; re-run later to resume.")
            break
        labels = parse_labels(response, len(texts))
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with path.open("a", encoding="utf-8") as fh:
            for i, (sentiment, escalation) in labels.items():
                row = {
                    "ticket_id": chunk.iloc[i]["ticket_id"],
                    "sentiment": sentiment,
                    "escalation": escalation,
                    "model": model,
                    "prompt_version": PROMPT_VERSION,
                    "reasoning_effort": reasoning_effort,
                    "labeled_at": now,
                }
                fh.write(json.dumps(row) + "\n")
        written += len(labels)
        total_done = len(done) + written
        print(f"{datetime.now():%H:%M:%S} {total_done}/{len(done) + len(todo)} labeled ({len(texts) - len(labels)} dropped in this batch)")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch", type=int, default=25)
    parser.add_argument("--reasoning", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--limit", type=int, default=None, help="label only the first N unlabeled rows")
    parser.add_argument("--seed", type=int, default=0, help="shuffle seed, so a --limit pilot is a random sample")
    parser.add_argument("--gold", action="store_true", help="label only the rows in the gold sheet")
    parser.add_argument(
        "--subset", action="store_true",
        help="label only the 6,000-row training subset (for the Groq free tier)",
    )
    parser.add_argument("--provider", choices=["groq", "anthropic"], default=DEFAULT_PROVIDER)
    parser.add_argument("--out", type=Path, default=LABELS_PATH, help="labels file (JSONL)")
    args = parser.parse_args(argv)

    splits = load_splits()
    if not args.subset or args.gold:
        df = pd.concat(splits.values(), ignore_index=True).sample(frac=1, random_state=args.seed)
    else:
        df = training_subset(splits, seed=args.seed)
    if args.gold:
        from supportsense.data.gold import SHEET

        gold_ids = set(pd.read_csv(SHEET, dtype=str)["ticket_id"])
        df = df[df["ticket_id"].isin(gold_ids)]
    if args.limit:
        done = _done_ids(args.out)
        df = df[~df["ticket_id"].isin(done)].head(args.limit)
    chat = None
    if args.provider == "anthropic":
        from supportsense.llm import chat_json_claude

        chat = chat_json_claude
    label(df, model=args.model, batch=args.batch, reasoning_effort=args.reasoning, path=args.out, chat=chat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
