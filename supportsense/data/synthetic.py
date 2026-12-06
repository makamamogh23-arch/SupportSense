"""Generate held-out synthetic tickets for a test domain (never trained on).

Each ticket is written to order: the generator is told the category (with its
product-specific meaning from the domain config), the sentiment and whether the wording
should show escalation, plus a writing style. Those targets become the ticket's
INTENDED labels. They are checked by a human spot-read of 100 tickets before use.

Pipeline: plan cells -> generate (resumable raw cache) -> dedupe -> PII redaction -> save.

Usage:
    python -m supportsense.data.synthetic --domain backup_saas [--per-category 100]
    python -m supportsense.data.synthetic --domain backup_saas --finalize
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from supportsense.config import DomainConfig, load_config

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "generated" / "synthetic_raw"   # git-ignored cache
OUT_DIR = ROOT / "data" / "synthetic"                     # committed test sets
GENERATOR_MODEL = "qwen/qwen3.8-27b"                      # family B (see brief)
# Groq's free tier caps Qwen at 1,000 output tokens per minute and refuses any request
# that could exceed it, so reasoning is off and each request's output is capped.
MAX_OUTPUT_TOKENS = 900
PROMPT_VERSION = "gen-v2"

# Share of each category's tickets per (sentiment, escalation) profile.
PROFILES: tuple[tuple[str, int, float], ...] = (
    ("neutral", 0, 0.50),
    ("negative", 0, 0.35),
    ("negative", 1, 0.10),
    ("positive", 0, 0.05),
)

STYLES = (
    "short and terse, under 12 words",
    "long and detailed, 3-4 sentences with context",
    "several typos and no capital letters",
    "non-native English speaker, simple grammar",
    "very polite and formal",
    "casual, uses abbreviations like 'u' and 'pls'",
    "phrased as a question",
    "mentions a made-up name, email or reference number",
    "written in a hurry, run-on sentence",
)
# Only escalation cells may mention a failed earlier attempt: under the label rules,
# "already tried and it failed" is itself an escalation trigger.
ESCALATION_STYLES = STYLES + ("says they already tried to fix it and it failed",)

# What each (sentiment, escalation) target means, spelled out for the generator.
TARGET_GUIDE = {
    ("neutral", 0): "a plain question or request. No problem, error, failure or complaint, "
                    "no emotion, and nothing about earlier attempts.",
    ("negative", 0): "a problem, error, complaint or frustration, at most mild swearing. "
                     "It must NOT say the problem keeps happening or that they already tried "
                     "and failed, and must have no threats, demands for a manager or strong anger.",
    ("negative", 1): "clear escalation in the wording: at least one of strong anger, strong "
                     "profanity or insults, a threat to cancel / leave / dispute a charge / "
                     "post a public review / take legal action, a demand for a manager, or "
                     "saying the problem keeps happening or they already tried and failed.",
    ("positive", 0): "thankful or pleased (for example after something worked), while still "
                     "asking a question or making a request. No complaint.",
}

SYSTEM = """You write realistic customer-support messages for testing a support system.
Each message is written by a customer of the product below, in first person, as they
would type it into a support chat or email. Never name the category or label in the text.

Label rules the messages must follow:

sentiment
  - negative: frustrated, angry, upset, disappointed, worried, sarcastic, any swearing,
    or a complaint / report that something is broken, failed or wrong
  - neutral: a plain question or request with no problem or emotion in it
  - positive: thankful, pleased, friendly enthusiasm

escalation (wording only; the topic alone never counts)
  - 1 only if the message shows at least one of: strong profanity or insults aimed at the
    company or staff; explicit anger ("this is unacceptable", "I'm furious"); a threat to
    cancel, leave, dispute a charge, post a public review or take legal action; a demand
    for a manager or supervisor; the problem keeps happening or they already tried and failed
  - 0 otherwise. Mild swearing alone ("damn", "bloody") is not escalation.

Return JSON: {"tickets": [{"i": <index>, "text": "..."}]} with exactly one entry per
requested index. Make every message different in wording and situation."""


@dataclass(frozen=True)
class Cell:
    cell_id: str
    category: str
    sentiment: str
    escalation: int
    styles: tuple[str, ...]


def plan_cells(cfg: DomainConfig, per_category: int = 100, batch: int = 10, seed: int = 0) -> list[Cell]:
    """Split each category's quota across profiles, then into batches with assigned styles."""
    if not cfg.category_hints:
        raise ValueError(f"{cfg.name}: needs category_hints to generate tickets")
    rng = random.Random(seed)
    cells = []
    for category in cfg.categories:
        for sentiment, escalation, share in PROFILES:
            n = round(per_category * share)
            for start in range(0, n, batch):
                size = min(batch, n - start)
                pool = ESCALATION_STYLES if escalation else STYLES
                styles = tuple(rng.choice(pool) for _ in range(size))
                cid = f"{cfg.name}:{category}:{sentiment}:{escalation}:{start}"
                cells.append(Cell(cid, category, sentiment, escalation, styles))
    return cells


def user_prompt(cfg: DomainConfig, cell: Cell) -> str:
    lines = "\n".join(f"{i}. style: {s}" for i, s in enumerate(cell.styles))
    return (
        f"Product: {cfg.description}\n\n"
        f"Topic of every message: {cfg.category_hints[cell.category]}\n"
        f"Labels of every message: sentiment={cell.sentiment}, escalation={cell.escalation}\n"
        f"That means each message is {TARGET_GUIDE[(cell.sentiment, cell.escalation)]}\n\n"
        f"Write {len(cell.styles)} messages, one per index, each in its style, each about a "
        f"different specific situation within the topic:\n{lines}"
    )


def parse_tickets(response: dict, n: int) -> dict[int, str]:
    out = {}
    for item in response.get("tickets", []):
        try:
            i, text = int(item["i"]), str(item["text"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < n and 3 <= len(text) <= 1200:
            out[i] = text
    return out


def _raw_path(domain: str) -> Path:
    return RAW_DIR / f"{domain}.jsonl"


def _done_cells(domain: str) -> set[str]:
    path = _raw_path(domain)
    if not path.exists():
        return set()
    with path.open() as fh:
        return {json.loads(line)["cell_id"] for line in fh if line.strip()}


def generate(
    cfg: DomainConfig,
    per_category: int = 100,
    chat=None,
    reasoning_effort: str = "none",
    model: str = GENERATOR_MODEL,
    max_request: int | None = None,
) -> int:
    """max_request: split each cell into requests of at most this many tickets. Long
    escalation messages need ~130 output tokens each, so 10 of them overrun the
    900-token output cap and come back short; 5 per request fits."""
    """Generate every planned cell not yet in the raw cache. Returns tickets written."""
    from supportsense.llm import DailyLimitReached, chat_json

    if chat is None:
        from functools import partial

        chat = partial(chat_json, max_tokens=MAX_OUTPUT_TOKENS)
    cells = plan_cells(cfg, per_category)
    done = _done_cells(cfg.name)
    todo = [c for c in cells if c.cell_id not in done]
    path = _raw_path(cfg.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    for k, cell in enumerate(todo, 1):
        size = max_request or len(cell.styles)
        tickets: dict[int, str] = {}
        try:
            for start in range(0, len(cell.styles), size):
                part = Cell(cell.cell_id, cell.category, cell.sentiment, cell.escalation,
                            cell.styles[start : start + size])
                resp = chat(model, SYSTEM, user_prompt(cfg, part), reasoning_effort=reasoning_effort)
                got = parse_tickets(resp, len(part.styles))
                tickets.update({start + i: t for i, t in got.items()})
        except DailyLimitReached as exc:
            print(f"Stopping: {exc}. Re-run later to resume.")
            break
        if len(tickets) < len(cell.styles):
            print(f"{cell.cell_id}: got {len(tickets)}/{len(cell.styles)}, will retry next run")
            continue  # cell stays undone; partial batches are not kept
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with path.open("a", encoding="utf-8") as fh:
            for i, text in sorted(tickets.items()):
                fh.write(json.dumps({
                    **asdict(cell), "styles": None, "style": cell.styles[i], "text": text,
                    "model": model, "prompt_version": PROMPT_VERSION, "generated_at": now,
                }) + "\n")
        written += len(tickets)
        print(f"{datetime.now():%H:%M:%S} {cfg.name}: cell {len(done) + k}/{len(cells)}", flush=True)
    return written


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def finalize(domain: str, redactor=None) -> Path:
    """Dedupe, redact PII and write the committed test set."""
    import pandas as pd

    raw = pd.read_json(_raw_path(domain), lines=True)
    before = len(raw)
    raw["_norm"] = raw["text"].map(_norm)
    raw = raw.drop_duplicates("_norm").reset_index(drop=True)

    if redactor is None:
        from supportsense.privacy.redact import PresidioRedactor

        redactor = PresidioRedactor()
    from supportsense.types import Ticket

    texts, entities = [], []
    for i, row in raw.iterrows():
        red = redactor.redact(Ticket(f"{domain}-{i:05d}", row["text"]))
        texts.append(red.text)
        entities.append(list(red.entities_found))

    out = pd.DataFrame({
        "ticket_id": [f"{domain}-{i:05d}" for i in range(len(raw))],
        "text": texts,
        "category": raw["category"],
        "sentiment": raw["sentiment"],
        "escalation": raw["escalation"],
        "style": raw["style"],
        "pii_redacted": entities,
        "model": raw["model"],
        "prompt_version": raw["prompt_version"],
        "synthetic": True,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / f"{domain}.jsonl"
    out.to_json(dest, orient="records", lines=True, force_ascii=False)
    print(f"{domain}: {before} generated, {before - len(out)} duplicates dropped, {len(out)} written to {dest}")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True)
    parser.add_argument("--per-category", type=int, default=100)
    parser.add_argument("--reasoning", choices=["none", "low", "medium", "high"], default="none")
    parser.add_argument("--model", default=GENERATOR_MODEL)
    parser.add_argument("--max-request", type=int, default=None,
                        help="split cells into requests of at most this many tickets (e.g. 5)")
    parser.add_argument("--finalize", action="store_true", help="dedupe, redact and write the test set")
    args = parser.parse_args(argv)
    cfg = load_config(args.domain)
    if cfg.role != "held_out_test":
        parser.error(f"{cfg.name} is a {cfg.role} domain; synthetic sets are for held-out test domains")
    if args.finalize:
        finalize(cfg.name)
    else:
        generate(cfg, args.per_category, reasoning_effort=args.reasoning, model=args.model,
                 max_request=args.max_request)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
