"""Seeded PII recall test: plant known PII in ticket-like text, redact, count what leaked.

A planted value counts as caught only if it no longer appears anywhere in the redacted text.

Usage:
    python -m evals.pii_recall [--n 400] [--seed 7] [--out evals/results/cpu.json]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from supportsense.types import Ticket

FIRST = [
    "Priya", "Rahul", "Ananya", "Vikram", "Sneha", "Arjun", "Meera", "Karthik",
    "Emily", "James", "Sofia", "Daniel", "Olivia", "Mohammed", "Aisha", "Wei",
    "Lucas", "Hannah", "Diego", "Fatima",
]
LAST = [
    "Sharma", "Iyer", "Reddy", "Nair", "Patel", "Gupta", "Menon", "Rao",
    "Johnson", "Smith", "Garcia", "Brown", "Martinez", "Khan", "Chen", "Müller",
    "Rossi", "Okafor", "Kowalski", "Silva",
]
DOMAINS = ["gmail.com", "yahoo.co.in", "outlook.com", "company.io", "example.org"]

# Luhn-valid test card numbers (published by card networks for testing).
CARDS = [
    "4111 1111 1111 1111", "4012888888881881", "5555-5555-5555-4444",
    "5105 1051 0510 5100", "3782 822463 10005", "6011 1111 1111 1117",
]

TEMPLATES = [
    "Hi, this is {name}. Please send the invoice to {email}.",
    "My name is {name} and my card {card} was charged twice.",
    "Call me back on {phone}, I've been waiting for a week. {name}",
    "Account email is {email}, phone {phone}. Can't log in.",
    "{name} here. Refund the payment on card ending {card}, it was fraud.",
    "Please update my contact from {email} to a new one. Thanks, {name}",
    "I can be reached at {phone} or {email}.",
    "Cancel my subscription. Card on file: {card}. Regards, {name}",
]


@dataclass(frozen=True)
class Planted:
    entity: str
    value: str


US_AREA = ["212", "415", "646", "312", "617", "206", "512", "305"]


def _phone(rng: random.Random) -> str:
    """Realistic formats. Some are valid numbers, some only look like phone numbers;
    both must be redacted, because customers mistype their own numbers."""
    style = rng.randrange(6)
    if style == 0:  # Indian mobile, valid prefix
        return f"+91 {rng.choice('6789')}{rng.randrange(1000, 9999)} {rng.randrange(10000, 99999)}"
    if style == 1:  # Indian mobile, no country code, no spaces
        return f"{rng.choice('6789')}{rng.randrange(10**8, 10**9)}"
    if style == 2:  # US, parentheses
        return f"({rng.choice(US_AREA)}) {rng.randrange(200, 999)}-{rng.randrange(1000, 9999)}"
    if style == 3:  # US, international
        return f"+1 {rng.choice(US_AREA)} {rng.randrange(200, 999)} {rng.randrange(1000, 9999)}"
    if style == 4:  # UK London
        return f"+44 20 7{rng.randrange(100, 999)} {rng.randrange(1000, 9999)}"
    # Phone-shaped but not a valid number (e.g. mistyped area code)
    return f"+1 {rng.randrange(100, 199)} {rng.randrange(100, 199)} {rng.randrange(1000, 9999)}"


def make_cases(n: int, seed: int) -> list[tuple[Ticket, list[Planted]]]:
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        values = {
            "name": f"{first} {last}",
            "email": f"{first.lower()}.{last.lower()}{rng.randrange(100)}@{rng.choice(DOMAINS)}",
            "phone": _phone(rng),
            "card": rng.choice(CARDS),
        }
        template = rng.choice(TEMPLATES)
        entity_of = {"name": "PERSON", "email": "EMAIL_ADDRESS", "phone": "PHONE_NUMBER", "card": "CREDIT_CARD"}
        planted = [Planted(entity_of[k], v) for k, v in values.items() if "{" + k + "}" in template]
        cases.append((Ticket(f"pii-{i:04d}", template.format(**values)), planted))
    return cases


def score(redactor, cases) -> dict[str, float]:
    caught: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for ticket, planted in cases:
        out = redactor.redact(ticket).text
        for p in planted:
            total[p.entity] += 1
            caught[p.entity] += p.value not in out
    results = {f"pii_recall_{e.lower()}": caught[e] / total[e] for e in sorted(total)}
    results["pii_recall"] = sum(caught.values()) / sum(total.values())
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("evals/results/cpu.json"))
    args = parser.parse_args(argv)

    from supportsense.privacy.redact import PresidioRedactor

    results = score(PresidioRedactor(), make_cases(args.n, args.seed))
    for k, v in results.items():
        print(f"{k:32s} {v:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(args.out.read_text()) if args.out.exists() else {}
    args.out.write_text(json.dumps({**existing, **results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
