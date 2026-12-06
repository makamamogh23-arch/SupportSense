"""Domain config: one YAML file per product. Swapping products means swapping the file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "domains"


class ConfigError(ValueError):
    """Raised when a domain config is missing fields or has invalid values."""


@dataclass(frozen=True)
class DocSource:
    name: str
    source: str
    license: str
    max_pages: int = 300


@dataclass(frozen=True)
class RoutingRules:
    escalation_threshold: float
    min_triage_confidence: float
    min_retrieval_score: float
    always_human_categories: tuple[str, ...] = ()
    escalation_cues: bool = True  # rule-based safety net (supportsense.triage.escalation_rules)


@dataclass(frozen=True)
class DomainConfig:
    name: str
    display_name: str
    synthetic: bool
    role: str
    categories: tuple[str, ...]
    routing: RoutingRules
    docs: tuple[DocSource, ...] = field(default_factory=tuple)
    actions: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""
    category_hints: dict[str, str] = field(default_factory=dict)


def _require(raw: dict[str, Any], key: str, where: str) -> Any:
    if key not in raw:
        raise ConfigError(f"{where}: missing required field '{key}'")
    return raw[key]


def _unit_interval(value: Any, key: str, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: '{key}' must be a number") from exc
    if not 0.0 <= number <= 1.0:
        raise ConfigError(f"{where}: '{key}' must be between 0 and 1, got {number}")
    return number


def parse_config(raw: dict[str, Any], where: str = "config") -> DomainConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: top level must be a mapping")

    categories = tuple(_require(raw, "categories", where))
    if not categories:
        raise ConfigError(f"{where}: 'categories' must not be empty")
    if len(set(categories)) != len(categories):
        raise ConfigError(f"{where}: 'categories' has duplicates")

    role = _require(raw, "role", where)
    if role not in {"train", "held_out_test"}:
        raise ConfigError(f"{where}: 'role' must be 'train' or 'held_out_test', got {role!r}")

    r = _require(raw, "routing", where)
    rwhere = f"{where}.routing"
    always_human = tuple(r.get("always_human_categories") or ())
    unknown = set(always_human) - set(categories)
    if unknown:
        raise ConfigError(f"{rwhere}: always_human_categories not in categories: {sorted(unknown)}")
    routing = RoutingRules(
        escalation_threshold=_unit_interval(
            _require(r, "escalation_threshold", rwhere), "escalation_threshold", rwhere
        ),
        min_triage_confidence=_unit_interval(
            _require(r, "min_triage_confidence", rwhere), "min_triage_confidence", rwhere
        ),
        min_retrieval_score=_unit_interval(
            _require(r, "min_retrieval_score", rwhere), "min_retrieval_score", rwhere
        ),
        always_human_categories=always_human,
        escalation_cues=bool(r.get("escalation_cues", True)),
    )

    docs = tuple(
        DocSource(
            name=_require(d, "name", f"{where}.docs[{i}]"),
            source=_require(d, "source", f"{where}.docs[{i}]"),
            license=_require(d, "license", f"{where}.docs[{i}]"),
            max_pages=int(d.get("max_pages", 300)),
        )
        for i, d in enumerate(raw.get("docs") or [])
    )

    hints = dict(raw.get("category_hints") or {})
    unknown_hints = set(hints) - set(categories)
    if unknown_hints:
        raise ConfigError(f"{where}: category_hints for unknown categories: {sorted(unknown_hints)}")

    return DomainConfig(
        name=_require(raw, "name", where),
        display_name=raw.get("display_name", raw["name"]),
        synthetic=bool(_require(raw, "synthetic", where)),
        role=role,
        categories=categories,
        routing=routing,
        docs=docs,
        actions=tuple(raw.get("actions") or ()),
        description=str(raw.get("description", "")).strip(),
        category_hints=hints,
    )


def load_config(name_or_path: str | Path) -> DomainConfig:
    """Load a domain config by name (e.g. 'backup_saas') or by file path."""
    path = Path(name_or_path)
    if path.suffix not in {".yaml", ".yml"}:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise ConfigError(f"no domain config at {path}")
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    return parse_config(raw, where=path.name)
