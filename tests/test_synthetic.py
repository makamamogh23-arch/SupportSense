import json
import re
from collections import Counter

import pytest

import supportsense.data.synthetic as syn
from supportsense.config import load_config
from supportsense.types import RedactedTicket


@pytest.fixture
def cfg():
    return load_config("backup_saas")


def test_plan_matches_profile_shares(cfg):
    cells = syn.plan_cells(cfg, per_category=100, batch=10)
    per_cat = Counter()
    profile = Counter()
    for c in cells:
        per_cat[c.category] += len(c.styles)
        profile[(c.sentiment, c.escalation)] += len(c.styles)
    assert set(per_cat.values()) == {100}
    n = sum(profile.values())
    assert profile[("neutral", 0)] / n == pytest.approx(0.50)
    assert profile[("negative", 1)] / n == pytest.approx(0.10)
    assert len({c.cell_id for c in cells}) == len(cells)


def test_plan_needs_category_hints():
    with pytest.raises(ValueError, match="category_hints"):
        syn.plan_cells(load_config("retail_bitext"))


def test_prompt_uses_product_meaning_not_label_name(cfg):
    cell = syn.plan_cells(cfg)[0]
    prompt = syn.user_prompt(cfg, cell)
    assert cfg.category_hints[cell.category] in prompt
    assert cfg.description in prompt


def test_parse_tickets_validates():
    resp = {"tickets": [{"i": 0, "text": "my backup failed"}, {"i": 5, "text": "x" * 10}, {"i": 1, "text": ""}]}
    assert syn.parse_tickets(resp, 2) == {0: "my backup failed"}


def test_generate_resumes_and_drops_partial_batches(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(syn, "RAW_DIR", tmp_path)
    calls = {"n": 0}

    def chat(model, system, user, reasoning_effort=None):
        calls["n"] += 1
        n = len(re.findall(r"^\d+\. style:", user, flags=re.MULTILINE))
        k = n - 1 if calls["n"] == 1 else n  # first call comes back one short
        return {"tickets": [{"i": i, "text": f"ticket {calls['n']}-{i}"} for i in range(k)]}

    syn.generate(cfg, per_category=10, chat=chat)
    total_cells = len(syn.plan_cells(cfg, per_category=10))
    assert len(syn._done_cells(cfg.name)) == total_cells - 1   # partial cell not kept
    syn.generate(cfg, per_category=10, chat=chat)
    assert len(syn._done_cells(cfg.name)) == total_cells


def test_finalize_dedupes_and_redacts(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(syn, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(syn, "OUT_DIR", tmp_path / "out")
    rows = [
        {"cell_id": "c", "category": "ACCOUNT", "sentiment": "neutral", "escalation": 0, "style": "s",
         "text": t, "model": "m", "prompt_version": "gen-v1"}
        for t in ["Reset my password, I'm a@b.com", "reset my password, i'm a@b.com!", "Where is my invoice?"]
    ]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "backup_saas.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    class Fake:
        def redact(self, t):
            return RedactedTicket(t.ticket_id, t.text.replace("a@b.com", "<EMAIL_ADDRESS>"), ("EMAIL_ADDRESS",))

    dest = syn.finalize("backup_saas", redactor=Fake())
    out = [json.loads(line) for line in dest.read_text().splitlines()]
    assert len(out) == 2
    assert all("a@b.com" not in r["text"] for r in out)
    assert all(r["synthetic"] for r in out)


def test_failed_attempt_style_only_in_escalation_cells(cfg):
    tried = "says they already tried to fix it and it failed"
    for c in syn.plan_cells(cfg, per_category=100):
        if tried in c.styles:
            assert c.escalation == 1


def test_prompt_spells_out_target(cfg):
    for c in syn.plan_cells(cfg, per_category=100)[:40]:
        assert syn.TARGET_GUIDE[(c.sentiment, c.escalation)] in syn.user_prompt(cfg, c)


def test_max_request_splits_cells_and_merges_indexes(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(syn, "RAW_DIR", tmp_path)
    sizes = []

    def chat(model, system, user, reasoning_effort=None):
        n = len(re.findall(r"^\d+\. style:", user, flags=re.MULTILINE))
        sizes.append(n)
        return {"tickets": [{"i": i, "text": f"ticket {len(sizes)}-{i}"} for i in range(n)]}

    syn.generate(cfg, per_category=10, chat=chat, max_request=3)
    assert max(sizes) <= 3
    assert len(syn._done_cells(cfg.name)) == len(syn.plan_cells(cfg, per_category=10))
    rows = [json.loads(line) for line in (tmp_path / "backup_saas.jsonl").read_text().splitlines()]
    first = [r for r in rows if r["cell_id"] == rows[0]["cell_id"]]
    assert len({r["text"] for r in first}) == len(first)


def test_spot_read_sheet_is_blind_balanced_and_scores_itself():
    from supportsense.data import spot_read

    sheet = spot_read.build()
    assert len(sheet) == 100 and sheet["ticket_id"].is_unique
    assert sheet["domain"].value_counts().to_dict() == {"backup_saas": 50, "payments_app": 50}
    assert (sheet[["category", "sentiment", "escalation"]] == "").all().all()

    import pandas as pd
    truth = pd.concat(pd.read_json(spot_read.SYN_DIR / f"{d}.jsonl", lines=True) for d in spot_read.DOMAINS)
    filled = sheet.drop(columns=["category", "sentiment", "escalation"]).merge(
        truth[["ticket_id", "category", "sentiment", "escalation"]], on="ticket_id")
    filled["escalation"] = filled["escalation"].astype(str)
    table, off = spot_read.score(filled)
    assert table.loc[table.domain == "all", ["category_agree", "sentiment_agree", "escalation_agree"]].eq(1.0).all().all()
    assert off.empty
