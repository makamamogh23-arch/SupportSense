import pandas as pd
import pytest

from supportsense.data.label_llm import label, load_labels, parse_labels
from supportsense.llm import DailyLimitReached, _seconds


def test_parse_keeps_only_valid_entries():
    resp = {"labels": [
        {"i": 0, "sentiment": "Negative", "escalation": 1},
        {"i": 1, "sentiment": "angry", "escalation": 0},     # bad sentiment
        {"i": 2, "sentiment": "neutral", "escalation": 2},   # bad escalation
        {"i": 9, "sentiment": "neutral", "escalation": 0},   # index out of range
        {"sentiment": "neutral"},                             # missing fields
    ]}
    assert parse_labels(resp, 3) == {0: ("negative", 1)}


@pytest.mark.parametrize("raw, secs", [("7.66s", 7.66), ("1m26.4s", 86.4), ("2h3m", 7380), ("12", 12), (None, 0)])
def test_reset_parsing(raw, secs):
    assert _seconds(raw) == pytest.approx(secs)


def _df(n):
    return pd.DataFrame({"ticket_id": [f"t{i}" for i in range(n)], "text": [f"msg {i}" for i in range(n)]})


def _fake_chat(calls):
    def chat(model, system, user, reasoning_effort=None):
        calls.append(user)
        n = len(user.splitlines())
        return {"labels": [{"i": i, "sentiment": "neutral", "escalation": 0} for i in range(n)]}
    return chat


def test_label_writes_provenance_and_resumes(tmp_path):
    path = tmp_path / "labels.jsonl"
    calls = []
    assert label(_df(7), batch=3, path=path, chat=_fake_chat(calls)) == 7
    assert len(calls) == 3
    labels = load_labels(path)
    assert set(labels.columns) >= {"model", "prompt_version", "reasoning_effort", "labeled_at"}

    calls.clear()
    assert label(_df(10), batch=3, path=path, chat=_fake_chat(calls)) == 3  # only the new rows
    assert len(calls) == 1


def test_daily_limit_stops_cleanly_and_keeps_progress(tmp_path):
    path = tmp_path / "labels.jsonl"
    state = {"n": 0}

    def chat(model, system, user, reasoning_effort=None):
        state["n"] += 1
        if state["n"] > 1:
            raise DailyLimitReached("rate limit resets in 3600s")
        return {"labels": [{"i": i, "sentiment": "neutral", "escalation": 0} for i in range(len(user.splitlines()))]}

    assert label(_df(6), batch=2, path=path, chat=chat) == 2
    assert len(load_labels(path)) == 2


def test_older_prompt_versions_are_relabeled(tmp_path, monkeypatch):
    import supportsense.data.label_llm as mod

    path = tmp_path / "labels.jsonl"
    calls = []
    monkeypatch.setattr(mod, "PROMPT_VERSION", "old")
    label(_df(4), batch=4, path=path, chat=_fake_chat(calls))
    monkeypatch.setattr(mod, "PROMPT_VERSION", "new")
    assert label(_df(4), batch=4, path=path, chat=_fake_chat(calls)) == 4


def test_training_subset_takes_all_emotional_rows_then_random():
    from supportsense.data.label_llm import training_subset

    train = pd.DataFrame({
        "ticket_id": [f"tr{i}" for i in range(100)],
        "text": [f"this damn thing {i}" if i < 10 else f"plain {i}" for i in range(100)],
    })
    test = pd.DataFrame({"ticket_id": ["te0"], "text": ["damn test"]})
    sub = training_subset({"train": train, "test": test}, n_total=30)
    assert len(sub) == 30
    assert sub["ticket_id"].is_unique and not sub["ticket_id"].eq("te0").any()
    assert (sub["stratum"] == "emotional").sum() == 10
    assert sub[sub.stratum == "emotional"]["text"].str.contains("damn").all()


def test_claude_client_parses_structured_output_and_skips_bad_stops(monkeypatch):
    import json
    from types import SimpleNamespace

    from supportsense import llm

    calls = []

    def make_response(stop):
        text = json.dumps({"labels": [{"i": 0, "sentiment": "negative", "escalation": 1}]})
        return SimpleNamespace(
            stop_reason=stop,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )

    class FakeMessages:
        stop = "end_turn"

        def create(self, **kwargs):
            calls.append(kwargs)
            return make_response(self.stop)

    fake = SimpleNamespace(messages=FakeMessages())
    monkeypatch.setattr(llm, "_claude_client", fake)

    out = llm.chat_json_claude("claude-haiku-5-5", "sys", "0. text", reasoning_effort="low")
    assert parse_labels(out, 1) == {0: ("negative", 1)}
    cfg = calls[0]["output_config"]
    assert cfg["effort"] == "low" and cfg["format"]["type"] == "json_schema"
    assert "temperature" not in calls[0]

    fake.messages.stop = "max_tokens"
    assert llm.chat_json_claude("claude-haiku-5-5", "sys", "0. text") == {"labels": []}
