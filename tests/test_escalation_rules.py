import pytest

from supportsense.config import load_config
from supportsense.routing import route_after_triage
from supportsense.triage.escalation_rules import escalation_cues
from supportsense.types import Route, TriageResult


@pytest.mark.parametrize(
    "text, cue",
    [
        ("where are the fucking invoices", "strong_profanity_or_insult"),
        ("you people are incompetent", "strong_profanity_or_insult"),
        ("I am furious about this charge", "explicit_anger"),
        ("this is unacceptable", "explicit_anger"),
        ("worst service I have ever used", "explicit_anger"),
        ("refund me or I will dispute the charge", "threat"),
        ("I'm disputing this charge with my bank", "threat"),
        ("I will take legal action", "threat"),
        ("I'm going to leave a 1-star review", "threat"),
        ("let me speak to a manager", "manager_demand"),
        ("I want this escalated", "manager_demand"),
        ("I have called support three times about this", "repeated_failure"),
        ("the upload keeps failing", "repeated_failure"),
        ("this has been broken for the past two weeks", "repeated_failure"),
        ("I already contacted you and got no reply", "repeated_failure"),
    ],
)
def test_guide_triggers_fire(text, cue):
    assert cue in {m.cue for m in escalation_cues(text)}


@pytest.mark.parametrize(
    "text",
    [
        "I forgot my damn PIN, help resetting it",        # mild swearing alone
        "where is my bloody refund",
        "I want to cancel my subscription",               # plain cancel request
        "how do I get a refund for order <ORDER_NUMBER>",
        "I can't log in to my account",                   # "I can't" alone
        "help me file a complaint against your company",  # plain complaint request
        "can you tell me the cancellation fee",
        "thanks, the restore worked great",
    ],
)
def test_non_triggers_stay_quiet(text):
    assert escalation_cues(text) == []


CALM = TriageResult("ACCOUNT", 0.9, "neutral", 0.01)


def test_cue_routes_to_human_even_with_low_model_score():
    rules = load_config("backup_saas").routing
    route, reasons = route_after_triage(CALM, rules, "fix it or I'm disputing the charge")
    assert route is Route.HUMAN
    assert any("escalation cue threat" in r for r in reasons)


def test_no_text_means_no_cues():
    rules = load_config("backup_saas").routing
    assert route_after_triage(CALM, rules)[0] is Route.AI_ANSWER


def test_cues_can_be_switched_off_in_config():
    from dataclasses import replace

    rules = replace(load_config("backup_saas").routing, escalation_cues=False)
    assert route_after_triage(CALM, rules, "I want a manager now")[0] is Route.AI_ANSWER
