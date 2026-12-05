from evals.gate import check

THRESHOLDS = {
    "pii_recall": {"min": 0.98, "tier": "cpu"},
    "f1_new_domain": {"min": None, "tier": "cpu"},
    "faithfulness": {"min": 0.8, "tier": "llm"},
}


def test_passes_when_above_threshold():
    assert check({"pii_recall": 0.99}, THRESHOLDS, "cpu") == []


def test_fails_when_below_threshold():
    assert check({"pii_recall": 0.9}, THRESHOLDS, "cpu")


def test_skipped_never_passes():
    failures = check({"faithfulness": "skipped"}, THRESHOLDS, "llm")
    assert failures and "skipped" in failures[0]


def test_missing_metric_with_threshold_fails():
    assert check({}, THRESHOLDS, "cpu")


def test_unset_threshold_is_reported_not_failed():
    assert check({"pii_recall": 0.99, "f1_new_domain": 0.4}, THRESHOLDS, "cpu") == []


def test_other_tier_ignored():
    assert check({"pii_recall": 0.99}, THRESHOLDS, "cpu") == []
