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


def test_split_pool_is_balanced_and_disjoint():
    import pandas as pd

    from evals.domain_shift import split_pool

    dom = pd.DataFrame({"text": [f"t{i}" for i in range(300)], "category": [f"C{i % 10}" for i in range(300)]})
    pool, rest = split_pool(dom, pool_size=100)
    assert len(pool) == 100 and len(rest) == 200
    assert set(pool.index).isdisjoint(rest.index)
    assert pool["category"].value_counts().eq(10).all()
