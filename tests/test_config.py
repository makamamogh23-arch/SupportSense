import pytest

from supportsense.config import CONFIG_DIR, ConfigError, load_config, parse_config


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.name == path.stem
    assert cfg.categories


def test_held_out_domains_are_marked_synthetic():
    for name in ("backup_saas", "payments_app"):
        cfg = load_config(name)
        assert cfg.synthetic is True
        assert cfg.role == "held_out_test"


def test_test_domains_share_training_label_set():
    train = set(load_config("retail_bitext").categories)
    for name in ("backup_saas", "payments_app"):
        assert set(load_config(name).categories) == train


def _raw(**routing_overrides):
    routing = {
        "escalation_threshold": 0.7,
        "min_triage_confidence": 0.6,
        "min_retrieval_score": 0.5,
        "always_human_categories": ["REFUND"],
    }
    routing.update(routing_overrides)
    return {
        "name": "t",
        "synthetic": True,
        "role": "held_out_test",
        "categories": ["REFUND", "ORDER"],
        "routing": routing,
    }


def test_threshold_out_of_range_rejected():
    with pytest.raises(ConfigError, match="between 0 and 1"):
        parse_config(_raw(escalation_threshold=1.5))


def test_unknown_always_human_category_rejected():
    with pytest.raises(ConfigError, match="not in categories"):
        parse_config(_raw(always_human_categories=["BILLING"]))


def test_missing_field_rejected():
    raw = _raw()
    del raw["routing"]["min_retrieval_score"]
    with pytest.raises(ConfigError, match="min_retrieval_score"):
        parse_config(raw)


def test_unknown_config_name():
    with pytest.raises(ConfigError, match="no domain config"):
        load_config("does_not_exist")
