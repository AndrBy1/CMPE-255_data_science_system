from ds_system.diagnostics import critique_run


def test_critic_returns_fix_first_for_low_accuracy():
    verdict = critique_run(
        {"accuracy": 0.5},
        {"holdout_rows": 20},
        {"missing": {}},
    )
    assert verdict["status"] == "fix-first"
    assert verdict["reasons"]


def test_critic_stops_for_tiny_holdout():
    verdict = critique_run(
        {"accuracy": 1.0},
        {"holdout_rows": 4},
        {"missing": {}},
    )
    assert verdict["status"] == "stop"
