from dataclasses import asdict

from v10_env.approved_simulation import (
    approved_simulation_config,
    assert_approved_simulation_config,
)


def test_approved_a_and_b_differ_only_by_observation_profile():
    a = asdict(approved_simulation_config("A"))
    b = asdict(approved_simulation_config("B"))
    assert a.pop("observation_profile") != b.pop("observation_profile")
    assert a == b


def test_approved_effective_anchors_and_safety_are_executable():
    for condition in ("A", "B"):
        result = assert_approved_simulation_config(
            approved_simulation_config(condition), condition
        )
        assert result["all_passed"]
        assert result["effective"]["anchors"]["-0.8"]["K_n_per_m"] == 6.0
        assert result["effective"]["anchors"]["+0.0"]["K_n_per_m"] == 30.0
        assert result["effective"]["anchors"]["+1.2"]["K_n_per_m"] == 60.0
        assert not result["effective"]["simulation_safety_layer_enabled"]

