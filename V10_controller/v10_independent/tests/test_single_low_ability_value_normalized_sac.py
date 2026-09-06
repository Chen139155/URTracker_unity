from __future__ import annotations

import numpy as np

from scripts.train_single_low_ability_value_normalized_sac_v10 import (
    INITIAL_TRACKING_ERROR_M,
    RANDOM_WARMUP_EPISODES,
    _training_scenarios,
    _value_normalization,
    discounted_returns,
)


def test_discounted_returns_preserve_ordered_reward_timing() -> None:
    values = discounted_returns(np.asarray([-1.0, -2.0, -3.0]), 0.5)
    np.testing.assert_allclose(values, [-2.75, -3.5, -3.0])


def test_value_normalization_uses_exact_random_warmup_returns() -> None:
    episodes = [
        {"rewards": np.asarray([-float(index + 1), -2.0])}
        for index in range(RANDOM_WARMUP_EPISODES)
    ]
    mean, scale, values = _value_normalization(episodes, 0.9)
    expected = np.concatenate(
        [discounted_returns(episode["rewards"], 0.9) for episode in episodes]
    )
    assert mean == float(np.mean(expected))
    assert scale == float(np.std(expected))
    np.testing.assert_array_equal(values, expected)


def test_training_scenarios_are_one_patient_with_30mm_initial_error() -> None:
    scenarios = _training_scenarios()
    assert len(scenarios) == 8
    assert {scenario.ability for scenario in scenarios} == {0.20}
    assert {scenario.response_branch for scenario in scenarios} == {"stable"}
    assert all(
        np.isclose(scenario.initial_tracking_error_m, INITIAL_TRACKING_ERROR_M)
        for scenario in scenarios
    )
