from __future__ import annotations

from pathlib import Path

import numpy as np

from v10_env.behavior import BEHAVIOR_PROFILE_NAMES
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import decisions_per_episode
from v10_policy.complete_session_sac import (
    CompleteSessionSACConfig,
    build_complete_session_sac,
    complete_session_training_scenarios,
    complete_session_validation_scenarios,
)


def test_complete_session_sac_uses_current_interface_and_macro_discount() -> None:
    config = V10EnvConfig.from_yaml(
        Path(__file__).parents[1] / "configs" / "v10_default.yaml"
    )
    training = CompleteSessionSACConfig(total_timesteps=2_000)
    model, env = build_complete_session_sac(config, training, verbose=0)
    try:
        assert env.observation_space.shape == (13,)
        assert env.action_space.shape == (1,)
        assert decisions_per_episode(config) == 50
        assert np.isclose(
            model.gamma,
            config.reward_discount_gamma_per_decision,
        )
        assert model.learning_starts == 1_000
    finally:
        env.close()


def test_complete_session_sac_scenarios_cover_behavior_tree_without_policy_labels() -> None:
    training = complete_session_training_scenarios()
    validation = complete_session_validation_scenarios()
    assert len(training) == 240
    assert len(validation) == 48
    assert {scenario.behavior_profile for scenario in training} == set(
        BEHAVIOR_PROFILE_NAMES
    )
    assert {scenario.behavior_profile for scenario in validation} == set(
        BEHAVIOR_PROFILE_NAMES
    )
    assert {scenario.trajectory_period_seconds for scenario in training} == {8.0, 11.0}
    assert {scenario.trajectory_period_seconds for scenario in validation} == {9.5}
    assert not {
        scenario.initial_phase_rad for scenario in training
    }.intersection({scenario.initial_phase_rad for scenario in validation})
