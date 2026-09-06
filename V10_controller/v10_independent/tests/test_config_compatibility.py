from __future__ import annotations

from dataclasses import asdict, replace
import json

import pytest

from v10_env.config import V10EnvConfig
from v10_policy.training import SACTrainingConfig, train_sac


def test_retired_reward_fields_are_ignored_in_legacy_exports(tmp_path) -> None:
    mapping = asdict(V10EnvConfig())
    mapping["reward_potential_shaping_enabled"] = True
    mapping["reward_gaze_conditioned_robot_penalty_enabled"] = True
    mapping["reward_gaze_conditioned_robot_contribution_weight"] = 32.0
    mapping["reward_high_gaze_quality_relative_error"] = 0.1
    mapping["reward_low_gaze_quality_relative_error"] = 0.2
    mapping["reward_unrecruited_capacity_robot_penalty_enabled"] = True
    mapping["reward_unrecruited_capacity_robot_contribution_weight"] = 64.0
    path = tmp_path / "legacy.config.json"
    path.write_text(json.dumps(mapping), encoding="utf-8")
    loaded = V10EnvConfig.from_json(path)
    assert loaded.reward_discount_gamma == pytest.approx(0.99)
    assert loaded.reward_action_smoothness_weight == pytest.approx(0.1)
    assert not hasattr(loaded, "reward_potential_shaping_enabled")
    assert not hasattr(loaded, "reward_gaze_conditioned_robot_penalty_enabled")
    assert not hasattr(loaded, "reward_unrecruited_capacity_robot_penalty_enabled")


def test_training_rejects_mismatched_environment_and_sac_discounts(tmp_path) -> None:
    config = replace(
        V10EnvConfig(),
        reward_discount_gamma=0.95,
    )
    with pytest.raises(ValueError, match="must equal"):
        train_sac(
            env_config=config,
            total_timesteps=1,
            seed=1,
            output_directory=tmp_path,
            training_config=SACTrainingConfig(gamma=0.99),
            verbose=0,
        )
