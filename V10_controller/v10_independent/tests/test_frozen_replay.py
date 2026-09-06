from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from v10_bridge.observation_contract import ObservationContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_policy.frozen_replay import load_frozen_behavior_replay
from v10_policy.replay_testbench import ReplayTestbench


def _current_config() -> V10EnvConfig:
    return V10EnvConfig.from_yaml(
        Path(__file__).resolve().parents[1] / "configs" / "v10_default.yaml"
    )


def _fixture_replay(path: Path, config: V10EnvConfig) -> Path:
    size = 4
    observation_contract = ObservationContract(config.observation_profile)
    observations = np.zeros(
        (size, observation_contract.dimension), dtype=np.float32
    )
    next_observations = observations.copy()
    next_observations[:, -1] = np.asarray([-1.0, -0.5, 0.5, 1.0])
    arrays = {
        "observations": observations,
        "commanded_actions": np.asarray([[-1.0], [-0.7], [0.7], [1.0]], dtype=np.float32),
        "actions": np.asarray([[-1.0], [-0.5], [0.5], [1.0]], dtype=np.float32),
        "residual_actions": np.asarray([[-0.8], [-0.4], [0.5], [1.0]], dtype=np.float32),
        "rewards": np.arange(size, dtype=np.float32),
        "next_observations": next_observations,
        "terminated": np.asarray([True, False, True, False]),
        "truncated": np.asarray([False, True, False, True]),
        "dones": np.ones(size, dtype=bool),
        "episode_ids": np.arange(size, dtype=np.int32),
        "step_indices": np.zeros(size, dtype=np.int16),
        "time_seconds": np.zeros(size, dtype=np.float32),
        "scenario_ids": np.arange(size, dtype=np.int32),
        "group_ids": np.arange(size, dtype=np.int16),
        "seeds": np.arange(size, dtype=np.int64),
        "abilities": np.ones(size, dtype=np.float32),
        "behavior_profile_codes": np.zeros(size, dtype=np.int8),
        "participation_low": np.asarray([False, True, True, False]),
        "recruitment_fractions": np.ones(size, dtype=np.float32),
        "gaze_grade_codes": np.asarray([0, 1, 0, 1], dtype=np.int8),
        "gaze_relative_errors": np.zeros(size, dtype=np.float32),
        "patient_active_force_n": np.zeros((size, 2), dtype=np.float32),
        "patient_passive_force_n": np.zeros((size, 2), dtype=np.float32),
        "robot_force_n": np.zeros((size, 2), dtype=np.float32),
        "tracking_errors_m": np.zeros(size, dtype=np.float32),
        "capacity_limited": np.zeros(size, dtype=bool),
        "challenge_recovery_occurred": np.zeros(size, dtype=bool),
        "robot_force_limited": np.zeros(size, dtype=bool),
        "numerical_failure": np.zeros(size, dtype=bool),
        "action_boundary": np.asarray([True, False, False, True]),
        "joint_state_codes": np.arange(size, dtype=np.int8),
        "sampling_weights": np.asarray([1.4, 1.2, 1.2, 0.2], dtype=np.float32),
        "episode_seeds": np.arange(size, dtype=np.int64),
        "episode_group_ids": np.arange(size, dtype=np.int16),
    }
    manifest = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "split": "train",
        "joint_state_sampling_quotas": [0.35, 0.30, 0.30, 0.05],
        "observation_order": list(observation_contract.order),
    }
    ReplayTestbench(arrays=arrays, manifest=manifest).save(path)
    return path


def test_frozen_replay_uses_commanded_actions_and_bootstraps_time_limits(tmp_path) -> None:
    config = _current_config()
    path = _fixture_replay(tmp_path / "train.npz", config)
    replay = load_frozen_behavior_replay(path, split="train", config=config)
    first = replay.sample(32, rng=np.random.default_rng(17))
    second = replay.sample(32, rng=np.random.default_rng(17))
    np.testing.assert_array_equal(first.indices, second.indices)
    np.testing.assert_array_equal(
        first.actions,
        replay.dataset.arrays["commanded_actions"][first.indices],
    )
    np.testing.assert_array_equal(
        first.terminal_masks[:, 0],
        replay.dataset.arrays["terminated"][first.indices].astype(np.float32),
    )
    assert asdict(replay.summary())["action_source"] == "commanded_actions"
    np.testing.assert_allclose(
        list(replay.weighted_joint_state_shares().values()),
        [0.35, 0.30, 0.30, 0.05],
        rtol=0.0,
        atol=1e-6,
    )


def test_frozen_replay_rejects_wrong_split(tmp_path) -> None:
    config = _current_config()
    path = _fixture_replay(tmp_path / "train.npz", config)
    with pytest.raises(ValueError, match="manifest mismatch"):
        load_frozen_behavior_replay(path, split="validation", config=config)
