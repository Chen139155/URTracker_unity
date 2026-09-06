from __future__ import annotations

import numpy as np

from scripts.audit_frozen_behavior_critic_effect_v10 import (
    discounted_episode_returns,
)
from scripts.audit_frozen_critic_paired_counterfactual_v10 import summarize
from v10_policy.block_replay import project_behavior_replay_to_blocks
from v10_policy.replay_testbench import JOINT_STATE_NAMES, ReplayTestbench


def _source_replay() -> ReplayTestbench:
    size = 8
    observations = np.arange(size, dtype=np.float32).reshape(-1, 1)
    next_observations = observations + 1.0
    commands = np.asarray([0.5] * 4 + [-0.5] * 4, dtype=np.float32).reshape(-1, 1)
    episode_ids = np.asarray([0] * 4 + [1] * 4, dtype=np.int32)
    joint_codes = np.asarray([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int8)
    arrays = {
        "observations": observations,
        "commanded_actions": commands,
        "actions": commands.copy(),
        "residual_actions": commands.copy(),
        "rewards": np.arange(1, size + 1, dtype=np.float32),
        "next_observations": next_observations,
        "terminated": np.zeros(size, dtype=bool),
        "truncated": np.asarray([False, False, False, True] * 2),
        "dones": np.asarray([False, False, False, True] * 2),
        "episode_ids": episode_ids,
        "step_indices": np.asarray([0, 1, 2, 3] * 2, dtype=np.int16),
        "time_seconds": np.asarray([0.0, 0.02, 0.04, 0.06] * 2, dtype=np.float32),
        "scenario_ids": episode_ids.copy(),
        "group_ids": episode_ids.astype(np.int16),
        "seeds": episode_ids.astype(np.int64),
        "abilities": np.ones(size, dtype=np.float32),
        "behavior_profile_codes": np.zeros(size, dtype=np.int8),
        "participation_low": np.zeros(size, dtype=bool),
        "recruitment_fractions": np.ones(size, dtype=np.float32),
        "gaze_grade_codes": np.zeros(size, dtype=np.int8),
        "gaze_relative_errors": np.zeros(size, dtype=np.float32),
        "patient_active_force_n": np.zeros((size, 2), dtype=np.float32),
        "patient_passive_force_n": np.zeros((size, 2), dtype=np.float32),
        "robot_force_n": np.zeros((size, 2), dtype=np.float32),
        "tracking_errors_m": np.zeros(size, dtype=np.float32),
        "capacity_limited": np.zeros(size, dtype=bool),
        "challenge_recovery_occurred": np.zeros(size, dtype=bool),
        "robot_force_limited": np.zeros(size, dtype=bool),
        "numerical_failure": np.zeros(size, dtype=bool),
        "action_boundary": np.zeros(size, dtype=bool),
        "joint_state_codes": joint_codes,
        "sampling_weights": np.ones(size, dtype=np.float32),
        "episode_seeds": np.asarray([10, 11], dtype=np.int64),
        "episode_group_ids": np.asarray([1, 2], dtype=np.int16),
        "episode_gaze_source_sequence_indices": np.asarray(
            [20, 21], dtype=np.int16
        ),
    }
    return ReplayTestbench(arrays=arrays, manifest={"split": "train"})


def test_block_projection_aggregates_discounted_rewards_and_continuity() -> None:
    projected, summary = project_behavior_replay_to_blocks(
        _source_replay(),
        outer_steps_per_block=2,
        outer_dt_seconds=0.02,
        micro_discount_gamma=0.5,
    )
    arrays = projected.arrays
    np.testing.assert_allclose(arrays["rewards"], [2.0, 5.0, 8.0, 11.0])
    np.testing.assert_array_equal(arrays["step_indices"], [0, 1, 0, 1])
    np.testing.assert_array_equal(arrays["observations"][:, 0], [0, 2, 4, 6])
    np.testing.assert_array_equal(arrays["next_observations"][:, 0], [2, 4, 6, 8])
    np.testing.assert_array_equal(arrays["truncated"], [False, True, False, True])
    np.testing.assert_allclose(arrays["block_discount_to_next_state"], 0.25)
    np.testing.assert_array_equal(arrays["episode_ids"], [0, 0, 1, 1])
    np.testing.assert_array_equal(
        arrays["episode_gaze_source_sequence_indices"], [20, 21]
    )
    assert arrays["rewards"].dtype == np.float64
    assert summary.blocks_per_episode == 2
    assert summary.maximum_observation_continuity_error == 0.0
    assert summary.nonconstant_command_block_count == 0
    assert summary.target_not_reached_count == 0


def test_block_projection_recomputes_declared_coverage_weights() -> None:
    projected, summary = project_behavior_replay_to_blocks(
        _source_replay(),
        outer_steps_per_block=2,
        outer_dt_seconds=0.02,
        micro_discount_gamma=0.99,
    )
    probabilities = (
        projected.arrays["sampling_weights"]
        / projected.arrays["sampling_weights"].sum()
    )
    codes = projected.arrays["joint_state_codes"]
    shares = [probabilities[codes == index].sum() for index in range(4)]
    np.testing.assert_allclose(shares, [0.35, 0.30, 0.30, 0.05], atol=1e-7)
    np.testing.assert_allclose(
        list(summary.weighted_joint_state_shares.values()),
        [0.35, 0.30, 0.30, 0.05],
        atol=1e-7,
    )


def test_block_return_matches_micro_return_at_decision_points() -> None:
    source = _source_replay()
    projected, _ = project_behavior_replay_to_blocks(
        source,
        outer_steps_per_block=2,
        outer_dt_seconds=0.02,
        micro_discount_gamma=0.5,
    )
    micro_returns = discounted_episode_returns(
        source.arrays["rewards"], source.arrays["episode_ids"], 0.5
    )
    block_returns = discounted_episode_returns(
        projected.arrays["rewards"],
        projected.arrays["episode_ids"],
        0.5**2,
    )

    np.testing.assert_array_equal(block_returns, micro_returns[[0, 2, 4, 6]])


def test_counterfactual_summary_treats_equal_return_boundaries_as_supported() -> None:
    residual_grid = np.asarray([-0.8, 0.0, 1.0], dtype=np.float64)
    empirical_returns = (
        {-0.8: 1.0, 0.0: 1.0, 1.0: 1.0},
        {-0.8: 2.0, 0.0: 2.0, 1.0: 0.0},
        {-0.8: 3.0, 0.0: 0.0, 1.0: 3.0},
        {-0.8: 0.0, 0.0: 4.0, 1.0: 0.0},
    )
    rows = [
        {
            "sampling_weight": 1.0,
            "empirical_returns": returns,
            "critic_selected_index": {4701: 0},
            "joint_state": joint_state,
        }
        for returns, joint_state in zip(
            empirical_returns, JOINT_STATE_NAMES, strict=True
        )
    ]

    outcome = summarize(rows, seeds=[4701], residual_grid=residual_grid)
    critic = outcome["critics"]["4701"]

    assert outcome["empirical_oracle_boundary_fraction"] == 0.25
    assert critic["exact_oracle_action_agreement_fraction"] == 0.75
    assert critic["supported_boundary_fraction"] == 0.75
    assert critic["unsupported_boundary_fraction"] == 0.25
