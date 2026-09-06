from dataclasses import replace

import numpy as np
from stable_baselines3 import SAC

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_bridge.action_contract import ActionContract
from v10_policy.scenarios import ability_engagement_factorial_scenarios
from v10_policy.training import (
    _stratified_constant_residual_actions,
    prefill_paired_branch_replay_buffer,
    prefill_sac_replay_buffer,
)


def test_stratified_action_plan_is_reproducible_and_independent() -> None:
    contract = ActionContract("kdm_experimental_v1")
    first = _stratified_constant_residual_actions(contract, seed=17)
    second = _stratified_constant_residual_actions(contract, seed=17)
    assert len(first) == 16
    assert all(
        np.array_equal(left[0], right[0]) and left[1] == right[1]
        for left, right in zip(first, second, strict=True)
    )
    interior = np.vstack(
        [
            contract.residual_to_normalized(action)
            for action, is_boundary in first
            if not is_boundary
        ]
    )
    correlation = np.corrcoef(interior, rowvar=False)
    off_diagonal = correlation - np.eye(contract.dimension)
    assert np.max(np.abs(off_diagonal)) <= 0.10
    assert all(
        len(np.unique(interior[:, dimension])) == len(interior)
        for dimension in range(contract.dimension)
    )


def test_kd_action_plan_is_fixed_orthogonal_and_contains_anchor() -> None:
    contract = ActionContract("kd_fixed_inertia_v1")
    first = _stratified_constant_residual_actions(contract, seed=17)
    second = _stratified_constant_residual_actions(contract, seed=999)
    assert len(first) == 20
    assert all(
        np.array_equal(left[0], right[0]) and left[1] == right[1]
        for left, right in zip(first, second, strict=True)
    )
    interior = np.vstack(
        [action for action, is_boundary in first if not is_boundary]
    )
    assert any(
        np.array_equal(action, np.asarray([0.40, 0.20]))
        for action in interior
    )
    correlation = np.corrcoef(interior, rowvar=False)
    assert abs(correlation[0, 1]) < 1e-12


def test_coupled_damping_action_plan_covers_identified_k_region() -> None:
    contract = ActionContract("k_damping_coupled_fixed_inertia_v1")
    plan = _stratified_constant_residual_actions(contract, seed=17)
    interior = np.vstack(
        [action for action, is_boundary in plan if not is_boundary]
    )
    assert interior.shape == (6, 1)
    np.testing.assert_allclose(
        interior[:, 0],
        [-0.30, -0.10, 0.0, 0.20, 0.40, 0.60],
    )
    assert sum(is_boundary for _, is_boundary in plan) == 2


def test_structured_replay_prefill_is_balanced_and_finite() -> None:
    config = V10EnvConfig(episode_seconds=0.5)
    env = V10AssistEnv(config, seed=7)
    model = SAC(
        "MlpPolicy",
        env,
        buffer_size=1000,
        learning_starts=0,
        batch_size=16,
        policy_kwargs={"net_arch": [16, 16]},
        seed=7,
        device="cpu",
        verbose=0,
    )
    result = prefill_sac_replay_buffer(
        model=model,
        env_config=config,
        steps=400,
        seed=7,
        settling_seconds=0.2,
    )
    assert result.added_steps == 400
    assert result.replay_buffer_capacity == 1000
    assert result.replay_buffer_size == 400
    assert max(result.source_counts.values()) - min(
        result.source_counts.values()
    ) <= 1
    assert set(result.source_counts) == {"fixed", "constant_stratified"}
    assert sum(result.scenario_counts.values()) == 400
    assert set(result.scenario_counts) == {
        scenario.name for scenario in ability_engagement_factorial_scenarios()
    }
    assert "ability_high__engagement_high" in result.scenario_counts
    assert all(count > 0 for count in result.scenario_counts.values())
    assert max(result.scenario_counts.values()) - min(
        result.scenario_counts.values()
    ) <= 2
    assert all(
        count > 0 for count in result.constant_residual_counts.values()
    )
    assert len(result.action_minimum) == 2
    assert len(result.action_maximum) == 2
    assert 0.05 <= result.constant_boundary_fraction <= 0.10
    assert result.constant_settling_seconds == 0.2
    assert result.constant_settling_steps_per_rollout == 10
    assert result.constant_settling_transitions_discarded > 0
    assert result.constant_max_post_settling_action_error < 1e-7
    assert all(
        all(count > 0 for count in counts)
        for counts in result.constant_normalized_bin_counts.values()
    )
    correlation = np.asarray(result.constant_action_correlation)
    off_diagonal = correlation - np.eye(correlation.shape[0])
    assert np.max(np.abs(off_diagonal)) <= 0.20
    assert result.minimum_reward <= result.mean_reward <= result.maximum_reward
    env.close()


def test_paired_branch_prefill_uses_identical_states_for_each_action() -> None:
    config = replace(
        V10EnvConfig(episode_seconds=0.8),
        observation_profile="multimodal_patient_support_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    env = V10AssistEnv(config, seed=7)
    model = SAC(
        "MlpPolicy",
        env,
        buffer_size=1000,
        learning_starts=0,
        batch_size=16,
        policy_kwargs={"net_arch": [16, 16]},
        seed=7,
        device="cpu",
        verbose=0,
    )
    result = prefill_paired_branch_replay_buffer(
        model=model,
        env_config=config,
        steps=400,
        seed=7,
        checkpoint_seconds=0.2,
        branch_horizon_seconds=0.2,
    )
    assert result.added_steps == 400
    assert result.source_counts == {"fixed": 50, "paired_branches": 350}
    assert result.branch_group_count == 7
    assert result.branch_horizon_steps == 10
    assert result.paired_initial_observations
    assert result.paired_exogenous_random_streams
    assert set(result.scenario_counts) == {
        scenario.name for scenario in ability_engagement_factorial_scenarios()
    }
    assert "ability_high__engagement_high" in result.scenario_counts
    assert all(count > 0 for count in result.scenario_counts.values())
    assert result.branch_residual_counts == {
        "-0.400": 70,
        "-0.200": 70,
        "+0.000": 70,
        "+0.500": 70,
        "+1.000": 70,
    }
    assert sum(
        sum(counts) for counts in result.branch_error_bin_counts.values()
    ) == 350

    observations = model.replay_buffer.observations[:, 0, :]
    first_branch_index = result.source_counts["fixed"]
    horizon = result.branch_horizon_steps
    branch_starts = np.vstack(
        [
            observations[first_branch_index + action_index * horizon]
            for action_index in range(5)
        ]
    )
    np.testing.assert_array_equal(
        branch_starts,
        np.repeat(branch_starts[:1], 5, axis=0),
    )
    env.close()
