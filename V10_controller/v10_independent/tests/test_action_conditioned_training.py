from __future__ import annotations

import numpy as np
import pytest

from v10_candidates.action_conditioned_patient import PatientResponseBranch
from v10_candidates.action_conditioned_training import (
    ActionConditionedPatientScenarioEnv,
    action_conditioned_training_scenarios,
    make_action_conditioned_complete_session_env,
)
from v10_env.config import V10EnvConfig


def test_action_conditioned_grid_pairs_patients_within_each_task() -> None:
    scenarios = action_conditioned_training_scenarios()
    assert len(scenarios) == 72
    assert [scenario.scenario_id for scenario in scenarios] == list(range(72))
    groups: dict[int, list] = {}
    for scenario in scenarios:
        groups.setdefault(scenario.group_id, []).append(scenario)
    assert len(groups) == 8
    for group in groups.values():
        assert len(group) == 9
        assert {scenario.ability for scenario in group} == {0.2, 0.5, 0.8}
        assert {scenario.response_branch for scenario in group} == {
            branch.value for branch in PatientResponseBranch
        }
        assert len({scenario.seed for scenario in group}) == 1
        assert len({scenario.initial_phase_rad for scenario in group}) == 1
        assert len({scenario.trajectory_period_seconds for scenario in group}) == 1


def test_scheduler_keeps_branch_metadata_outside_thirteen_field_observation() -> None:
    scenarios = action_conditioned_training_scenarios(
        abilities=(0.5,),
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
    )
    env = ActionConditionedPatientScenarioEnv(
        V10EnvConfig.from_yaml("configs/v10_default.yaml"),
        scheduler_seed=91,
        scenarios=scenarios,
    )
    branches = set()
    try:
        for index in range(len(scenarios)):
            observation, info = env.reset(seed=91 if index == 0 else None)
            assert observation.shape == (13,)
            branches.add(info["training_response_branch"])
            assert all(
                token not in key
                for key in info["raw_observation"]
                for token in ("branch", "ability", "scenario", "attention")
            )
            assert np.all(np.isfinite(observation))
    finally:
        env.close()
    assert branches == {branch.value for branch in PatientResponseBranch}


def test_action_conditioned_session_uses_decision_scale_discount() -> None:
    config = V10EnvConfig.from_yaml("configs/v10_default.yaml")
    scenarios = action_conditioned_training_scenarios(
        abilities=(0.5,),
        response_branches=(PatientResponseBranch.STABLE,),
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
    )
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=92,
        scenarios=scenarios,
    )
    try:
        assert np.isclose(
            env.macro_discount_gamma,
            config.reward_discount_gamma_per_decision,
        )
        assert np.isclose(
            env.micro_discount_gamma,
            config.reward_discount_gamma_per_decision ** (1.0 / 25.0),
        )
    finally:
        env.close()


def test_declared_initial_tracking_error_is_thirty_mm_behind_motion() -> None:
    config = V10EnvConfig.from_yaml("configs/v10_default.yaml")
    scenarios = action_conditioned_training_scenarios(
        abilities=(0.2,),
        response_branches=(PatientResponseBranch.STABLE,),
        phases_rad=(0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
        periods_seconds=(8.0,),
        initial_tracking_error_m=0.03,
    )
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=93,
        scenarios=scenarios,
    )
    try:
        for index in range(len(scenarios)):
            _, info = env.reset(seed=93 if index == 0 else None)
            target = np.asarray(env.unwrapped._trajectory(0.0)[0], dtype=np.float64)
            endpoint = np.asarray(
                env.unwrapped.arm.endpoint_position(), dtype=np.float64
            )
            phase = float(info["initial_phase_rad"])
            motion = np.asarray([-np.sin(phase), np.cos(phase)])
            error = target - endpoint
            assert np.linalg.norm(error) == pytest.approx(0.03, abs=1e-12)
            assert float(np.dot(error, motion)) == pytest.approx(0.03, abs=1e-12)
    finally:
        env.close()


def test_realistic_start_places_endpoint_at_trajectory_center() -> None:
    config = V10EnvConfig.from_yaml("configs/v10_default.yaml")
    scenarios = action_conditioned_training_scenarios(
        abilities=(0.2,),
        response_branches=(PatientResponseBranch.CHALLENGE_RESPONSIVE,),
        phases_rad=(0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
        periods_seconds=(8.0,),
        initial_tracking_error_m=config.trajectory.radius_m,
        initial_endpoint_at_trajectory_center=True,
    )
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=94,
        scenarios=scenarios,
    )
    center = np.asarray(
        [config.trajectory.center_x_m, config.trajectory.center_y_m],
        dtype=np.float64,
    )
    try:
        for index in range(len(scenarios)):
            env.reset(seed=94 if index == 0 else None)
            endpoint = np.asarray(
                env.unwrapped.arm.endpoint_position(), dtype=np.float64
            )
            target = np.asarray(env.unwrapped._trajectory(0.0)[0], dtype=np.float64)
            np.testing.assert_allclose(endpoint, center, atol=1e-12)
            assert np.linalg.norm(target - endpoint) == pytest.approx(
                config.trajectory.radius_m, abs=1e-12
            )
    finally:
        env.close()
