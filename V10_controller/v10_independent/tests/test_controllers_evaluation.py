import numpy as np

from v10_bridge.action_contract import ActionContract
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import (
    ConstantResidualController,
    FixedController,
    RuleAANController,
)
from v10_policy.evaluation import evaluate_episode


def test_rule_controller_increases_assistance_for_worsening_obstruction() -> None:
    contract = ActionContract("kd_v1")
    controller = RuleAANController(contract, smoothing=1.0)
    observation = np.zeros(9, dtype=np.float32)
    low_need = controller.predict(
        observation,
        {
            "raw_observation": {
                "e_current_m": 0.01,
                "e_rate_mps": -0.01,
                "f_motion_n": 10.0,
                "f_correction_n": 5.0,
            }
        },
    )
    controller.reset()
    high_need = controller.predict(
        observation,
        {
            "raw_observation": {
                "e_current_m": 0.08,
                "e_rate_mps": 0.03,
                "f_motion_n": -20.0,
                "f_correction_n": -15.0,
            }
        },
    )
    low_residual = contract.normalized_to_residual(low_need)
    high_residual = contract.normalized_to_residual(high_need)
    assert high_residual[0] > low_residual[0]
    assert high_residual[1] > low_residual[1]


def test_evaluation_reports_executed_robot_contribution() -> None:
    env = V10AssistEnv(V10EnvConfig(episode_seconds=0.5), seed=5)
    controller = FixedController(env.action_contract.dimension)
    metrics = evaluate_episode(
        env,
        controller,
        seed=5,
        reset_options={"ability": 0.6, "attention_level": 0.8},
    )
    assert metrics.mean_error_m >= 0.0
    assert metrics.mean_robot_force_n >= 0.0
    assert metrics.mean_robot_inertia_force_n == 0.0
    assert metrics.mean_endpoint_acceleration_mps2 >= 0.0
    assert 0.0 <= metrics.controller_acceleration_valid_fraction <= 1.0
    assert np.isfinite(metrics.mean_force_motion_n)
    assert np.isfinite(metrics.mean_force_correction_n)
    assert metrics.median_abs_patient_task_component_n >= 0.0
    assert metrics.median_patient_interaction_force_n >= 0.0
    assert metrics.median_patient_active_endpoint_force_n >= 0.0
    assert metrics.robot_force_impulse_n_s >= 0.0
    assert metrics.positive_robot_work_j >= 0.0
    assert np.isfinite(metrics.mean_delta_k)
    assert np.isfinite(metrics.mean_delta_d)
    assert metrics.mean_delta_m == 0.0
    assert 0.0 <= metrics.time_in_tolerance_fraction <= 1.0
    assert 0.0 <= metrics.mean_patient_support_share <= 1.0
    assert 0.0 <= metrics.patient_contribution_adequate_fraction <= 1.0
    assert 0.0 <= metrics.mechanical_state_qualified_fraction <= 1.0
    assert 0.0 <= metrics.action_saturation_fraction <= 1.0
    assert metrics.longest_action_saturation_seconds >= 0.0
    assert set(metrics.action_upper_boundary_fraction) == {
        "delta_k",
        "delta_d",
    }
    assert set(metrics.action_lower_boundary_fraction) == {
        "delta_k",
        "delta_d",
    }
    assert 0.0 <= metrics.force_limit_fraction <= 1.0
    assert not metrics.numerical_failure


def test_rule_controller_keeps_two_actions_for_fixed_inertia_profile() -> None:
    contract = ActionContract("kd_fixed_inertia_v1")
    controller = RuleAANController(contract, smoothing=1.0)
    action = controller.predict(
        np.zeros(8, dtype=np.float32),
        {
            "raw_observation": {
                "e_current_m": 0.03,
                "e_rate_mps": 0.01,
                "f_motion_n": -1.0,
                "f_correction_n": -0.5,
            },
            "assistance_need_score": 0.7,
        },
    )
    assert action.shape == (2,)


def test_rule_controller_uses_one_action_for_coupled_damping_profile() -> None:
    contract = ActionContract("k_damping_coupled_fixed_inertia_v1")
    controller = RuleAANController(contract, smoothing=1.0)
    action = controller.predict(
        np.zeros(8, dtype=np.float32),
        {
            "raw_observation": {
                "e_current_m": 0.03,
                "e_rate_mps": 0.01,
                "f_motion_n": -1.0,
                "f_correction_n": -0.5,
            },
            "assistance_need_score": 0.7,
        },
    )
    assert action.shape == (1,)


def test_rule_controller_uses_unmet_assistance_gap() -> None:
    contract = ActionContract("kd_v1")
    controller = RuleAANController(
        contract,
        robot_support_reference_n=0.35,
        smoothing=1.0,
    )
    observation = np.zeros(11, dtype=np.float32)
    common = {
        "raw_observation": {
            "e_current_m": 0.03,
            "e_rate_mps": 0.01,
            "f_motion_n": 0.0,
            "f_correction_n": 0.0,
        },
        "assistance_need_score": 0.8,
    }
    insufficient = controller.predict(
        observation,
        {**common, "robot_task_support_n": 0.05},
    )
    controller.reset()
    excessive = controller.predict(
        observation,
        {**common, "robot_task_support_n": 0.35},
    )
    insufficient_residual = contract.normalized_to_residual(insufficient)
    excessive_residual = contract.normalized_to_residual(excessive)
    assert insufficient_residual[0] > excessive_residual[0]
    assert insufficient_residual[1] > excessive_residual[1]
