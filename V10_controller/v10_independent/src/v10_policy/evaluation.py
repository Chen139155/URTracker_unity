"""Matched-seed evaluation of fixed, rule-based, and learned controllers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .controllers import Controller


@dataclass(frozen=True)
class EpisodeMetrics:
    controller: str
    seed: int
    total_reward: float
    discounted_total_reward: float
    mean_error_m: float
    time_in_tolerance_fraction: float
    mean_robot_force_n: float
    mean_robot_inertia_force_n: float
    mean_force_motion_n: float
    mean_force_correction_n: float
    median_abs_patient_task_component_n: float
    median_patient_interaction_force_n: float
    median_patient_active_endpoint_force_n: float
    robot_force_impulse_n_s: float
    positive_robot_work_j: float
    mean_endpoint_acceleration_mps2: float
    controller_acceleration_valid_fraction: float
    mean_patient_recruitment_fraction: float
    mean_mechanical_assistance_need_score: float
    patient_capacity_limited_fraction: float
    mean_patient_support_share: float
    mean_patient_task_support_n: float
    mean_robot_task_support_n: float
    patient_contribution_adequate_fraction: float
    mechanical_state_qualified_fraction: float
    mechanical_state_fractions: Mapping[str, float]
    mean_reward_tracking: float
    mean_reward_robot_contribution: float
    mean_reward_action_smoothness: float
    mean_delta_k: float
    mean_delta_d: float
    mean_delta_m: float
    action_saturation_fraction: float
    longest_action_saturation_seconds: float
    action_upper_boundary_fraction: Mapping[str, float]
    action_lower_boundary_fraction: Mapping[str, float]
    force_limit_fraction: float
    safety_event_count: int
    numerical_failure: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_episode(
    env: Any,
    controller: Controller,
    *,
    seed: int,
    reset_options: Mapping[str, Any] | None = None,
    tolerance_m: float = 0.02,
) -> EpisodeMetrics:
    controller.reset()
    observation, info = env.reset(seed=seed, options=reset_options)
    dt = env.cfg.outer_dt
    reward_sum = 0.0
    discounted_reward_sum = 0.0
    reward_discount = 1.0
    errors: list[float] = []
    force_norms: list[float] = []
    inertia_force_norms: list[float] = []
    force_motion_values: list[float] = []
    force_correction_values: list[float] = []
    patient_interaction_force_norms: list[float] = []
    patient_active_force_norms: list[float] = []
    endpoint_acceleration_norms: list[float] = []
    controller_acceleration_valid_count = 0
    recruitment_fractions: list[float] = []
    mechanical_needs: list[float] = []
    capacity_limited_count = 0
    patient_support_shares: list[float] = []
    patient_task_support_values: list[float] = []
    robot_task_support_values: list[float] = []
    contribution_adequate_count = 0
    mechanical_qualified_count = 0
    state_counts = {
        "active_completion": 0,
        "assisted_completion": 0,
        "effortful_incomplete": 0,
        "insufficient_or_obstructive": 0,
    }
    tracking_rewards: list[float] = []
    robot_contribution_rewards: list[float] = []
    action_smoothness_rewards: list[float] = []
    delta_k_values: list[float] = []
    delta_d_values: list[float] = []
    delta_m_values: list[float] = []
    positive_work = 0.0
    saturation_count = 0
    current_saturation_run = 0
    longest_saturation_run = 0
    upper_boundary_counts = np.zeros(env.action_contract.dimension, dtype=np.int64)
    lower_boundary_counts = np.zeros(env.action_contract.dimension, dtype=np.int64)
    force_limit_count = 0
    safety_events = 0
    numerical_failure = False

    while True:
        action = controller.predict(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        reward_sum += float(reward)
        discounted_reward_sum += reward_discount * float(reward)
        reward_discount *= env.cfg.reward_discount_gamma
        error = float(info["raw_observation"]["e_current_m"])
        robot_force = np.asarray(info["robot_command_force_n"], dtype=np.float64)
        inertia_force = np.asarray(
            info["robot_inertia_force_n"], dtype=np.float64
        )
        endpoint_velocity = np.asarray(info["endpoint_velocity_mps"], dtype=np.float64)
        errors.append(error)
        force_norms.append(float(np.linalg.norm(robot_force)))
        inertia_force_norms.append(float(np.linalg.norm(inertia_force)))
        force_motion_values.append(float(info["force_motion_n"]))
        force_correction_values.append(float(info["force_correction_n"]))
        patient_interaction_force_norms.append(
            float(np.linalg.norm(info["interaction_force_n"]))
        )
        patient_active_force_norms.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        if info["endpoint_acceleration_valid"]:
            endpoint_acceleration_norms.append(
                float(
                    np.linalg.norm(
                        np.asarray(
                            info["endpoint_acceleration_mps2"],
                            dtype=np.float64,
                        )
                    )
                )
            )
        controller_acceleration_valid_count += int(
            info["controller_endpoint_acceleration_valid"]
        )
        recruitment_fractions.append(float(info["patient_recruitment_fraction"]))
        mechanical_needs.append(float(info["assistance_need_score"]))
        capacity_limited_count += int(info["patient_capacity_limited"])
        patient_support_shares.append(float(info["patient_support_share"]))
        patient_task_support_values.append(
            float(info["patient_task_support_n"])
        )
        robot_task_support_values.append(
            float(info["robot_task_support_n"])
        )
        contribution_adequate_count += int(
            info["patient_contribution_adequate"]
        )
        mechanical_qualified_count += int(
            info["mechanical_state_qualified"]
        )
        state_counts[str(info["state"])] += 1
        tracking_rewards.append(float(info["r_tracking"]))
        robot_contribution_rewards.append(
            float(info["r_robot_contribution"])
        )
        action_smoothness_rewards.append(
            float(info["r_action_smoothness"])
        )
        delta_k_values.append(float(np.mean(info["effective_delta_k"])))
        delta_d_values.append(float(np.mean(info["effective_delta_d"])))
        delta_m_values.append(float(np.mean(info["effective_delta_m"])))
        positive_work += max(0.0, float(np.dot(robot_force, endpoint_velocity))) * dt
        normalized_action = np.asarray(
            info["normalized_policy_action"], dtype=np.float64
        )
        saturated = bool(np.any(np.abs(normalized_action) >= 0.99))
        saturation_count += int(saturated)
        current_saturation_run = current_saturation_run + 1 if saturated else 0
        longest_saturation_run = max(
            longest_saturation_run, current_saturation_run
        )
        upper_boundary_counts += normalized_action >= 0.99
        lower_boundary_counts += normalized_action <= -0.99
        force_limit_count += int(info["robot_force_limited"])
        safety_events += int(info["safety_state"] not in ("normal", "clipped"))
        numerical_failure = numerical_failure or bool(terminated)
        if terminated or truncated:
            break

    return EpisodeMetrics(
        controller=controller.name,
        seed=seed,
        total_reward=reward_sum,
        discounted_total_reward=discounted_reward_sum,
        mean_error_m=float(np.mean(errors)),
        time_in_tolerance_fraction=float(np.mean(np.asarray(errors) <= tolerance_m)),
        mean_robot_force_n=float(np.mean(force_norms)),
        mean_robot_inertia_force_n=float(np.mean(inertia_force_norms)),
        mean_force_motion_n=float(np.mean(force_motion_values)),
        mean_force_correction_n=float(np.mean(force_correction_values)),
        median_abs_patient_task_component_n=float(
            np.median(
                np.concatenate(
                    [
                        np.abs(np.asarray(force_motion_values)),
                        np.abs(np.asarray(force_correction_values)),
                    ]
                )
            )
        ),
        median_patient_interaction_force_n=float(
            np.median(patient_interaction_force_norms)
        ),
        median_patient_active_endpoint_force_n=float(
            np.median(patient_active_force_norms)
        ),
        robot_force_impulse_n_s=float(np.sum(force_norms) * dt),
        positive_robot_work_j=positive_work,
        mean_endpoint_acceleration_mps2=(
            float(np.mean(endpoint_acceleration_norms))
            if endpoint_acceleration_norms
            else 0.0
        ),
        controller_acceleration_valid_fraction=float(
            controller_acceleration_valid_count / len(errors)
        ),
        mean_patient_recruitment_fraction=float(np.mean(recruitment_fractions)),
        mean_mechanical_assistance_need_score=float(
            np.mean(mechanical_needs)
        ),
        patient_capacity_limited_fraction=float(
            capacity_limited_count / len(errors)
        ),
        mean_patient_support_share=float(np.mean(patient_support_shares)),
        mean_patient_task_support_n=float(
            np.mean(patient_task_support_values)
        ),
        mean_robot_task_support_n=float(
            np.mean(robot_task_support_values)
        ),
        patient_contribution_adequate_fraction=float(
            contribution_adequate_count / len(errors)
        ),
        mechanical_state_qualified_fraction=float(
            mechanical_qualified_count / len(errors)
        ),
        mechanical_state_fractions={
            name: float(count / len(errors))
            for name, count in state_counts.items()
        },
        mean_reward_tracking=float(np.mean(tracking_rewards)),
        mean_reward_robot_contribution=float(
            np.mean(robot_contribution_rewards)
        ),
        mean_reward_action_smoothness=float(
            np.mean(action_smoothness_rewards)
        ),
        mean_delta_k=float(np.mean(delta_k_values)),
        mean_delta_d=float(np.mean(delta_d_values)),
        mean_delta_m=float(np.mean(delta_m_values)),
        action_saturation_fraction=float(saturation_count / len(errors)),
        longest_action_saturation_seconds=float(longest_saturation_run * dt),
        action_upper_boundary_fraction={
            name: float(upper_boundary_counts[index] / len(errors))
            for index, name in enumerate(env.action_contract.order)
        },
        action_lower_boundary_fraction={
            name: float(lower_boundary_counts[index] / len(errors))
            for index, name in enumerate(env.action_contract.order)
        },
        force_limit_fraction=float(force_limit_count / len(errors)),
        safety_event_count=safety_events,
        numerical_failure=numerical_failure,
    )


def evaluate_controllers(
    env_factory: Callable[[], Any],
    controllers: Iterable[Controller],
    *,
    seeds: Iterable[int],
    reset_options: Mapping[str, Any] | None = None,
) -> list[EpisodeMetrics]:
    results: list[EpisodeMetrics] = []
    for seed in seeds:
        for controller in controllers:
            env = env_factory()
            results.append(
                evaluate_episode(
                    env,
                    controller,
                    seed=int(seed),
                    reset_options=reset_options,
                )
            )
            env.close()
    return results
