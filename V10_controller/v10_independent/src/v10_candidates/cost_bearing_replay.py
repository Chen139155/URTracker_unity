"""Isolated tracking-cost action repeat and recurrent replay interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from .recurrent_sac import EpisodeSequenceReplay, RecurrentSequenceBatch
from v10_policy.simulation_paper_trace import (
    REAL_ONLY_UNAVAILABLE_FIELDS,
    SIMULATION_PAPER_TRACE_SCHEMA,
    SIMULATOR_AUDIT_ONLY_FIELDS,
    build_simulation_paper_trace_row,
)


class TrackingCostActionRepeatWrapper(gym.Wrapper):
    """Hold an action while aggregating reward and physical tracking cost."""

    def __init__(
        self,
        env: gym.Env,
        *,
        repeat_steps: int,
        micro_discount_gamma: float,
        tolerance_m: float = 0.020,
        recoverable_range_m: float = 0.050,
        record_paper_physical_trace: bool = False,
    ) -> None:
        if repeat_steps <= 0:
            raise ValueError("repeat steps must be positive")
        if not 0.0 < micro_discount_gamma <= 1.0:
            raise ValueError("micro discount gamma must lie in (0, 1]")
        if not 0.0 < tolerance_m < recoverable_range_m:
            raise ValueError("tracking thresholds must be ordered and positive")
        super().__init__(env)
        self.repeat_steps = int(repeat_steps)
        self.micro_discount_gamma = float(micro_discount_gamma)
        self.tolerance_m = float(tolerance_m)
        self.recoverable_range_m = float(recoverable_range_m)
        self.record_paper_physical_trace = bool(record_paper_physical_trace)
        self._paper_decision_index = 0

    def reset(self, **kwargs):
        self._paper_decision_index = 0
        return self.env.reset(**kwargs)

    @property
    def macro_discount_gamma(self) -> float:
        return self.micro_discount_gamma**self.repeat_steps

    def step(self, action):
        total_reward = 0.0
        discount = 1.0
        component_totals = {
            "r_tracking": 0.0,
            "r_robot_contribution": 0.0,
            "r_action_smoothness": 0.0,
        }
        tracking_cost = 0.0
        excess_above_recoverable = 0.0
        time_above_tolerance = 0.0
        tracking_violation_count = 0
        time_above_recoverable = 0.0
        robot_force_impulse = 0.0
        robot_positive_work = 0.0
        robot_force_sum = 0.0
        robot_force_maximum = 0.0
        robot_force_limit_count = 0
        tracking_error_sum = 0.0
        tracking_errors: list[float] = []
        robot_forces: list[float] = []
        endpoint_positions: list[np.ndarray] = []
        target_positions: list[np.ndarray] = []
        endpoint_velocities: list[np.ndarray] = []
        target_velocities: list[np.ndarray] = []
        task_direction_units: list[np.ndarray] = []
        interaction_forces: list[np.ndarray] = []
        robot_force_vectors: list[np.ndarray] = []
        patient_active_force_vectors: list[np.ndarray] = []
        task_support_bases: list[str] = []
        task_direction_speeds: list[float] = []
        patient_active_task_forces_signed: list[float] = []
        robot_task_forces_signed: list[float] = []
        patient_active_task_supports: list[float] = []
        robot_task_supports: list[float] = []
        patient_active_support_shares: list[float] = []
        patient_active_task_powers: list[float] = []
        robot_task_powers: list[float] = []
        patient_recruitment_fractions: list[float] = []
        patient_relative_task_demands: list[float] = []
        patient_capacity_limited: list[bool] = []
        patient_active_torque_limited: list[bool] = []
        gaze_relative_errors: list[float] = []
        gaze_attention_states: list[str] = []
        candidate_response_branches: list[str] = []
        candidate_source_sequence_indices: list[int] = []
        candidate_source_start_indices: list[int] = []
        candidate_current_source_sequence_indices: list[int] = []
        candidate_response_eligible: list[bool] = []
        candidate_response_triggered: list[bool] = []
        candidate_response_failure_reasons: list[str | None] = []
        candidate_response_times_seconds: list[float | None] = []
        candidate_event_baseline_durations_seconds: list[float | None] = []
        candidate_event_baseline_delta_ks: list[float | None] = []
        candidate_event_baseline_robot_supports_n: list[float | None] = []
        candidate_condition_elapsed_seconds: list[float] = []
        candidate_recovery_source_sequence_indices: list[int | None] = []
        candidate_recovery_source_indices: list[int | None] = []
        candidate_continuity_step_changes: list[float | None] = []
        candidate_continuity_velocity_changes: list[float | None] = []
        candidate_continuity_step_limits: list[float] = []
        candidate_continuity_velocity_limits: list[float] = []
        candidate_recovery_candidate_counts: list[int] = []
        paper_physical_trace: list[dict[str, Any]] = []
        observation: Any = None
        info: dict[str, Any] = {}
        terminated = False
        truncated = False
        executed_steps = 0
        dt = float(self.env.unwrapped.cfg.outer_dt)
        for sample_index_in_decision in range(self.repeat_steps):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total_reward += discount * float(reward)
            for name in component_totals:
                component_totals[name] += discount * float(info[name])
            error = float(info["raw_observation"]["e_current_m"])
            tracking_error_sum += error
            tracking_errors.append(error)
            force = float(
                np.linalg.norm(
                    np.asarray(info["robot_command_force_n"], dtype=np.float64)
                )
            )
            robot_forces.append(force)
            endpoint_velocity = np.asarray(
                info["endpoint_velocity_mps"], dtype=np.float64
            )
            robot_force_vector = np.asarray(
                info["robot_command_force_n"], dtype=np.float64
            )
            endpoint_positions.append(
                np.asarray(info["endpoint_position_m"], dtype=np.float64).copy()
            )
            target_positions.append(
                np.asarray(info["target_position_m"], dtype=np.float64).copy()
            )
            endpoint_velocities.append(endpoint_velocity.copy())
            target_velocities.append(
                np.asarray(info["target_velocity_mps"], dtype=np.float64).copy()
            )
            task_direction_units.append(
                np.asarray(
                    info["task_direction_unit_xy"], dtype=np.float64
                ).copy()
            )
            interaction_forces.append(
                np.asarray(info["interaction_force_n"], dtype=np.float64).copy()
            )
            robot_force_vectors.append(robot_force_vector.copy())
            patient_active_force_vectors.append(
                np.asarray(
                    info["patient_active_endpoint_force_n"], dtype=np.float64
                ).copy()
            )
            task_support_bases.append(str(info["task_support_basis"]))
            task_direction_speeds.append(
                float(info["task_direction_endpoint_speed_mps"])
            )
            patient_active_task_forces_signed.append(
                float(info["patient_active_task_force_signed_n"])
            )
            robot_task_forces_signed.append(
                float(info["robot_task_force_signed_n"])
            )
            patient_active_task_supports.append(
                float(info["patient_active_task_support_n"])
            )
            robot_task_supports.append(
                float(info["robot_instantaneous_task_support_n"])
            )
            patient_active_support_shares.append(
                float(info["patient_active_support_share"])
            )
            patient_active_task_powers.append(
                float(info["patient_active_task_power_w"])
            )
            robot_task_powers.append(float(info["robot_task_power_w"]))
            patient_recruitment_fractions.append(
                float(info["patient_recruitment_fraction"])
            )
            patient_relative_task_demands.append(
                float(info["patient_relative_task_demand"])
            )
            patient_capacity_limited.append(
                bool(info["patient_capacity_limited"])
            )
            patient_active_torque_limited.append(
                bool(info["patient_active_torque_limited"])
            )
            gaze_relative_errors.append(float(info["gaze_relative_error"]))
            gaze_attention_states.append(str(info["gaze_attention_state"]))
            if "candidate_response_branch" in info:
                candidate_response_branches.append(
                    str(info["candidate_response_branch"])
                )
                candidate_source_sequence_indices.append(
                    int(info["candidate_source_sequence_index"])
                )
                candidate_source_start_indices.append(
                    int(info["candidate_source_start_index"])
                )
                candidate_current_source_sequence_indices.append(
                    int(info["candidate_current_source_sequence_index"])
                )
                candidate_response_eligible.append(
                    bool(info["candidate_response_eligible"])
                )
                candidate_response_triggered.append(
                    bool(info["candidate_response_triggered"])
                )
                candidate_response_failure_reasons.append(
                    info["candidate_response_failure_reason"]
                )
                candidate_response_times_seconds.append(
                    info["candidate_response_time_seconds"]
                )
                candidate_event_baseline_durations_seconds.append(
                    info["candidate_event_baseline_duration_seconds"]
                )
                candidate_event_baseline_delta_ks.append(
                    info["candidate_event_baseline_delta_k"]
                )
                candidate_event_baseline_robot_supports_n.append(
                    info["candidate_event_baseline_robot_support_n"]
                )
                candidate_condition_elapsed_seconds.append(
                    float(info["candidate_condition_elapsed_seconds"])
                )
                candidate_recovery_source_sequence_indices.append(
                    info["candidate_recovery_source_sequence_index"]
                )
                candidate_recovery_source_indices.append(
                    info["candidate_recovery_source_index"]
                )
                candidate_continuity_step_changes.append(
                    info["candidate_continuity_step_change"]
                )
                candidate_continuity_velocity_changes.append(
                    info["candidate_continuity_velocity_change"]
                )
                candidate_continuity_step_limits.append(
                    float(info["candidate_continuity_step_limit"])
                )
                candidate_continuity_velocity_limits.append(
                    float(info["candidate_continuity_velocity_limit"])
                )
                candidate_recovery_candidate_counts.append(
                    int(info["candidate_recovery_candidate_count"])
                )
            if self.record_paper_physical_trace:
                paper_physical_trace.append(
                    build_simulation_paper_trace_row(
                        info,
                        decision_index=self._paper_decision_index,
                        sample_index_in_decision=sample_index_in_decision,
                        dt_seconds=dt,
                    )
                )
            tracking_cost += max(error - self.tolerance_m, 0.0) * dt
            excess_above_recoverable += max(
                error - self.recoverable_range_m, 0.0
            ) * dt
            time_above_tolerance += float(error > self.tolerance_m) * dt
            tracking_violation_count += int(error > self.tolerance_m)
            time_above_recoverable += float(error > self.recoverable_range_m) * dt
            robot_force_impulse += force * dt
            robot_positive_work += max(
                float(np.dot(robot_force_vector, endpoint_velocity)), 0.0
            ) * dt
            robot_force_sum += force
            robot_force_maximum = max(robot_force_maximum, force)
            robot_force_limit_count += int(bool(info["robot_force_limited"]))
            discount *= self.micro_discount_gamma
            executed_steps += 1
            if terminated or truncated:
                break
        result_info = dict(info)
        result_info.update(component_totals)
        result_info.update(
            {
                "macro_mean_tracking_error_m": (
                    tracking_error_sum / max(executed_steps, 1)
                ),
                "macro_tracking_error_p90_m": float(
                    np.quantile(tracking_errors, 0.90)
                ),
                "macro_tracking_errors_m": np.asarray(
                    tracking_errors, dtype=np.float64
                ),
                "macro_robot_forces_n": np.asarray(
                    robot_forces, dtype=np.float64
                ),
                "macro_endpoint_positions_m": np.asarray(
                    endpoint_positions, dtype=np.float64
                ),
                "macro_target_positions_m": np.asarray(
                    target_positions, dtype=np.float64
                ),
                "macro_endpoint_velocities_mps": np.asarray(
                    endpoint_velocities, dtype=np.float64
                ),
                "macro_target_velocities_mps": np.asarray(
                    target_velocities, dtype=np.float64
                ),
                "macro_task_direction_units_xy": np.asarray(
                    task_direction_units, dtype=np.float64
                ),
                "macro_interaction_forces_n": np.asarray(
                    interaction_forces, dtype=np.float64
                ),
                "macro_robot_force_vectors_n": np.asarray(
                    robot_force_vectors, dtype=np.float64
                ),
                "macro_patient_active_force_vectors_n": np.asarray(
                    patient_active_force_vectors, dtype=np.float64
                ),
                "macro_task_support_bases": list(task_support_bases),
                "macro_task_direction_speeds_mps": np.asarray(
                    task_direction_speeds, dtype=np.float64
                ),
                "macro_patient_active_task_forces_signed_n": np.asarray(
                    patient_active_task_forces_signed, dtype=np.float64
                ),
                "macro_robot_task_forces_signed_n": np.asarray(
                    robot_task_forces_signed, dtype=np.float64
                ),
                "macro_patient_active_task_supports_n": np.asarray(
                    patient_active_task_supports, dtype=np.float64
                ),
                "macro_robot_task_supports_n": np.asarray(
                    robot_task_supports, dtype=np.float64
                ),
                "macro_patient_active_support_shares": np.asarray(
                    patient_active_support_shares, dtype=np.float64
                ),
                "macro_patient_active_task_powers_w": np.asarray(
                    patient_active_task_powers, dtype=np.float64
                ),
                "macro_robot_task_powers_w": np.asarray(
                    robot_task_powers, dtype=np.float64
                ),
                "macro_patient_recruitment_fractions": np.asarray(
                    patient_recruitment_fractions, dtype=np.float64
                ),
                "macro_patient_relative_task_demands": np.asarray(
                    patient_relative_task_demands, dtype=np.float64
                ),
                "macro_patient_capacity_limited": np.asarray(
                    patient_capacity_limited, dtype=np.bool_
                ),
                "macro_patient_active_torque_limited": np.asarray(
                    patient_active_torque_limited, dtype=np.bool_
                ),
                "macro_gaze_relative_errors": np.asarray(
                    gaze_relative_errors, dtype=np.float64
                ),
                "macro_gaze_attention_states": list(gaze_attention_states),
                "macro_mean_tracking_cost_ratio": (
                    tracking_error_sum
                    / max(executed_steps, 1)
                    / self.tolerance_m
                ),
                "macro_tracking_violation_count": tracking_violation_count,
                "macro_fraction_above_tracking_tolerance": (
                    tracking_violation_count / max(executed_steps, 1)
                ),
                "r_total": total_reward,
                "macro_tracking_cost_m_s": tracking_cost,
                "macro_excess_above_50mm_m_s": excess_above_recoverable,
                "macro_time_above_20mm_seconds": time_above_tolerance,
                "macro_time_above_50mm_seconds": time_above_recoverable,
                "macro_robot_force_impulse_n_s": robot_force_impulse,
                "macro_robot_positive_work_j": robot_positive_work,
                "macro_patient_active_task_support_impulse_n_s": float(
                    np.sum(patient_active_task_supports) * dt
                ),
                "macro_robot_task_support_impulse_n_s": float(
                    np.sum(robot_task_supports) * dt
                ),
                "macro_patient_active_task_positive_work_j": float(
                    np.sum(patient_active_task_powers) * dt
                ),
                "macro_robot_task_positive_work_j": float(
                    np.sum(robot_task_powers) * dt
                ),
                "macro_mean_robot_force_n": (
                    robot_force_sum / max(executed_steps, 1)
                ),
                "macro_maximum_robot_force_n": robot_force_maximum,
                "macro_robot_force_limit_count": robot_force_limit_count,
                "macro_executed_outer_steps": executed_steps,
                "macro_requested_outer_steps": self.repeat_steps,
                "macro_discount_to_next_state": (
                    self.micro_discount_gamma**executed_steps
                ),
            }
        )
        if self.record_paper_physical_trace:
            result_info.update(
                {
                    "macro_paper_physical_trace": paper_physical_trace,
                    "simulation_paper_trace_schema": (
                        SIMULATION_PAPER_TRACE_SCHEMA
                    ),
                    "simulation_audit_only_fields": list(
                        SIMULATOR_AUDIT_ONLY_FIELDS
                    ),
                    "real_only_unavailable_fields": list(
                        REAL_ONLY_UNAVAILABLE_FIELDS
                    ),
                }
            )
        if candidate_response_branches:
            result_info.update(
                {
                    "macro_candidate_response_branches": candidate_response_branches,
                    "macro_candidate_source_sequence_indices": np.asarray(
                        candidate_source_sequence_indices, dtype=np.int64
                    ),
                    "macro_candidate_source_start_indices": np.asarray(
                        candidate_source_start_indices, dtype=np.int64
                    ),
                    "macro_candidate_current_source_sequence_indices": np.asarray(
                        candidate_current_source_sequence_indices, dtype=np.int64
                    ),
                    "macro_candidate_response_eligible": np.asarray(
                        candidate_response_eligible, dtype=np.bool_
                    ),
                    "macro_candidate_response_triggered": np.asarray(
                        candidate_response_triggered, dtype=np.bool_
                    ),
                    "macro_candidate_response_failure_reasons": (
                        candidate_response_failure_reasons
                    ),
                    "macro_candidate_response_times_seconds": (
                        candidate_response_times_seconds
                    ),
                    "macro_candidate_event_baseline_durations_seconds": (
                        candidate_event_baseline_durations_seconds
                    ),
                    "macro_candidate_event_baseline_delta_ks": (
                        candidate_event_baseline_delta_ks
                    ),
                    "macro_candidate_event_baseline_robot_supports_n": (
                        candidate_event_baseline_robot_supports_n
                    ),
                    "macro_candidate_condition_elapsed_seconds": np.asarray(
                        candidate_condition_elapsed_seconds, dtype=np.float64
                    ),
                    "macro_candidate_recovery_source_sequence_indices": (
                        candidate_recovery_source_sequence_indices
                    ),
                    "macro_candidate_recovery_source_indices": (
                        candidate_recovery_source_indices
                    ),
                    "macro_candidate_continuity_step_changes": (
                        candidate_continuity_step_changes
                    ),
                    "macro_candidate_continuity_velocity_changes": (
                        candidate_continuity_velocity_changes
                    ),
                    "macro_candidate_continuity_step_limits": np.asarray(
                        candidate_continuity_step_limits, dtype=np.float64
                    ),
                    "macro_candidate_continuity_velocity_limits": np.asarray(
                        candidate_continuity_velocity_limits, dtype=np.float64
                    ),
                    "macro_candidate_recovery_candidate_counts": np.asarray(
                        candidate_recovery_candidate_counts, dtype=np.int64
                    ),
                }
            )
        self._paper_decision_index += 1
        return observation, total_reward, terminated, truncated, result_info

    @property
    def cfg(self):
        return self.env.unwrapped.cfg

    @property
    def action_contract(self):
        return self.env.unwrapped.action_contract

    @property
    def observation_contract(self):
        return self.env.unwrapped.observation_contract


@dataclass(frozen=True)
class CostBearingRecurrentSequenceBatch(RecurrentSequenceBatch):
    tracking_costs: np.ndarray

    def tensors(self, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        tensors = super().tensors(device)
        tensors["tracking_costs"] = torch.as_tensor(
            self.tracking_costs, dtype=torch.float32, device=device
        )
        return tensors


class CostBearingEpisodeSequenceReplay(EpisodeSequenceReplay):
    """Episode-owned recurrent replay with one physical cost per transition."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._tracking_costs: dict[str, np.ndarray] = {}

    def add_episode(
        self,
        *,
        tracking_costs: np.ndarray,
        **kwargs: Any,
    ) -> None:
        session_id = str(kwargs.get("session_id", ""))
        costs = np.asarray(tracking_costs, dtype=np.float64)
        if costs.shape != (self.expected_episode_steps,):
            raise ValueError(
                f"tracking_costs must have shape {(self.expected_episode_steps,)}"
            )
        if not np.all(np.isfinite(costs)) or np.any(costs < 0.0):
            raise ValueError("tracking costs must be finite and nonnegative")
        super().add_episode(**kwargs)
        self._tracking_costs[session_id] = costs.copy()

    def sample(self, batch_size: int) -> CostBearingRecurrentSequenceBatch:
        base = super().sample(batch_size)
        costs = np.stack(
            [
                self._tracking_costs[session_id][indices]
                for session_id, indices in zip(
                    base.session_ids, base.decision_indices, strict=True
                )
            ]
        )
        return CostBearingRecurrentSequenceBatch(
            observations=base.observations,
            previous_actions=base.previous_actions,
            commanded_actions=base.commanded_actions,
            executed_actions=base.executed_actions,
            rewards=base.rewards,
            reward_components=base.reward_components,
            terminated=base.terminated,
            truncated=base.truncated,
            bootstrap_mask=base.bootstrap_mask,
            loss_mask=base.loss_mask,
            decision_indices=base.decision_indices,
            session_ids=base.session_ids,
            scenario_group_ids=base.scenario_group_ids,
            tracking_costs=costs,
        )
