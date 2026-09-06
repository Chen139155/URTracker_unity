"""Collect the current-contract 72-scenario reference cost-to-go dataset."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.controllers import RuleAANController  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
REFERENCE_REPORT = ROOT / "reports" / "E1_TRAINING_TRACKING_REFERENCE_AUDIT.json"
CONTRACT = ROOT / "docs" / "V10_TRAINING_REFERENCE_COST_TO_GO_COLLECTION_CONTRACT.md"
DATASET = ROOT / "reports" / "E1_TRAINING_REFERENCE_COST_TO_GO_DATASET.npz"
REPORT = ROOT / "reports" / "E1_TRAINING_REFERENCE_COST_TO_GO_COLLECTION.json"
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _trace_row(
    info: dict[str, Any],
    action: np.ndarray,
    requested_residual: np.ndarray,
    decision_index: int,
    dt_seconds: float,
) -> dict[str, Any]:
    raw = info["raw_observation"]
    endpoint_velocity = np.asarray(info["endpoint_velocity_mps"], dtype=np.float64)
    robot_force = np.asarray(info["robot_command_force_n"], dtype=np.float64)
    power = float(np.dot(robot_force, endpoint_velocity))
    return {
        "time_seconds": float(info["time_seconds"]),
        "step_index": int(info["step_index"]),
        "decision_index": int(decision_index),
        "target_position_m": np.asarray(info["target_position_m"], dtype=np.float64),
        "target_velocity_mps": np.asarray(info["target_velocity_mps"], dtype=np.float64),
        "target_acceleration_mps2": np.asarray(info["target_acceleration_mps2"], dtype=np.float64),
        "endpoint_position_m": np.asarray(info["endpoint_position_m"], dtype=np.float64),
        "endpoint_velocity_mps": endpoint_velocity,
        "endpoint_acceleration_mps2": np.asarray(info["endpoint_acceleration_mps2"], dtype=np.float64),
        "interaction_force_n": np.asarray(info["interaction_force_n"], dtype=np.float64),
        "force_motion_n": float(info["force_motion_n"]),
        "force_correction_n": float(info["force_correction_n"]),
        "patient_active_endpoint_force_n": np.asarray(info["patient_active_endpoint_force_n"], dtype=np.float64),
        "patient_passive_endpoint_force_n": np.asarray(info["patient_passive_endpoint_force_n"], dtype=np.float64),
        "patient_active_task_support_n": float(info["patient_active_task_support_n"]),
        "robot_position_force_n": np.asarray(info["robot_position_force_n"], dtype=np.float64),
        "robot_damping_force_n": np.asarray(info["robot_damping_force_n"], dtype=np.float64),
        "robot_inertia_force_n": np.asarray(info["robot_inertia_force_n"], dtype=np.float64),
        "robot_pre_limit_force_n": np.asarray(info["robot_pre_limit_force_n"], dtype=np.float64),
        "robot_command_force_n": robot_force,
        "robot_force_motion_n": float(info["robot_force_motion_n"]),
        "robot_positive_power_w": max(power, 0.0),
        "policy_action": np.asarray(info["policy_action"], dtype=np.float64),
        "normalized_policy_action": np.asarray(info["normalized_policy_action"], dtype=np.float64),
        "applied_k": np.asarray(info["applied_k"], dtype=np.float64),
        "applied_d": np.asarray(info["applied_d"], dtype=np.float64),
        "applied_m": np.asarray(info["applied_m"], dtype=np.float64),
        "safety_state": str(info["safety_state"]),
        "safety_trigger_reason": str(info["safety_trigger_reason"]),
        "policy_command_suppressed": bool(info["policy_command_suppressed"]),
        "gaze_error_xy_task": np.asarray(info["gaze_error_xy_task"], dtype=np.float64),
        "gaze_radial_error_task": float(info["gaze_radial_error_task"]),
        "gaze_relative_error": float(info["gaze_relative_error"]),
        "gaze_burst_occurred": bool(info["gaze_burst_occurred"]),
        "gaze_attention_level": float(info["gaze_attention_level"]),
        "gaze_engagement_level": float(info["gaze_engagement_level"]),
        "gaze_trial_progress": float(info["gaze_trial_progress"]),
        "gaze_attention_state": str(info["gaze_attention_state"]),
        "gaze_sample_updated": bool(info["gaze_sample_updated"]),
        "gaze_source_sequence_index": int(info["gaze_source_sequence_index"]),
        "gaze_source_start_index": int(info["gaze_source_start_index"]),
        "gaze_source_sample_index": int(info["gaze_source_sample_index"]),
        "gaze_deviation_event_onset": bool(info["gaze_deviation_event_onset"]),
        "gaze_deviation_event_recovery": bool(info["gaze_deviation_event_recovery"]),
        "gaze_event_elapsed_seconds": float(info["gaze_event_elapsed_seconds"]),
        "gaze_event_remaining_seconds": float(info["gaze_event_remaining_seconds"]),
        "gaze_motor_activation": float(info["gaze_motor_activation"]),
        "gaze_motor_target_offset_xy_m": np.asarray(info["gaze_motor_target_offset_xy_m"], dtype=np.float64),
        "gaze_motor_patient_disturbance_xy_n": np.asarray(info["gaze_motor_patient_disturbance_xy_n"], dtype=np.float64),
        "patient_recruitment_fraction": float(info["patient_recruitment_fraction"]),
        "patient_relative_task_demand": float(info["patient_relative_task_demand"]),
        "patient_capacity_limited": bool(info["patient_capacity_limited"]),
        "patient_active_torque_limited": bool(info["patient_active_torque_limited"]),
        "robot_force_limited": bool(info["robot_force_limited"]),
        "r_total": float(info["r_total"]),
        "r_tracking": float(info["r_tracking"]),
        "r_robot_contribution": float(info["r_robot_contribution"]),
        "r_action_smoothness": float(info["r_action_smoothness"]),
        "tracking_error_m": float(raw["e_current_m"]),
        "tracking_cost_m_s": max(float(raw["e_current_m"]) - TOLERANCE_M, 0.0) * dt_seconds,
        "time_above_20mm_seconds": float(float(raw["e_current_m"]) > TOLERANCE_M) * dt_seconds,
        "time_above_50mm_seconds": float(float(raw["e_current_m"]) > RECOVERABLE_M) * dt_seconds,
        "robot_force_n": float(np.linalg.norm(robot_force)),
        "robot_force_impulse_n_s": float(np.linalg.norm(robot_force)) * dt_seconds,
        "robot_positive_work_j": max(power, 0.0) * dt_seconds,
        "requested_action": np.asarray(action, dtype=np.float64),
        "requested_residual": requested_residual,
    }


def _stack_trace(traces: list[list[dict[str, Any]]]) -> dict[str, np.ndarray]:
    fields = sorted(traces[0][0])
    result: dict[str, np.ndarray] = {}
    for field in fields:
        rows = [[step[field] for step in episode] for episode in traces]
        result[f"physical_{field}"] = np.asarray(rows)
    return result


def _reverse_cumulative(values: np.ndarray) -> np.ndarray:
    return np.cumsum(values[..., ::-1], axis=-1)[..., ::-1]


def _trace_is_finite(trace: list[dict[str, Any]]) -> bool:
    for row in trace:
        for value in row.values():
            if isinstance(value, (str, bool, np.bool_)):
                continue
            if not np.all(np.isfinite(np.asarray(value))):
                return False
    return True


def _gaze_trace_is_consistent(arrays: dict[str, np.ndarray]) -> bool:
    xy = arrays["physical_gaze_error_xy_task"]
    radial = arrays["physical_gaze_radial_error_task"]
    updated = arrays["physical_gaze_sample_updated"]
    sequence = arrays["physical_gaze_source_sequence_index"]
    start = arrays["physical_gaze_source_start_index"]
    sample = arrays["physical_gaze_source_sample_index"]
    if not np.allclose(np.linalg.norm(xy, axis=-1), radial, rtol=0.0, atol=1e-12):
        return False
    for episode_index in range(sample.shape[0]):
        for step_index in range(1, sample.shape[1]):
            same_segment = (
                sequence[episode_index, step_index]
                == sequence[episode_index, step_index - 1]
                and start[episode_index, step_index]
                == start[episode_index, step_index - 1]
            )
            if not updated[episode_index, step_index]:
                if not same_segment or sample[episode_index, step_index] != sample[episode_index, step_index - 1]:
                    return False
            else:
                contiguous_update = (
                    same_segment
                    and sample[episode_index, step_index]
                    == sample[episode_index, step_index - 1] + 1
                )
                segment_restart = (
                    sample[episode_index, step_index]
                    == start[episode_index, step_index]
                    and (
                        not same_segment
                        or sample[episode_index, step_index]
                        <= sample[episode_index, step_index - 1]
                    )
                )
                if not contiguous_update and not segment_restart:
                    return False
    return True


def _remaining_costs_are_consistent(arrays: dict[str, np.ndarray]) -> bool:
    pairs = (
        ("decision_tracking_cost_m_s", "reference_tracking_cost_to_go_m_s"),
        ("decision_time_above_20mm_seconds", "reference_time_above_20mm_to_go_seconds"),
        ("decision_time_above_50mm_seconds", "reference_time_above_50mm_to_go_seconds"),
        ("decision_robot_force_impulse_n_s", "reference_robot_force_impulse_to_go_n_s"),
        ("decision_robot_positive_work_j", "reference_robot_positive_work_to_go_j"),
    )
    for decision_name, remaining_name in pairs:
        decision_values = arrays[decision_name]
        remaining_values = arrays[remaining_name]
        if not (
            np.all(np.isfinite(decision_values))
            and np.all(np.isfinite(remaining_values))
            and np.all(decision_values >= 0.0)
            and np.all(remaining_values >= 0.0)
            and np.allclose(remaining_values[:, 0], np.sum(decision_values, axis=1))
            and np.allclose(remaining_values[:, -1], decision_values[:, -1])
        ):
            return False
    return True


def _constant_action(env: Any, residual: float) -> np.ndarray:
    return env.unwrapped.action_contract.residual_to_normalized([residual]).astype(np.float32)


def _run(config: V10EnvConfig, reference: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scenarios = pilot._training_scenarios()
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    by_scenario = {int(row["scenario_id"]): row for row in reference["reference_rows"]}
    source_episode_by_controller_and_scenario = {
        (str(controller["name"]), int(episode["scenario_id"])): episode
        for controller in reference["controllers"]
        for episode in controller["episodes"]
    }
    repeat_steps = decision_repeat_steps(config)
    decision_total = decisions_per_episode(config)
    physical_traces: list[list[dict[str, Any]]] = []
    observations: list[np.ndarray] = []
    next_observations: list[np.ndarray] = []
    commanded_actions: list[np.ndarray] = []
    executed_actions: list[np.ndarray] = []
    rewards: list[np.ndarray] = []
    reward_components: list[np.ndarray] = []
    terminated_rows: list[np.ndarray] = []
    truncated_rows: list[np.ndarray] = []
    macro_costs: list[np.ndarray] = []
    macro_time20: list[np.ndarray] = []
    macro_time50: list[np.ndarray] = []
    macro_impulses: list[np.ndarray] = []
    macro_work: list[np.ndarray] = []
    summary_rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=pilot.TRAIN_SCHEDULER_SEED if episode_index == 0 else None
            )
            scenario_id = int(reset_info["training_scenario_id"])
            selected = by_scenario[scenario_id]
            controller_name = str(selected["selected_controller"])
            source_episode = source_episode_by_controller_and_scenario[
                (controller_name, scenario_id)
            ]
            rule = RuleAANController(env.unwrapped.action_contract) if controller_name == "rule_aan" else None
            if rule is not None:
                rule.reset()
            physical_episode: list[dict[str, Any]] = []
            episode_obs = [np.asarray(observation, dtype=np.float64)]
            episode_next: list[np.ndarray] = []
            episode_commands: list[np.ndarray] = []
            episode_executed: list[np.ndarray] = []
            episode_rewards: list[float] = []
            episode_components: list[list[float]] = []
            episode_terminated: list[bool] = []
            episode_truncated: list[bool] = []
            episode_cost: list[float] = []
            episode_t20: list[float] = []
            episode_t50: list[float] = []
            episode_impulse: list[float] = []
            episode_work: list[float] = []
            terminated = False
            truncated = False
            decision_info = reset_info
            for decision_index in range(decision_total):
                if controller_name == "high_assistance_plus_one":
                    action = _constant_action(env, 1.0)
                elif controller_name == "base_impedance_zero":
                    action = _constant_action(env, 0.0)
                elif controller_name == "rule_aan":
                    action = np.asarray(rule.predict(observation, decision_info), dtype=np.float32)
                else:
                    raise ValueError(f"unknown reference controller {controller_name}")
                requested_residual = env.unwrapped.action_contract.normalized_to_residual(action)
                episode_commands.append(np.asarray(action, dtype=np.float64))
                macro_reward = 0.0
                macro_components = np.zeros(3, dtype=np.float64)
                discount = 1.0
                cost = t20 = t50 = impulse = work = 0.0
                for _ in range(repeat_steps):
                    observation, reward, terminated, truncated, info = env.step(action)
                    physical_episode.append(
                        _trace_row(
                            info,
                            action,
                            requested_residual,
                            decision_index,
                            config.outer_dt,
                        )
                    )
                    error = float(info["raw_observation"]["e_current_m"])
                    force = float(np.linalg.norm(info["robot_command_force_n"]))
                    velocity = np.asarray(info["endpoint_velocity_mps"], dtype=np.float64)
                    force_vector = np.asarray(info["robot_command_force_n"], dtype=np.float64)
                    macro_reward += discount * float(reward)
                    macro_components += discount * np.asarray(
                        [info["r_tracking"], info["r_robot_contribution"], info["r_action_smoothness"]],
                        dtype=np.float64,
                    )
                    cost += max(error - TOLERANCE_M, 0.0) * config.outer_dt
                    t20 += float(error > TOLERANCE_M) * config.outer_dt
                    t50 += float(error > RECOVERABLE_M) * config.outer_dt
                    impulse += force * config.outer_dt
                    work += max(float(np.dot(force_vector, velocity)), 0.0) * config.outer_dt
                    discount *= config.reward_discount_gamma
                    if terminated or truncated:
                        break
                episode_next.append(np.asarray(observation, dtype=np.float64))
                episode_obs.append(np.asarray(observation, dtype=np.float64))
                episode_executed.append(np.asarray(info["normalized_policy_action"], dtype=np.float64))
                episode_rewards.append(macro_reward)
                episode_components.append(macro_components.tolist())
                episode_terminated.append(bool(terminated))
                episode_truncated.append(bool(truncated))
                episode_cost.append(cost)
                episode_t20.append(t20)
                episode_t50.append(t50)
                episode_impulse.append(impulse)
                episode_work.append(work)
                decision_info = info
                if terminated or truncated:
                    break
            if len(episode_rewards) != decision_total or len(physical_episode) != config.max_steps:
                raise RuntimeError(f"incomplete scenario {scenario_id}")
            expected_provenance = tuple(
                reset_info[name]
                for name in (
                    "training_scenario_id", "training_scenario_group_id",
                    "training_schedule_epoch", "training_declared_scenario_seed",
                    "training_episode_seed", "training_gaze_source_sequence_index",
                    "training_gaze_source_start_index",
                )
            )
            actual_provenance = tuple(
                source_episode[name]
                for name in (
                    "scenario_id", "scenario_group_id", "schedule_epoch",
                    "declared_scenario_seed", "episode_seed",
                    "gaze_source_sequence_index", "gaze_source_start_index",
                )
            )
            if expected_provenance != actual_provenance:
                raise RuntimeError(f"provenance mismatch for scenario {scenario_id}")
            physical_traces.append(physical_episode)
            observations.append(np.asarray(episode_obs, dtype=np.float64))
            next_observations.append(np.asarray(episode_next, dtype=np.float64))
            commanded_actions.append(np.asarray(episode_commands, dtype=np.float64))
            executed_actions.append(np.asarray(episode_executed, dtype=np.float64))
            rewards.append(np.asarray(episode_rewards, dtype=np.float64))
            reward_components.append(np.asarray(episode_components, dtype=np.float64))
            terminated_rows.append(np.asarray(episode_terminated, dtype=bool))
            truncated_rows.append(np.asarray(episode_truncated, dtype=bool))
            macro_costs.append(np.asarray(episode_cost, dtype=np.float64))
            macro_time20.append(np.asarray(episode_t20, dtype=np.float64))
            macro_time50.append(np.asarray(episode_t50, dtype=np.float64))
            macro_impulses.append(np.asarray(episode_impulse, dtype=np.float64))
            macro_work.append(np.asarray(episode_work, dtype=np.float64))
            errors = np.asarray(
                [row["tracking_error_m"] for row in physical_episode],
                dtype=np.float64,
            )
            robot_forces = np.asarray(
                [row["robot_force_n"] for row in physical_episode],
                dtype=np.float64,
            )
            summary_rows.append(
                {
                    "scenario_id": scenario_id,
                    "scenario_group_id": int(reset_info["training_scenario_group_id"]),
                    "schedule_epoch": int(reset_info["training_schedule_epoch"]),
                    "declared_scenario_seed": int(
                        reset_info["training_declared_scenario_seed"]
                    ),
                    "episode_seed": int(reset_info["training_episode_seed"]),
                    "gaze_source_sequence_index": int(
                        reset_info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        reset_info["training_gaze_source_start_index"]
                    ),
                    "ability": float(reset_info["episode_initial_ability"]),
                    "response_branch": str(reset_info["training_response_branch"]),
                    "initial_phase_rad": float(reset_info["initial_phase_rad"]),
                    "trajectory_period_seconds": float(
                        reset_info["trajectory_period_seconds"]
                    ),
                    "selected_controller": controller_name,
                    "episode_return": float(np.sum(episode_rewards)),
                    "tracking_cost_m_s": float(np.sum(episode_cost)),
                    "integrated_excess_above_20mm_m_s": float(
                        np.sum(np.maximum(errors - TOLERANCE_M, 0.0))
                        * config.outer_dt
                    ),
                    "integrated_excess_above_50mm_m_s": float(
                        np.sum(np.maximum(errors - RECOVERABLE_M, 0.0))
                        * config.outer_dt
                    ),
                    "time_above_20mm_seconds": float(np.sum(episode_t20)),
                    "time_above_50mm_seconds": float(np.sum(episode_t50)),
                    "physical_mean_tracking_error_m": float(np.mean(errors)),
                    "physical_rms_tracking_error_m": float(
                        np.sqrt(np.mean(errors**2))
                    ),
                    "physical_maximum_tracking_error_m": float(np.max(errors)),
                    "physical_mean_robot_force_n": float(np.mean(robot_forces)),
                    "robot_force_impulse_n_s": float(np.sum(episode_impulse)),
                    "robot_positive_work_j": float(np.sum(episode_work)),
                    "robot_force_limit_count": int(
                        sum(bool(row["robot_force_limited"]) for row in physical_episode)
                    ),
                    "all_finite": _trace_is_finite(physical_episode),
                }
            )
    finally:
        env.close()
    cost_array = np.stack(macro_costs)
    time20_array = np.stack(macro_time20)
    time50_array = np.stack(macro_time50)
    impulse_array = np.stack(macro_impulses)
    work_array = np.stack(macro_work)
    arrays = {
        "decision_observations": np.stack(observations),
        "decision_next_observations": np.stack(next_observations),
        "decision_commanded_actions": np.stack(commanded_actions),
        "decision_executed_actions": np.stack(executed_actions),
        "decision_rewards": np.stack(rewards),
        "decision_reward_components": np.stack(reward_components),
        "decision_terminated": np.stack(terminated_rows),
        "decision_truncated": np.stack(truncated_rows),
        "decision_tracking_cost_m_s": cost_array,
        "decision_time_above_20mm_seconds": time20_array,
        "decision_time_above_50mm_seconds": time50_array,
        "decision_robot_force_impulse_n_s": impulse_array,
        "decision_robot_positive_work_j": work_array,
        "reference_tracking_cost_to_go_m_s": _reverse_cumulative(cost_array),
        "reference_time_above_20mm_to_go_seconds": _reverse_cumulative(time20_array),
        "reference_time_above_50mm_to_go_seconds": _reverse_cumulative(time50_array),
        "reference_robot_force_impulse_to_go_n_s": _reverse_cumulative(impulse_array),
        "reference_robot_positive_work_to_go_j": _reverse_cumulative(work_array),
        "scenario_ids": np.asarray([row["scenario_id"] for row in summary_rows], dtype=np.int64),
        "selected_controller": np.asarray([row["selected_controller"] for row in summary_rows]),
    }
    arrays.update(_stack_trace(physical_traces))
    return arrays, {
        "summary_rows": summary_rows,
        "scenario_count": len(summary_rows),
        "decision_count": decision_total,
        "physical_step_count": int(config.max_steps),
    }


def preflight() -> dict[str, Any]:
    reference = (
        json.loads(REFERENCE_REPORT.read_text(encoding="utf-8"))
        if REFERENCE_REPORT.exists()
        else {}
    )
    source_keys = {
        (str(controller["name"]), int(episode["scenario_id"]))
        for controller in reference.get("controllers", [])
        for episode in controller.get("episodes", [])
    }
    selected_source_rows_present = all(
        (str(row["selected_controller"]), int(row["scenario_id"])) in source_keys
        for row in reference.get("reference_rows", [])
    )
    return {
        "reference_report_exists": REFERENCE_REPORT.exists(),
        "reference_report_all_gates_passed": bool(reference.get("all_integrity_gates_passed")),
        "reference_scenario_count": len(reference.get("reference_rows", [])),
        "selected_source_rows_present": selected_source_rows_present,
        "dataset_absent": not DATASET.exists(),
        "report_absent": not REPORT.exists(),
        "network_updates": 0,
    }


def _reference_metrics_reproduced(
    summary_rows: list[dict[str, Any]],
    reference: dict[str, Any],
    *,
    atol: float = 1e-10,
) -> tuple[bool, float]:
    fields = (
        "time_above_50mm_seconds",
        "integrated_excess_above_50mm_m_s",
        "integrated_excess_above_20mm_m_s",
        "time_above_20mm_seconds",
        "physical_mean_tracking_error_m",
        "physical_rms_tracking_error_m",
        "physical_maximum_tracking_error_m",
        "robot_force_impulse_n_s",
        "episode_return",
        "physical_mean_robot_force_n",
    )
    by_scenario = {
        int(row["scenario_id"]): row["selected_metrics"]
        for row in reference["reference_rows"]
    }
    maximum_error = 0.0
    for row in summary_rows:
        expected = by_scenario[int(row["scenario_id"])]
        for field in fields:
            error = abs(float(row[field]) - float(expected[field]))
            maximum_error = max(maximum_error, error)
            if not np.isclose(row[field], expected[field], rtol=0.0, atol=atol):
                return False, maximum_error
    return True, maximum_error


def run() -> dict[str, Any]:
    if DATASET.exists() or REPORT.exists():
        raise FileExistsError("cost-to-go artifact already exists; refusing to overwrite")
    reference = json.loads(REFERENCE_REPORT.read_text(encoding="utf-8"))
    if not reference.get("all_integrity_gates_passed") or len(reference.get("reference_rows", [])) != 72:
        raise RuntimeError("existing reference report is not eligible")
    config = V10EnvConfig.from_yaml(CONFIG)
    started = time.perf_counter()
    arrays, metadata = _run(config, reference)
    reproduced, maximum_reproduction_error = _reference_metrics_reproduced(
        metadata["summary_rows"], reference
    )
    decision_index_expected = np.repeat(
        np.arange(metadata["decision_count"]),
        metadata["physical_step_count"] // metadata["decision_count"],
    )
    integrity_gates = {
        "exact_72_episodes": metadata["scenario_count"] == 72,
        "exact_50_decisions": metadata["decision_count"] == 50,
        "exact_1250_physical_steps": metadata["physical_step_count"] == 1250,
        "exact_51_ordered_observations": arrays["decision_observations"].shape[1] == 51,
        "all_episode_summaries_finite": all(
            row["all_finite"] for row in metadata["summary_rows"]
        ),
        "all_remaining_costs_finite_nonnegative_and_consistent": (
            _remaining_costs_are_consistent(arrays)
        ),
        "physical_decision_indices_ordered": bool(
            np.all(arrays["physical_decision_index"] == decision_index_expected)
        ),
        "gaze_magnitude_and_source_indices_consistent": _gaze_trace_is_consistent(arrays),
        "reference_episode_summaries_reproduced": reproduced,
        "zero_robot_force_limit_events": all(
            row["robot_force_limit_count"] == 0
            for row in metadata["summary_rows"]
        ),
        "zero_network_updates": True,
    }
    if not all(integrity_gates.values()):
        failed = [name for name, passed in integrity_gates.items() if not passed]
        raise RuntimeError(f"collection integrity gates failed: {failed}")
    np.savez_compressed(DATASET, **arrays)
    source_paths = [CONFIG, REFERENCE_REPORT, CONTRACT, Path(__file__), ROOT / "src" / "v10_env" / "env.py", ROOT / "src" / "v10_env" / "gaze_generator.py", ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py", ROOT / "src" / "v10_candidates" / "cost_bearing_replay.py"]
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "selected 72 training reference controllers with physical traces and decision cost-to-go",
        "network_updates": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "sac_updates": 0,
        "dataset": str(DATASET.resolve()),
        "dataset_sha256": _sha256(DATASET),
        "metadata": metadata,
        "maximum_reference_reproduction_absolute_error": maximum_reproduction_error,
        "integrity_gates": integrity_gates,
        "source_hashes": {str(path.resolve()): _sha256(path) for path in source_paths},
    }
    report["all_integrity_gates_passed"] = bool(all(report["integrity_gates"].values()))
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    result = preflight() if args.preflight else run()
    print(json.dumps(result if args.preflight else {"report": str(REPORT), "dataset": str(DATASET), "all_integrity_gates_passed": result["all_integrity_gates_passed"]}, indent=2, ensure_ascii=True))
    preflight_passed = (
        result["reference_report_exists"]
        and result["reference_report_all_gates_passed"]
        and result["reference_scenario_count"] == 72
        and result["selected_source_rows_present"]
        and result["dataset_absent"]
        and result["report_absent"]
        and result["network_updates"] == 0
    ) if args.preflight else False
    return 0 if (preflight_passed if args.preflight else result["all_integrity_gates_passed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
