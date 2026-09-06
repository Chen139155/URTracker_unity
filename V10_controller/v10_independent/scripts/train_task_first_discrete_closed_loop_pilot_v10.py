"""Run the approved task-first eight-action closed-loop learning pilot."""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    action_conditioned_training_scenarios,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import (  # noqa: E402
    TaskFirstDiscreteSAC,
    TaskFirstHistoryTransitionReplay,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.assist_as_needed_objective import session_outcome  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)
from v10_policy.simulation_paper_trace import (  # noqa: E402
    SIMULATION_PAPER_TRACE_SCHEMA,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
CONTRACT = (
    ROOT / "docs" / "V10_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT_CONTRACT.md"
)
REPORT = ROOT / "reports" / "E1_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.json"
MODEL = ROOT / "reports" / "E1_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.model.pt"
TRAINING_CHECKPOINT = (
    ROOT
    / "reports"
    / "E1_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.training_checkpoint.pt"
)
TRAIN_SEED = 2026080851
TRAIN_SCHEDULER_SEED = 2026080852
VALIDATION_SCHEDULER_SEED = 2026080853
TRAIN_SCENARIO_NAMESPACE = 2026080854
VALIDATION_SCENARIO_NAMESPACE = 2026080855
BRANCH_SCHEDULER_SEED = 2026080856
BRANCH_SCENARIO_NAMESPACE = 2026080857
TRAIN_EPISODES = 16
WARMUP_EPISODES = 4
UPDATES_PER_EPISODE = 20
VALIDATION_EPISODES = 4
HISTORY_STEPS = 8
BATCH_SIZE = 64
RESIDUAL_GRID = np.asarray(
    [-0.80, -0.60, -0.40, -0.20, 0.00, 0.50, 1.00, 1.20],
    dtype=np.float64,
)
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050
LOOKAHEAD_DECISIONS = 4
PAPER_AAN_TRACE_SCHEMA = "1.0-task-qualified-patient-contribution"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scenario(seed_namespace: int, initial_tracking_error_m: float):
    return action_conditioned_training_scenarios(
        abilities=(0.20,),
        response_branches=(PatientResponseBranch.CHALLENGE_RESPONSIVE,),
        phases_rad=(0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
        periods_seconds=(8.0,),
        initial_tracking_error_m=initial_tracking_error_m,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=seed_namespace,
    )


def _env(
    config: V10EnvConfig,
    *,
    scheduler_seed: int,
    seed_namespace: int,
    gaze_trials: set[int],
    record_paper_physical_trace: bool = False,
):
    base = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=_scenario(seed_namespace, config.trajectory.radius_m),
        allowed_gaze_trials=gaze_trials,
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        base,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision,
            repeat_steps,
        ),
        record_paper_physical_trace=record_paper_physical_trace,
    )


def _normalized_grid(config: V10EnvConfig) -> np.ndarray:
    contract = ActionContract(config.action_profile)
    registered = np.asarray(contract.calibration_residual_grid, dtype=np.float64)
    if not np.array_equal(registered, RESIDUAL_GRID):
        raise RuntimeError("registered calibration grid is not the approved eight actions")
    return np.stack(
        [
            contract.residual_to_normalized([residual]).astype(np.float32)
            for residual in RESIDUAL_GRID
        ]
    )


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().cpu().clone() for parameter in module.parameters()]


def _maximum_change(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    return float(
        max(
            torch.max(torch.abs(old - new.detach().cpu())).item()
            for old, new in zip(before, module.parameters(), strict=True)
        )
    )


_PAPER_TRACE_FLOAT_FIELDS = (
    "tracking_error_trace_m",
    "robot_force_trace_n",
    "task_direction_speed_trace_mps",
    "patient_active_task_force_signed_trace_n",
    "robot_task_force_signed_trace_n",
    "patient_active_task_support_trace_n",
    "robot_task_support_trace_n",
    "patient_active_support_share_trace",
    "patient_active_task_power_trace_w",
    "robot_task_power_trace_w",
    "patient_recruitment_fraction_trace",
    "patient_relative_task_demand_trace",
    "gaze_relative_error_trace",
)


def _flatten_trace(
    decision_trace: list[dict[str, Any]], field: str, *, dtype: Any = np.float64
) -> np.ndarray:
    values = [np.asarray(row[field], dtype=dtype) for row in decision_trace]
    if not values:
        return np.asarray([], dtype=dtype)
    return np.concatenate(values)


def _paper_phase_metrics(
    *,
    errors: np.ndarray,
    patient_support: np.ndarray,
    robot_support: np.ndarray,
    patient_power: np.ndarray,
    robot_power: np.ndarray,
    support_share: np.ndarray,
    recruitment: np.ndarray,
    relative_demand: np.ndarray,
    capacity_limited: np.ndarray,
    active_torque_limited: np.ndarray,
    gaze_error: np.ndarray,
    gaze_attention_state: np.ndarray,
    task_support_basis: np.ndarray,
    dt_seconds: float = 0.02,
) -> dict[str, Any] | None:
    if len(errors) == 0:
        return None
    patient_impulse = float(np.sum(patient_support) * dt_seconds)
    robot_impulse = float(np.sum(robot_support) * dt_seconds)
    support_total_impulse = patient_impulse + robot_impulse
    row = {
        "physical_sample_count": int(len(errors)),
        "duration_seconds": float(len(errors) * dt_seconds),
        "median_tracking_error_m": float(np.median(errors)),
        "p90_tracking_error_m": float(np.quantile(errors, 0.90)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "fraction_within_20mm": float(np.mean(errors <= TOLERANCE_M)),
        "fraction_above_20mm": float(np.mean(errors > TOLERANCE_M)),
        "mean_patient_active_task_support_n": float(np.mean(patient_support)),
        "median_patient_active_task_support_n": float(np.median(patient_support)),
        "p90_patient_active_task_support_n": float(
            np.quantile(patient_support, 0.90)
        ),
        "patient_active_task_support_impulse_n_s": patient_impulse,
        "mean_robot_task_support_n": float(np.mean(robot_support)),
        "robot_task_support_impulse_n_s": robot_impulse,
        "patient_to_robot_support_impulse_ratio": (
            float(patient_impulse / robot_impulse)
            if robot_impulse > 1e-12
            else None
        ),
        "patient_active_support_share_by_impulse": (
            float(patient_impulse / support_total_impulse)
            if support_total_impulse > 1e-12
            else 0.0
        ),
        "mean_patient_active_support_share": float(
            np.mean(support_share)
        ),
        "patient_active_task_positive_work_j": float(
            np.sum(patient_power) * dt_seconds
        ),
        "robot_task_positive_work_j": float(np.sum(robot_power) * dt_seconds),
        "mean_patient_recruitment_fraction": float(np.mean(recruitment)),
        "minimum_patient_recruitment_fraction": float(np.min(recruitment)),
        "mean_patient_relative_task_demand": float(np.mean(relative_demand)),
        "fraction_patient_capacity_limited": float(np.mean(capacity_limited)),
        "fraction_patient_active_torque_limited": float(
            np.mean(active_torque_limited)
        ),
        "mean_gaze_relative_error": float(np.mean(gaze_error)),
        "p90_gaze_relative_error": float(np.quantile(gaze_error, 0.90)),
        "gaze_normal_fraction": float(np.mean(gaze_attention_state == "normal")),
        "gaze_mild_fraction": float(np.mean(gaze_attention_state == "mild")),
        "gaze_severe_fraction": float(np.mean(gaze_attention_state == "severe")),
        "motion_support_basis_fraction": float(
            np.mean(task_support_basis == "motion")
        ),
        "correction_support_basis_fraction": float(
            np.mean(task_support_basis == "correction")
        ),
    }
    return row


def _paper_aan_metrics(decision_trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize patient-versus-robot contribution without changing learning."""
    if not decision_trace:
        return {"full_session": None, "pre_recovery": None, "post_recovery": None}
    arrays = {
        field: _flatten_trace(decision_trace, field)
        for field in _PAPER_TRACE_FLOAT_FIELDS
    }
    capacity_limited = _flatten_trace(
        decision_trace, "patient_capacity_limited_trace", dtype=np.bool_
    )
    active_torque_limited = _flatten_trace(
        decision_trace, "patient_active_torque_limited_trace", dtype=np.bool_
    )
    gaze_attention_state = _flatten_trace(
        decision_trace, "gaze_attention_state_trace", dtype=str
    )
    task_support_basis = _flatten_trace(
        decision_trace, "task_support_basis_trace", dtype=str
    )
    block_medians = np.asarray(
        [row["block_median_tracking_error_m"] for row in decision_trace],
        dtype=np.float64,
    )
    qualifying = np.flatnonzero(block_medians <= TOLERANCE_M)
    first_block = int(qualifying[0]) if len(qualifying) else None
    metrics = {
        "recovery_decision_index": first_block,
        "full_session": _paper_phase_metrics(
            errors=arrays["tracking_error_trace_m"],
            patient_support=arrays["patient_active_task_support_trace_n"],
            robot_support=arrays["robot_task_support_trace_n"],
            patient_power=arrays["patient_active_task_power_trace_w"],
            robot_power=arrays["robot_task_power_trace_w"],
            support_share=arrays["patient_active_support_share_trace"],
            recruitment=arrays["patient_recruitment_fraction_trace"],
            relative_demand=arrays["patient_relative_task_demand_trace"],
            capacity_limited=capacity_limited,
            active_torque_limited=active_torque_limited,
            gaze_error=arrays["gaze_relative_error_trace"],
            gaze_attention_state=gaze_attention_state,
            task_support_basis=task_support_basis,
        ),
        "pre_recovery": None,
        "post_recovery": None,
    }
    if first_block is not None:
        split = first_block * 25
        metrics["pre_recovery"] = _paper_phase_metrics(
            errors=arrays["tracking_error_trace_m"][:split],
            patient_support=arrays["patient_active_task_support_trace_n"][:split],
            robot_support=arrays["robot_task_support_trace_n"][:split],
            patient_power=arrays["patient_active_task_power_trace_w"][:split],
            robot_power=arrays["robot_task_power_trace_w"][:split],
            support_share=arrays["patient_active_support_share_trace"][:split],
            recruitment=arrays["patient_recruitment_fraction_trace"][:split],
            relative_demand=arrays["patient_relative_task_demand_trace"][:split],
            capacity_limited=capacity_limited[:split],
            active_torque_limited=active_torque_limited[:split],
            gaze_error=arrays["gaze_relative_error_trace"][:split],
            gaze_attention_state=gaze_attention_state[:split],
            task_support_basis=task_support_basis[:split],
        )
        metrics["post_recovery"] = _paper_phase_metrics(
            errors=arrays["tracking_error_trace_m"][split:],
            patient_support=arrays["patient_active_task_support_trace_n"][split:],
            robot_support=arrays["robot_task_support_trace_n"][split:],
            patient_power=arrays["patient_active_task_power_trace_w"][split:],
            robot_power=arrays["robot_task_power_trace_w"][split:],
            support_share=arrays["patient_active_support_share_trace"][split:],
            recruitment=arrays["patient_recruitment_fraction_trace"][split:],
            relative_demand=arrays["patient_relative_task_demand_trace"][split:],
            capacity_limited=capacity_limited[split:],
            active_torque_limited=active_torque_limited[split:],
            gaze_error=arrays["gaze_relative_error_trace"][split:],
            gaze_attention_state=gaze_attention_state[split:],
            task_support_basis=task_support_basis[split:],
        )
    return metrics


def _recovery_metrics(
    errors: np.ndarray,
    forces: np.ndarray,
    decision_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    block_size = 25
    block_count = len(errors) // block_size
    if block_count == 0:
        result = {
            "recovered_within_session": False,
            "recovery_time_seconds": None,
            "post_recovery_median_tracking_error_m": None,
            "post_recovery_fraction_above_20mm": None,
            "post_recovery_mean_robot_force_n": None,
        }
        if decision_trace is not None:
            result["paper_aan_metrics"] = _paper_aan_metrics(decision_trace)
        return result
    complete_errors = errors[: block_count * block_size].reshape(
        block_count, block_size
    )
    complete_forces = forces[: block_count * block_size].reshape(
        block_count, block_size
    )
    qualifying_blocks = np.median(complete_errors, axis=1) <= TOLERANCE_M
    qualifying_indices = np.flatnonzero(qualifying_blocks)
    if not len(qualifying_indices):
        result = {
            "recovered_within_session": False,
            "recovery_time_seconds": None,
            "post_recovery_median_tracking_error_m": None,
            "post_recovery_fraction_above_20mm": None,
            "post_recovery_mean_robot_force_n": None,
        }
        if decision_trace is not None:
            result["paper_aan_metrics"] = _paper_aan_metrics(decision_trace)
        return result
    first_block = int(qualifying_indices[0])
    post_errors = complete_errors[first_block:].reshape(-1)
    post_forces = complete_forces[first_block:].reshape(-1)
    result = {
        "recovered_within_session": True,
        "recovery_time_seconds": float((first_block + 1) * 0.5),
        "post_recovery_median_tracking_error_m": float(np.median(post_errors)),
        "post_recovery_fraction_above_20mm": float(
            np.mean(post_errors > TOLERANCE_M)
        ),
        "post_recovery_mean_robot_force_n": float(np.mean(post_forces)),
    }
    if decision_trace is not None:
        result["paper_aan_metrics"] = _paper_aan_metrics(decision_trace)
    return result


def _episode_summary(
    *,
    episode_index: int,
    reset_info: dict[str, Any],
    errors: list[float],
    forces: list[float],
    residuals: list[float],
    terminated: bool,
    truncated: bool,
    force_limit_count: int,
    decision_trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(forces, dtype=np.float64)
    outcome = session_outcome(
        tracking_errors_m=error_values,
        robot_forces_n=force_values,
        dt_seconds=0.02,
    )
    result = {
        "episode_index": episode_index,
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "initial_tracking_error_m": float(
            reset_info["raw_observation"]["e_current_m"]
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
        "decision_count": len(residuals),
        "physical_step_count": len(error_values),
        "mean_tracking_error_m": outcome.mean_tracking_error_m,
        "median_tracking_error_m": outcome.median_tracking_error_m,
        "tracking_error_p90_m": outcome.tracking_error_p90_m,
        "maximum_tracking_error_m": outcome.maximum_tracking_error_m,
        "fraction_above_20mm": outcome.time_above_tolerance_fraction,
        "fraction_above_50mm": outcome.time_above_recoverable_fraction,
        "mean_robot_force_n": outcome.mean_robot_force_n,
        "robot_force_impulse_n_s": outcome.robot_force_impulse_n_s,
        "mean_executed_residual": float(np.mean(residuals)),
        "executed_residual_counts": {
            str(float(value)): int(np.sum(np.asarray(residuals) == value))
            for value in np.unique(residuals)
        },
        "task_qualified": outcome.task_qualified,
        "completed_by_time_limit": bool(
            truncated and not terminated and len(residuals) == 50
        ),
        "numerical_failure": bool(terminated),
        "robot_force_limit_count": int(force_limit_count),
        "finite": bool(
            np.all(np.isfinite(error_values))
            and np.all(np.isfinite(force_values))
            and np.all(np.isfinite(residuals))
        ),
        **_recovery_metrics(error_values, force_values, decision_trace),
    }
    if decision_trace is not None:
        result["decision_trace"] = decision_trace
    return result


def _decision_trace_row(
    *,
    config: V10EnvConfig,
    decision_index: int,
    start_observation: np.ndarray,
    next_observation: np.ndarray,
    action_index: int,
    macro_reward: float,
    info: dict[str, Any],
    block_errors: np.ndarray,
    block_forces: np.ndarray,
    selection_mode: str,
) -> dict[str, Any]:
    executed_residual = float(np.asarray(info["policy_action"])[0])
    patient_support = np.asarray(
        info["macro_patient_active_task_supports_n"], dtype=np.float64
    )
    robot_task_support = np.asarray(
        info["macro_robot_task_supports_n"], dtype=np.float64
    )
    patient_task_power = np.asarray(
        info["macro_patient_active_task_powers_w"], dtype=np.float64
    )
    robot_task_power = np.asarray(
        info["macro_robot_task_powers_w"], dtype=np.float64
    )
    row = {
        "decision_index": int(decision_index),
        "start_time_seconds": float(decision_index * 0.5),
        "end_time_seconds": float((decision_index + 1) * 0.5),
        "selection_mode": selection_mode,
        "start_observation": np.asarray(start_observation, dtype=float).tolist(),
        "next_observation": np.asarray(next_observation, dtype=float).tolist(),
        "requested_action_index": int(action_index),
        "requested_delta_k": float(RESIDUAL_GRID[action_index]),
        "executed_delta_k": executed_residual,
        "applied_k_n_per_m": float(
            config.base_k_n_per_m * (1.0 + executed_residual)
        ),
        "applied_d_n_s_per_m": float(
            config.base_d_n_s_per_m * np.sqrt(1.0 + executed_residual)
        ),
        "macro_reward": float(macro_reward),
        "macro_reward_components": {
            name: float(info[name])
            for name in (
                "r_tracking",
                "r_robot_contribution",
                "r_action_smoothness",
            )
        },
        "tracking_error_trace_m": block_errors.astype(float).tolist(),
        "robot_force_trace_n": block_forces.astype(float).tolist(),
        "endpoint_position_trace_m": np.asarray(
            info["macro_endpoint_positions_m"], dtype=float
        ).tolist(),
        "target_position_trace_m": np.asarray(
            info["macro_target_positions_m"], dtype=float
        ).tolist(),
        "endpoint_velocity_trace_mps": np.asarray(
            info["macro_endpoint_velocities_mps"], dtype=float
        ).tolist(),
        "target_velocity_trace_mps": np.asarray(
            info["macro_target_velocities_mps"], dtype=float
        ).tolist(),
        "task_direction_unit_trace_xy": np.asarray(
            info["macro_task_direction_units_xy"], dtype=float
        ).tolist(),
        "interaction_force_trace_n": np.asarray(
            info["macro_interaction_forces_n"], dtype=float
        ).tolist(),
        "robot_force_vector_trace_n": np.asarray(
            info["macro_robot_force_vectors_n"], dtype=float
        ).tolist(),
        "patient_active_force_vector_trace_n": np.asarray(
            info["macro_patient_active_force_vectors_n"], dtype=float
        ).tolist(),
        "task_support_basis_trace": list(info["macro_task_support_bases"]),
        "task_direction_speed_trace_mps": np.asarray(
            info["macro_task_direction_speeds_mps"], dtype=float
        ).tolist(),
        "patient_active_task_force_signed_trace_n": np.asarray(
            info["macro_patient_active_task_forces_signed_n"], dtype=float
        ).tolist(),
        "robot_task_force_signed_trace_n": np.asarray(
            info["macro_robot_task_forces_signed_n"], dtype=float
        ).tolist(),
        "patient_active_task_support_trace_n": patient_support.astype(
            float
        ).tolist(),
        "robot_task_support_trace_n": robot_task_support.astype(float).tolist(),
        "patient_active_support_share_trace": np.asarray(
            info["macro_patient_active_support_shares"], dtype=float
        ).tolist(),
        "patient_active_task_power_trace_w": patient_task_power.astype(
            float
        ).tolist(),
        "robot_task_power_trace_w": robot_task_power.astype(float).tolist(),
        "patient_recruitment_fraction_trace": np.asarray(
            info["macro_patient_recruitment_fractions"], dtype=float
        ).tolist(),
        "patient_relative_task_demand_trace": np.asarray(
            info["macro_patient_relative_task_demands"], dtype=float
        ).tolist(),
        "patient_capacity_limited_trace": np.asarray(
            info["macro_patient_capacity_limited"], dtype=bool
        ).tolist(),
        "patient_active_torque_limited_trace": np.asarray(
            info["macro_patient_active_torque_limited"], dtype=bool
        ).tolist(),
        "gaze_relative_error_trace": np.asarray(
            info["macro_gaze_relative_errors"], dtype=float
        ).tolist(),
        "gaze_attention_state_trace": list(
            info["macro_gaze_attention_states"]
        ),
        "block_median_tracking_error_m": float(np.median(block_errors)),
        "block_mean_tracking_error_m": float(np.mean(block_errors)),
        "block_maximum_tracking_error_m": float(np.max(block_errors)),
        "block_fraction_above_20mm": float(
            np.mean(block_errors > TOLERANCE_M)
        ),
        "block_mean_robot_force_n": float(np.mean(block_forces)),
        "block_maximum_robot_force_n": float(np.max(block_forces)),
        "block_mean_patient_active_task_support_n": float(
            np.mean(patient_support)
        ),
        "block_patient_active_task_support_impulse_n_s": float(
            info["macro_patient_active_task_support_impulse_n_s"]
        ),
        "block_mean_robot_task_support_n": float(
            np.mean(robot_task_support)
        ),
        "block_robot_task_support_impulse_n_s": float(
            info["macro_robot_task_support_impulse_n_s"]
        ),
        "block_patient_active_support_share_by_impulse": float(
            np.sum(patient_support)
            / max(np.sum(patient_support) + np.sum(robot_task_support), 1e-12)
        ),
        "block_patient_active_task_positive_work_j": float(
            info["macro_patient_active_task_positive_work_j"]
        ),
        "block_robot_task_positive_work_j": float(
            info["macro_robot_task_positive_work_j"]
        ),
        "block_mean_patient_recruitment_fraction": float(
            np.mean(info["macro_patient_recruitment_fractions"])
        ),
        "block_fraction_patient_capacity_limited": float(
            np.mean(info["macro_patient_capacity_limited"])
        ),
        "block_fraction_patient_active_torque_limited": float(
            np.mean(info["macro_patient_active_torque_limited"])
        ),
        "physical_sample_count": int(len(block_errors)),
    }
    if "macro_paper_physical_trace" in info:
        row["paper_physical_trace"] = list(info["macro_paper_physical_trace"])
        row["paper_physical_trace_schema"] = str(
            info["simulation_paper_trace_schema"]
        )
        row["simulation_audit_only_fields"] = list(
            info["simulation_audit_only_fields"]
        )
        row["real_only_unavailable_fields"] = list(
            info["real_only_unavailable_fields"]
        )
    if "macro_candidate_response_triggered" in info:
        row.update(
            {
                "candidate_response_branch_trace": list(
                    info["macro_candidate_response_branches"]
                ),
                "candidate_source_sequence_index_trace": np.asarray(
                    info["macro_candidate_source_sequence_indices"], dtype=int
                ).tolist(),
                "candidate_source_start_index_trace": np.asarray(
                    info["macro_candidate_source_start_indices"], dtype=int
                ).tolist(),
                "candidate_current_source_sequence_index_trace": np.asarray(
                    info["macro_candidate_current_source_sequence_indices"],
                    dtype=int,
                ).tolist(),
                "candidate_response_eligible_trace": np.asarray(
                    info["macro_candidate_response_eligible"], dtype=bool
                ).tolist(),
                "candidate_response_triggered_trace": np.asarray(
                    info["macro_candidate_response_triggered"], dtype=bool
                ).tolist(),
                "candidate_response_failure_reason_trace": list(
                    info["macro_candidate_response_failure_reasons"]
                ),
                "candidate_response_time_seconds_trace": list(
                    info["macro_candidate_response_times_seconds"]
                ),
                "candidate_event_baseline_duration_seconds_trace": list(
                    info["macro_candidate_event_baseline_durations_seconds"]
                ),
                "candidate_event_baseline_delta_k_trace": list(
                    info["macro_candidate_event_baseline_delta_ks"]
                ),
                "candidate_event_baseline_robot_support_n_trace": list(
                    info["macro_candidate_event_baseline_robot_supports_n"]
                ),
                "candidate_condition_elapsed_seconds_trace": np.asarray(
                    info["macro_candidate_condition_elapsed_seconds"], dtype=float
                ).tolist(),
                "candidate_recovery_source_sequence_index_trace": list(
                    info["macro_candidate_recovery_source_sequence_indices"]
                ),
                "candidate_recovery_source_index_trace": list(
                    info["macro_candidate_recovery_source_indices"]
                ),
                "candidate_continuity_step_change_trace": list(
                    info["macro_candidate_continuity_step_changes"]
                ),
                "candidate_continuity_velocity_change_trace": list(
                    info["macro_candidate_continuity_velocity_changes"]
                ),
                "candidate_continuity_step_limit_trace": np.asarray(
                    info["macro_candidate_continuity_step_limits"], dtype=float
                ).tolist(),
                "candidate_continuity_velocity_limit_trace": np.asarray(
                    info["macro_candidate_continuity_velocity_limits"], dtype=float
                ).tolist(),
                "candidate_recovery_candidate_count_trace": np.asarray(
                    info["macro_candidate_recovery_candidate_counts"], dtype=int
                ).tolist(),
            }
        )
    return row


def _ordered_trace_complete(rows: list[dict[str, Any]]) -> bool:
    scalar_trace_fields = (
        *_PAPER_TRACE_FLOAT_FIELDS,
        "patient_capacity_limited_trace",
        "patient_active_torque_limited_trace",
        "task_support_basis_trace",
        "gaze_attention_state_trace",
    )
    vector_trace_fields = (
        "endpoint_position_trace_m",
        "target_position_trace_m",
        "endpoint_velocity_trace_mps",
        "target_velocity_trace_mps",
        "task_direction_unit_trace_xy",
        "interaction_force_trace_n",
        "robot_force_vector_trace_n",
        "patient_active_force_vector_trace_n",
    )
    return bool(
        rows
        and all(
            len(row.get("decision_trace", [])) == 50
            and [item["decision_index"] for item in row["decision_trace"]]
            == list(range(50))
            and all(
                item["physical_sample_count"] == 25
                and all(len(item[field]) == 25 for field in scalar_trace_fields)
                and all(
                    np.asarray(item[field]).shape == (25, 2)
                    for field in vector_trace_fields
                )
                for item in row["decision_trace"]
            )
            for row in rows
        )
    )


def _train(
    config: V10EnvConfig,
    normalized_grid: np.ndarray,
    *,
    secondary_objective: str = "minimum_robot_force",
    train_episodes: int = TRAIN_EPISODES,
    warmup_episodes: int = WARMUP_EPISODES,
    updates_per_episode: int = UPDATES_PER_EPISODE,
    replay_capacity: int = 2048,
    stratified_warmup: bool = False,
    entropy_fraction_start: float | None = None,
    entropy_fraction_end: float | None = None,
    progress_evaluation_episodes: tuple[int, ...] = (),
) -> tuple[TaskFirstDiscreteSAC, dict[str, Any]]:
    if not 0 <= warmup_episodes < train_episodes:
        raise ValueError("warmup episodes must be less than training episodes")
    if updates_per_episode <= 0 or replay_capacity <= 0:
        raise ValueError("update count and replay capacity must be positive")
    if (entropy_fraction_start is None) != (entropy_fraction_end is None):
        raise ValueError("entropy schedule endpoints must be supplied together")
    if entropy_fraction_start is not None and not (
        0.0 < entropy_fraction_start <= 1.0
        and 0.0 < entropy_fraction_end <= 1.0
    ):
        raise ValueError("entropy fractions must lie in (0, 1]")
    progress_points = tuple(sorted(set(int(value) for value in progress_evaluation_episodes)))
    if any(value <= 0 or value >= train_episodes for value in progress_points):
        raise ValueError("progress evaluations must precede the final episode")
    env = _env(
        config,
        scheduler_seed=TRAIN_SCHEDULER_SEED,
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
        gaze_trials=set(range(16)),
    )
    observation_dim = int(env.observation_space.shape[0])
    learner = TaskFirstDiscreteSAC(
        observation_dim,
        len(RESIDUAL_GRID),
        seed=TRAIN_SEED,
        gamma=env.macro_discount_gamma,
        secondary_objective=secondary_objective,
    )
    replay = TaskFirstHistoryTransitionReplay(
        observation_dim,
        len(RESIDUAL_GRID),
        HISTORY_STEPS,
        capacity=replay_capacity,
        seed=TRAIN_SEED,
    )
    rng = np.random.default_rng(TRAIN_SEED)
    warmup_actions_by_phase: dict[float, np.ndarray] = {}
    warmup_cursors: dict[float, int] = {}
    if stratified_warmup:
        phase_count = 4
        warmup_decisions = warmup_episodes * decisions_per_episode(config)
        denominator = phase_count * len(RESIDUAL_GRID)
        if warmup_decisions % denominator:
            raise ValueError("stratified warmup must divide equally by phase and action")
        count_per_phase_action = warmup_decisions // denominator
        for phase in (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0):
            actions = np.repeat(
                np.arange(len(RESIDUAL_GRID), dtype=np.int64),
                count_per_phase_action,
            )
            rng.shuffle(actions)
            warmup_actions_by_phase[float(phase)] = actions
            warmup_cursors[float(phase)] = 0
    actor_before = _snapshot(learner.actor)
    tracking_before = _snapshot(learner.tracking_critics)
    force_before = _snapshot(learner.force_critics)
    rows: list[dict[str, Any]] = []
    updates = []
    phase_episode_counts: dict[float, int] = {}
    warmup_phase_action_counts: dict[float, np.ndarray] = {}
    entropy_schedule_rows: list[dict[str, float | int]] = []
    progress_evaluations: list[dict[str, Any]] = []
    try:
        for episode_index in range(train_episodes):
            episode_number = episode_index + 1
            if entropy_fraction_start is not None and episode_index >= warmup_episodes:
                learning_episode_index = episode_index - warmup_episodes
                learning_episode_count = train_episodes - warmup_episodes
                denominator = max(learning_episode_count - 1, 1)
                fraction = learning_episode_index / denominator
                learner.target_entropy_fraction = float(
                    entropy_fraction_start
                    + fraction * (entropy_fraction_end - entropy_fraction_start)
                )
            observation, reset_info = env.reset(
                seed=TRAIN_SCHEDULER_SEED if episode_index == 0 else None
            )
            phase = float(reset_info["initial_phase_rad"])
            phase_key = min(
                (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
                key=lambda value: abs(float(value) - phase),
            )
            if not np.isclose(phase, phase_key, atol=1e-12, rtol=0.0):
                raise RuntimeError("training phase is outside the approved four phases")
            phase_key = float(phase_key)
            phase_episode_counts[phase_key] = phase_episode_counts.get(phase_key, 0) + 1
            entropy_schedule_rows.append(
                {
                    "episode_number": episode_number,
                    "target_entropy_fraction": float(
                        learner.target_entropy_fraction
                    ),
                }
            )
            history = OrderedHistory(
                observation_dim, len(RESIDUAL_GRID), HISTORY_STEPS
            )
            history.append(observation, None)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            decision_trace: list[dict[str, Any]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            for decision_index in range(decisions_per_episode(config)):
                state = history.snapshot()
                start_observation = np.asarray(observation, dtype=np.float64).copy()
                if episode_index < warmup_episodes:
                    if stratified_warmup:
                        cursor = warmup_cursors[phase_key]
                        actions = warmup_actions_by_phase[phase_key]
                        if cursor >= len(actions):
                            raise RuntimeError("stratified warmup phase was oversampled")
                        action_index = int(actions[cursor])
                        warmup_cursors[phase_key] = cursor + 1
                        selection_mode = "stratified_random_warmup"
                    else:
                        action_index = int(rng.integers(0, len(RESIDUAL_GRID)))
                        selection_mode = "uniform_random_warmup"
                    counts = warmup_phase_action_counts.setdefault(
                        phase_key, np.zeros(len(RESIDUAL_GRID), dtype=np.int64)
                    )
                    counts[action_index] += 1
                else:
                    action_index = learner.act(*state, deterministic=False)
                    selection_mode = "stochastic_actor"
                next_observation, macro_reward, terminated, truncated, info = env.step(
                    normalized_grid[action_index]
                )
                next_history = copy.deepcopy(history)
                next_history.append(next_observation, action_index)
                block_errors = np.asarray(
                    info["macro_tracking_errors_m"], dtype=np.float64
                )
                block_forces = np.asarray(
                    info["macro_robot_forces_n"], dtype=np.float64
                )
                decision_trace.append(
                    _decision_trace_row(
                        config=config,
                        decision_index=decision_index,
                        start_observation=start_observation,
                        next_observation=next_observation,
                        action_index=action_index,
                        macro_reward=macro_reward,
                        info=info,
                        block_errors=block_errors,
                        block_forces=block_forces,
                        selection_mode=selection_mode,
                    )
                )
                replay.add(
                    observations=state[0],
                    previous_actions=state[1],
                    valid=state[2],
                    action=action_index,
                    next_observations=next_history.observations,
                    next_previous_actions=next_history.previous_actions,
                    next_valid=next_history.valid,
                    terminated=bool(terminated or truncated),
                    tracking_violation_fraction=float(
                        np.mean(block_errors > TOLERANCE_M)
                    ),
                    tracking_signed_median_margin=float(
                        np.median(block_errors) / TOLERANCE_M - 1.0
                    ),
                    mean_robot_force_n=float(np.mean(block_forces)),
                    mean_patient_active_task_support_n=float(
                        np.mean(
                            np.asarray(
                                info["macro_patient_active_task_supports_n"],
                                dtype=np.float64,
                            )
                        )
                    ),
                )
                history = next_history
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                residuals.append(float(np.asarray(info["policy_action"])[0]))
                force_limit_count += int(info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break
            row = _episode_summary(
                episode_index=episode_index,
                reset_info=reset_info,
                errors=errors,
                forces=forces,
                residuals=residuals,
                terminated=terminated,
                truncated=truncated,
                force_limit_count=force_limit_count,
                decision_trace=decision_trace,
            )
            if (
                not row["completed_by_time_limit"]
                or not row["finite"]
                or row["numerical_failure"]
                or row["robot_force_limit_count"]
            ):
                raise RuntimeError("training episode failed its physical gates")
            rows.append(row)
            if episode_index >= warmup_episodes:
                for _ in range(updates_per_episode):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    updates.append(result)
                    if not result.all_finite:
                        raise RuntimeError("task-first discrete update became non-finite")
            if episode_number in progress_points:
                progress_evaluations.append(
                    {
                        "episode_number": episode_number,
                        "joint_update_count": learner.update_count,
                        "target_entropy_fraction": float(
                            learner.target_entropy_fraction
                        ),
                        "alpha": float(learner.alpha.detach()),
                        "validation": _evaluate(
                            config,
                            normalized_grid,
                            lambda history: learner.act(
                                *history.snapshot(), deterministic=True
                            ),
                            name=f"zero_update_progress_episode_{episode_number}",
                        ),
                    }
                )
    finally:
        env.close()
    return learner, {
        "episode_count": len(rows),
        "decision_count": int(sum(row["decision_count"] for row in rows)),
        "replay_size": len(replay),
        "warmup_episodes": warmup_episodes,
        "updates_per_eligible_episode": updates_per_episode,
        "replay_capacity": replay_capacity,
        "stratified_warmup": bool(stratified_warmup),
        "phase_episode_counts": [
            {"initial_phase_rad": phase, "episode_count": count}
            for phase, count in sorted(phase_episode_counts.items())
        ],
        "warmup_phase_action_counts": [
            {
                "initial_phase_rad": phase,
                "action_counts": counts.astype(int).tolist(),
            }
            for phase, counts in sorted(warmup_phase_action_counts.items())
        ],
        "target_entropy_schedule": entropy_schedule_rows,
        "progress_evaluations": progress_evaluations,
        "joint_update_count": learner.update_count,
        "actor_max_parameter_change": _maximum_change(actor_before, learner.actor),
        "tracking_critics_max_parameter_change": _maximum_change(
            tracking_before, learner.tracking_critics
        ),
        "force_critics_max_parameter_change": _maximum_change(
            force_before, learner.force_critics
        ),
        "secondary_critics_max_parameter_change": _maximum_change(
            force_before, learner.force_critics
        ),
        "secondary_objective": secondary_objective,
        "all_updates_finite": bool(all(row.all_finite for row in updates)),
        "final_alpha": updates[-1].alpha if updates else None,
        "final_entropy": updates[-1].entropy if updates else None,
        "final_predicted_feasible_fraction": (
            updates[-1].predicted_feasible_fraction if updates else None
        ),
        "episodes": rows,
    }


ActionSelector = Callable[[OrderedHistory], int]


def _policy_decision_diagnostic(
    learner: TaskFirstDiscreteSAC,
    history: OrderedHistory,
    selected_action: int,
) -> dict[str, Any]:
    """Persist the values and branch used by the frozen policy at one decision."""
    observations, previous_actions, valid = history.snapshot()
    tensors = (
        torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
        torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0),
    )
    with torch.no_grad():
        logits = learner.actor(*tensors)
        tracking, secondary = learner._policy_values(*tensors, targets=False)
        probabilities, _, has_feasible, fallback = learner._masked_policy(
            logits, tracking, secondary
        )
        feasible = learner.feasible_mask(tracking)
    has_feasible_value = bool(has_feasible.item())
    deterministic_action = int(torch.argmax(probabilities, dim=-1).item())
    therapeutic = learner.secondary_objective == "maximum_therapeutic_return"
    result = {
        "selected_action_index": int(selected_action),
        "selected_delta_k": float(RESIDUAL_GRID[selected_action]),
        "selection_branch": (
            (
                "qualified_therapeutic_return"
                if therapeutic
                else "qualified_patient_support"
            )
            if has_feasible_value
            else "tracking_recovery_fallback"
        ),
        "has_feasible_action": has_feasible_value,
        "fallback_action_index": int(fallback.item()),
        "selected_matches_masked_argmax": bool(
            int(selected_action) == deterministic_action
        ),
        "tracking_feasible_mask": feasible.squeeze(0).cpu().numpy().tolist(),
        "tracking_signed_median_margin_values": (
            tracking.squeeze(0).cpu().numpy().astype(float).tolist()
        ),
        "masked_actor_probabilities": (
            probabilities.squeeze(0).cpu().numpy().astype(float).tolist()
        ),
    }
    result[
        "therapeutic_return_values"
        if therapeutic
        else "patient_support_values_n"
    ] = secondary.squeeze(0).cpu().numpy().astype(float).tolist()
    return result


def _evaluate(
    config: V10EnvConfig,
    normalized_grid: np.ndarray,
    selector: ActionSelector,
    *,
    name: str,
    diagnostic_learner: TaskFirstDiscreteSAC | None = None,
) -> dict[str, Any]:
    env = _env(
        config,
        scheduler_seed=VALIDATION_SCHEDULER_SEED,
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials=set(range(48, 48 + VALIDATION_EPISODES)),
        record_paper_physical_trace=True,
    )
    rows = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            observation, reset_info = env.reset(
                seed=VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            history = OrderedHistory(
                int(env.observation_space.shape[0]),
                len(RESIDUAL_GRID),
                HISTORY_STEPS,
            )
            history.append(observation, None)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            decision_trace: list[dict[str, Any]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            for decision_index in range(decisions_per_episode(config)):
                start_observation = np.asarray(observation, dtype=np.float64).copy()
                action_index = int(selector(history))
                observation, macro_reward, terminated, truncated, info = env.step(
                    normalized_grid[action_index]
                )
                block_errors = np.asarray(
                    info["macro_tracking_errors_m"], dtype=np.float64
                )
                block_forces = np.asarray(
                    info["macro_robot_forces_n"], dtype=np.float64
                )
                trace_row = _decision_trace_row(
                        config=config,
                        decision_index=decision_index,
                        start_observation=start_observation,
                        next_observation=observation,
                        action_index=action_index,
                        macro_reward=macro_reward,
                        info=info,
                        block_errors=block_errors,
                        block_forces=block_forces,
                        selection_mode=name,
                    )
                if diagnostic_learner is not None:
                    trace_row["policy_decision"] = _policy_decision_diagnostic(
                        diagnostic_learner, history, action_index
                    )
                decision_trace.append(trace_row)
                history.append(observation, action_index)
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                residuals.append(float(np.asarray(info["policy_action"])[0]))
                force_limit_count += int(info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break
            rows.append(
                _episode_summary(
                    episode_index=episode_index,
                    reset_info=reset_info,
                    errors=errors,
                    forces=forces,
                    residuals=residuals,
                    terminated=terminated,
                    truncated=truncated,
                    force_limit_count=force_limit_count,
                    decision_trace=decision_trace,
                )
            )
    finally:
        env.close()
    all_residuals = [
        residual
        for row in rows
        for residual, count in row["executed_residual_counts"].items()
        for _ in range(count)
    ]
    post_recovery_metrics = [
        row["paper_aan_metrics"]["post_recovery"]
        for row in rows
        if row.get("paper_aan_metrics", {}).get("post_recovery") is not None
    ]
    return {
        "name": name,
        "episode_count": len(rows),
        "median_tracking_error_m": float(
            np.median([row["median_tracking_error_m"] for row in rows])
        ),
        "maximum_tracking_error_m": float(
            np.max([row["maximum_tracking_error_m"] for row in rows])
        ),
        "mean_robot_force_n": float(
            np.mean([row["mean_robot_force_n"] for row in rows])
        ),
        "recovery_rate": float(
            np.mean([row["recovered_within_session"] for row in rows])
        ),
        "mean_recovery_time_seconds": (
            float(
                np.mean(
                    [
                        row["recovery_time_seconds"]
                        for row in rows
                        if row["recovery_time_seconds"] is not None
                    ]
                )
            )
            if any(row["recovery_time_seconds"] is not None for row in rows)
            else None
        ),
        "post_recovery_mean_robot_force_n": (
            float(
                np.mean(
                    [
                        row["post_recovery_mean_robot_force_n"]
                        for row in rows
                        if row["post_recovery_mean_robot_force_n"] is not None
                    ]
                )
            )
            if any(
                row["post_recovery_mean_robot_force_n"] is not None for row in rows
            )
            else None
        ),
        "post_recovery_median_tracking_error_m": (
            float(
                np.median(
                    [
                        row["post_recovery_median_tracking_error_m"]
                        for row in rows
                        if row["post_recovery_median_tracking_error_m"] is not None
                    ]
                )
            )
            if any(
                row["post_recovery_median_tracking_error_m"] is not None
                for row in rows
            )
            else None
        ),
        "post_recovery_mean_patient_active_task_support_n": (
            float(
                np.mean(
                    [
                        row["mean_patient_active_task_support_n"]
                        for row in post_recovery_metrics
                    ]
                )
            )
            if post_recovery_metrics
            else None
        ),
        "post_recovery_mean_patient_active_support_share": (
            float(
                np.mean(
                    [
                        row["mean_patient_active_support_share"]
                        for row in post_recovery_metrics
                    ]
                )
            )
            if post_recovery_metrics
            else None
        ),
        "post_recovery_mean_robot_task_support_n": (
            float(
                np.mean(
                    [
                        row["mean_robot_task_support_n"]
                        for row in post_recovery_metrics
                    ]
                )
            )
            if post_recovery_metrics
            else None
        ),
        "post_recovery_fraction_within_20mm": (
            float(
                np.mean(
                    [row["fraction_within_20mm"] for row in post_recovery_metrics]
                )
            )
            if post_recovery_metrics
            else None
        ),
        "mean_executed_residual": float(np.mean(np.asarray(all_residuals, dtype=float))),
        "episodes": rows,
    }


def _branch(session: Any, action: np.ndarray, horizon: int) -> dict[str, Any]:
    branch = copy.deepcopy(session)
    errors: list[float] = []
    forces: list[float] = []
    numerical_failure = False
    force_limit_count = 0
    try:
        for _ in range(horizon):
            _, _, terminated, truncated, info = branch.step(action)
            errors.extend(
                np.asarray(info["macro_tracking_errors_m"], dtype=np.float64).tolist()
            )
            forces.extend(
                np.asarray(info["macro_robot_forces_n"], dtype=np.float64).tolist()
            )
            numerical_failure |= bool(terminated)
            force_limit_count += int(info["macro_robot_force_limit_count"])
            if terminated or truncated:
                break
    finally:
        branch.close()
    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(forces, dtype=np.float64)
    finite = bool(
        len(error_values)
        and np.all(np.isfinite(error_values))
        and np.all(np.isfinite(force_values))
    )
    return {
        "median_tracking_error_m": float(np.median(error_values)),
        "maximum_tracking_error_m": float(np.max(error_values)),
        "fraction_above_20mm": float(np.mean(error_values > TOLERANCE_M)),
        "fraction_above_50mm": float(np.mean(error_values > RECOVERABLE_M)),
        "robot_force_impulse_n_s": float(np.sum(force_values) * 0.02),
        "feasible": bool(
            finite
            and not numerical_failure
            and force_limit_count == 0
            and np.median(error_values) <= TOLERANCE_M
        ),
        "finite": finite,
        "numerical_failure": numerical_failure,
        "robot_force_limit_count": force_limit_count,
    }


def _measured_best(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    feasible = [row for row in candidates if row["feasible"]]
    if feasible:
        return min(
            feasible,
            key=lambda row: (
                row["robot_force_impulse_n_s"],
                abs(row["residual"]),
            ),
        )
    return min(
        candidates,
        key=lambda row: (
            row["fraction_above_20mm"],
            row["median_tracking_error_m"],
            row["maximum_tracking_error_m"],
            row["robot_force_impulse_n_s"],
        ),
    )


def _patient_specific_branch_diagnostic(
    config: V10EnvConfig,
    normalized_grid: np.ndarray,
    learner: TaskFirstDiscreteSAC,
) -> dict[str, Any]:
    env = _env(
        config,
        scheduler_seed=BRANCH_SCHEDULER_SEED,
        seed_namespace=BRANCH_SCENARIO_NAMESPACE,
        gaze_trials={55},
    )
    observation, _ = env.reset(seed=BRANCH_SCHEDULER_SEED)
    history = OrderedHistory(
        int(env.observation_space.shape[0]), len(RESIDUAL_GRID), HISTORY_STEPS
    )
    history.append(observation, None)
    rows = []
    try:
        total_decisions = decisions_per_episode(config)
        for decision_index in range(total_decisions):
            horizon = min(LOOKAHEAD_DECISIONS, total_decisions - decision_index)
            selected_index = learner.act(*history.snapshot(), deterministic=True)
            candidates = []
            for residual, action in zip(RESIDUAL_GRID, normalized_grid, strict=True):
                candidates.append(
                    {
                        "residual": float(residual),
                        **_branch(env, action, horizon),
                    }
                )
            best = _measured_best(candidates)
            selected = candidates[selected_index]
            feasible_exists = any(row["feasible"] for row in candidates)
            rows.append(
                {
                    "decision_index": decision_index,
                    "selected_residual": float(RESIDUAL_GRID[selected_index]),
                    "measured_best_residual": float(best["residual"]),
                    "exact_measured_best": bool(
                        RESIDUAL_GRID[selected_index] == best["residual"]
                    ),
                    "feasible_action_exists": feasible_exists,
                    "selected_action_feasible": bool(selected["feasible"]),
                    "feasibility_regret": int(
                        feasible_exists and not selected["feasible"]
                    ),
                    "force_impulse_regret_n_s": (
                        float(
                            selected["robot_force_impulse_n_s"]
                            - best["robot_force_impulse_n_s"]
                        )
                        if feasible_exists and selected["feasible"]
                        else None
                    ),
                    "maximum_error_regret_m": float(
                        selected["maximum_tracking_error_m"]
                        - best["maximum_tracking_error_m"]
                    ),
                    "fraction_above_20mm_regret": float(
                        selected["fraction_above_20mm"]
                        - best["fraction_above_20mm"]
                    ),
                }
            )
            observation, _, terminated, truncated, _ = env.step(
                normalized_grid[selected_index]
            )
            history.append(observation, selected_index)
            if terminated or truncated:
                break
    finally:
        env.close()
    force_regrets = [
        row["force_impulse_regret_n_s"]
        for row in rows
        if row["force_impulse_regret_n_s"] is not None
    ]
    return {
        "decision_count": len(rows),
        "exact_measured_best_selection_accuracy": float(
            np.mean([row["exact_measured_best"] for row in rows])
        ),
        "feasibility_regret_fraction": float(
            np.mean([row["feasibility_regret"] for row in rows])
        ),
        "mean_force_impulse_regret_n_s_when_both_feasible": (
            float(np.mean(force_regrets)) if force_regrets else None
        ),
        "selected_residual_counts": {
            str(float(value)): int(
                sum(row["selected_residual"] == value for row in rows)
            )
            for value in RESIDUAL_GRID
        },
        "measured_best_residual_counts": {
            str(float(value)): int(
                sum(row["measured_best_residual"] == value for row in rows)
            )
            for value in RESIDUAL_GRID
        },
        "per_history_regret": rows,
    }


def _provenance(result: dict[str, Any]) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (
            int(row["episode_seed"]),
            int(row["gaze_source_sequence_index"]),
            int(row["gaze_source_start_index"]),
        )
        for row in result["episodes"]
    )


def run(
    config_path: Path = CONFIG,
    *,
    config_override: V10EnvConfig | None = None,
    contract_path: Path = CONTRACT,
    report_path: Path = REPORT,
    model_path: Path = MODEL,
    training_checkpoint_path: Path = TRAINING_CHECKPOINT,
    runner_source_path: Path | None = None,
    scope: str = "task-first eight-action recurrent closed-loop learning pilot",
    require_ordered_trace_gate: bool = False,
    secondary_objective: str = "minimum_robot_force",
    mechanism_diagnostic_only: bool = False,
    run_branch_diagnostic: bool = True,
    retain_model: bool = True,
    train_episodes: int = TRAIN_EPISODES,
    warmup_episodes: int = WARMUP_EPISODES,
    updates_per_episode: int = UPDATES_PER_EPISODE,
    replay_capacity: int = 2048,
    stratified_warmup: bool = False,
    entropy_fraction_start: float | None = None,
    entropy_fraction_end: float | None = None,
    progress_evaluation_episodes: tuple[int, ...] = (),
    run_maximum_assistance_validation: bool = True,
    descriptive_baseline_reference: str | None = None,
    record_learned_policy_decision_diagnostics: bool = False,
) -> dict[str, Any]:
    for path in (report_path, model_path, training_checkpoint_path):
        if path.exists():
            raise FileExistsError(f"pilot artifact already exists: {path}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = config_override or V10EnvConfig.from_yaml(config_path)
    normalized_grid = _normalized_grid(config)
    learner, training = _train(
        config,
        normalized_grid,
        secondary_objective=secondary_objective,
        train_episodes=train_episodes,
        warmup_episodes=warmup_episodes,
        updates_per_episode=updates_per_episode,
        replay_capacity=replay_capacity,
        stratified_warmup=stratified_warmup,
        entropy_fraction_start=entropy_fraction_start,
        entropy_fraction_end=entropy_fraction_end,
        progress_evaluation_episodes=progress_evaluation_episodes,
    )
    torch.save(
        {
            "project": "V10",
            "paper_aan_trace_schema": PAPER_AAN_TRACE_SCHEMA,
            "simulation_paper_trace_schema": SIMULATION_PAPER_TRACE_SCHEMA,
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "residual_grid": RESIDUAL_GRID,
            "history_steps": HISTORY_STEPS,
            "physical_impedance": {
                "base_k_n_per_m": float(config.base_k_n_per_m),
                "base_d_n_s_per_m": float(config.base_d_n_s_per_m),
                "base_m_kg": float(config.base_m_kg),
            },
            "training": training,
            "secondary_objective": secondary_objective,
            "learner": learner.state_dict(),
            "actor_optimizer": learner.actor_optimizer.state_dict(),
            "tracking_optimizer": learner.tracking_optimizer.state_dict(),
            "force_optimizer": learner.force_optimizer.state_dict(),
            "alpha_optimizer": learner.alpha_optimizer.state_dict(),
        },
        training_checkpoint_path,
    )
    learned = _evaluate(
        config,
        normalized_grid,
        lambda history: learner.act(*history.snapshot(), deterministic=True),
        name="learned_task_first_discrete_policy",
        diagnostic_learner=(
            learner if record_learned_policy_decision_diagnostics else None
        ),
    )
    maximum = (
        _evaluate(
            config,
            normalized_grid,
            lambda _history: len(RESIDUAL_GRID) - 1,
            name="descriptive_full_maximum_assistance",
        )
        if run_maximum_assistance_validation
        else {
            "status": "not_run_by_contract",
            "existing_reference": descriptive_baseline_reference,
        }
    )
    validation_rows = [*learned["episodes"]]
    if run_maximum_assistance_validation:
        validation_rows.extend(maximum["episodes"])
    integrity_gates = {
        "exact_approved_training_budget": bool(
            training["episode_count"] == train_episodes
            and training["decision_count"] == train_episodes * 50
            and training["joint_update_count"]
            == (train_episodes - warmup_episodes) * updates_per_episode
        ),
        "actor_and_both_task_value_networks_changed": bool(
            training["actor_max_parameter_change"] > 0.0
            and training["tracking_critics_max_parameter_change"] > 0.0
            and training["secondary_critics_max_parameter_change"] > 0.0
        ),
        "all_learning_updates_finite": training["all_updates_finite"],
        "all_validation_sessions_complete_finite_without_force_limit": all(
            row["completed_by_time_limit"]
            and row["finite"]
            and not row["numerical_failure"]
            and row["robot_force_limit_count"] == 0
            for row in validation_rows
        ),
        "balanced_phase_coverage": (
            all(
                row["episode_count"] == train_episodes // 4
                for row in training["phase_episode_counts"]
            )
            and len(training["phase_episode_counts"]) == 4
        ),
    }
    if run_maximum_assistance_validation:
        integrity_gates["paired_validation_provenance_exact"] = (
            _provenance(learned) == _provenance(maximum)
        )
    if stratified_warmup:
        expected_count = (
            warmup_episodes * decisions_per_episode(config)
        ) // (4 * len(RESIDUAL_GRID))
        integrity_gates["stratified_warmup_exact_per_phase_action_coverage"] = bool(
            len(training["warmup_phase_action_counts"]) == 4
            and all(
                row["action_counts"]
                == [expected_count] * len(RESIDUAL_GRID)
                for row in training["warmup_phase_action_counts"]
            )
        )
    if progress_evaluation_episodes:
        progress_rows = training["progress_evaluations"]
        integrity_gates["zero_update_progress_evaluations_complete"] = bool(
            [row["episode_number"] for row in progress_rows]
            == list(progress_evaluation_episodes)
            and all(
                _ordered_trace_complete(row["validation"]["episodes"])
                and all(
                    episode["completed_by_time_limit"]
                    and episode["finite"]
                    and not episode["numerical_failure"]
                    and episode["robot_force_limit_count"] == 0
                    for episode in row["validation"]["episodes"]
                )
                for row in progress_rows
            )
        )
    performance_gates = {
        "learned_all_sessions_recovered_into_20mm": all(
            row["recovered_within_session"] for row in learned["episodes"]
        ),
        "learned_post_recovery_median_within_20mm": all(
            row["post_recovery_median_tracking_error_m"] is not None
            and row["post_recovery_median_tracking_error_m"] <= TOLERANCE_M
            for row in learned["episodes"]
        ),
        "assistance_reduced_after_recovery": (
            bool(
                learned["post_recovery_mean_robot_force_n"] is not None
                and maximum["post_recovery_mean_robot_force_n"] is not None
                and learned["post_recovery_mean_robot_force_n"]
                < maximum["post_recovery_mean_robot_force_n"]
            )
            if run_maximum_assistance_validation
            else None
        ),
    }
    primary_gates = dict(integrity_gates)
    if not mechanism_diagnostic_only:
        primary_gates.update(performance_gates)
    if require_ordered_trace_gate:
        primary_gates["ordered_time_aligned_action_outcome_trace_persisted"] = bool(
            _ordered_trace_complete(training["episodes"])
            and _ordered_trace_complete(validation_rows)
        )
    assert_patient_specific_primary_gates(primary_gates)
    passed = bool(all(primary_gates.values()))
    report = {
        "project": "V10",
        "paper_aan_trace_schema": PAPER_AAN_TRACE_SCHEMA,
        "simulation_paper_trace_schema": SIMULATION_PAPER_TRACE_SCHEMA,
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": scope,
        "contract": str(contract_path.resolve()),
        "physical_impedance": {
            "base_k_n_per_m": float(config.base_k_n_per_m),
            "base_d_n_s_per_m": float(config.base_d_n_s_per_m),
            "base_m_kg": float(config.base_m_kg),
            "minimum_k_n_per_m": float(
                config.base_k_n_per_m * (1.0 + float(np.min(RESIDUAL_GRID)))
            ),
            "maximum_k_n_per_m": float(
                config.base_k_n_per_m * (1.0 + float(np.max(RESIDUAL_GRID)))
            ),
        },
        "algorithm": {
            "name": "task-first recurrent discrete SAC with feasibility mask",
            "history_steps": HISTORY_STEPS,
            "history_seconds": HISTORY_STEPS * 0.5,
            "decision_interval_seconds": 0.5,
            "residual_grid": RESIDUAL_GRID.tolist(),
            "objective_order": (
                [
                    "predicted fraction above 20mm at most 0.5",
                    "maximum predicted patient active task support among feasible actions",
                ]
                if secondary_objective
                == "maximum_patient_active_task_support"
                else [
                    "predicted fraction above 20mm at most 0.5",
                    "minimum predicted robot force among feasible actions",
                ]
            ),
            "weighted_tracking_force_sum": False,
            "ideal_selector_training_labels": 0,
            "learning_target_path": {
        "tracking": "25 physical errors -> current decision-block fraction above 20 mm -> replay -> one-step tracking twin-Critic target",
                "secondary": (
                    "25 patient active task-support samples -> block mean -> replay -> discounted support twin-Critic target"
                    if secondary_objective
                    == "maximum_patient_active_task_support"
                    else "25 robot-force norms -> block mean -> replay -> discounted force twin-Critic target"
                ),
                "actor": (
                    "tracking feasibility mask first; maximize predicted patient active task support only inside feasible actions"
                    if secondary_objective
                    == "maximum_patient_active_task_support"
                    else "tracking feasibility mask first; minimize predicted force only inside feasible actions"
                ),
                "environment_scalar_reward_used_for_updates": False,
            },
            "environment_reward_audit_path": "physical-step reward components -> discounted 0.5 s macro totals -> ordered trace only",
            "decision_discount_gamma": float(learner.gamma),
            "tracking_target_profile": learner.tracking_target_profile,
            "train_episodes": train_episodes,
            "warmup_episodes": warmup_episodes,
            "updates_per_episode": updates_per_episode,
            "replay_capacity": replay_capacity,
            "stratified_warmup": stratified_warmup,
            "entropy_fraction_schedule": (
                {
                    "start": entropy_fraction_start,
                    "end": entropy_fraction_end,
                }
                if entropy_fraction_start is not None
                else None
            ),
            "progress_evaluation_episodes": list(progress_evaluation_episodes),
            "maximum_assistance_validation_reused": bool(
                not run_maximum_assistance_validation
            ),
        },
        "training": training,
        "validation": {
            "learned": learned,
            "descriptive_maximum_assistance": maximum,
            "patient_specific_branch_diagnostic": {"status": "pending"},
        },
        "primary_gates": primary_gates,
        "descriptive_performance_checks": performance_gates,
        "gate_profile": (
            "mechanism_integrity_only"
            if mechanism_diagnostic_only
            else "approved_task_first_performance"
        ),
        "all_gates_passed": passed,
        "decision": (
            (
                "mechanism diagnostic completed; inspect descriptive closed-loop outcomes before any continuation"
                if passed
                else "stop; mechanism diagnostic did not complete"
            )
            if mechanism_diagnostic_only
            else (
                "discrete learning mechanism passed; continuous design may follow"
                if passed
                else "stop; discrete learning mechanism did not pass"
            )
        ),
        "model_retained": bool(passed and retain_model),
        "training_checkpoint": str(training_checkpoint_path.resolve()),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                contract_path,
                ROOT / "src" / "v10_candidates" / "task_first_discrete_sac.py",
                ROOT / "src" / "v10_env" / "env.py",
                ROOT / "src" / "v10_candidates" / "cost_bearing_replay.py",
                Path(__file__),
                *(tuple() if runner_source_path is None else (runner_source_path,)),
            )
        },
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    if passed and retain_model:
        torch.save(
            {
                "project": "V10",
                "paper_aan_trace_schema": PAPER_AAN_TRACE_SCHEMA,
                "simulation_paper_trace_schema": SIMULATION_PAPER_TRACE_SCHEMA,
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "residual_grid": RESIDUAL_GRID,
                "history_steps": HISTORY_STEPS,
                "physical_impedance": {
                    "base_k_n_per_m": float(config.base_k_n_per_m),
                    "base_d_n_s_per_m": float(config.base_d_n_s_per_m),
                    "base_m_kg": float(config.base_m_kg),
                },
                "learner": learner.state_dict(),
            },
            model_path,
        )
    if run_branch_diagnostic:
        try:
            branch_diagnostic = _patient_specific_branch_diagnostic(
                config, normalized_grid, learner
            )
            report["validation"]["patient_specific_branch_diagnostic"] = {
                "status": "completed",
                **branch_diagnostic,
            }
        except Exception as error:
            report["validation"]["patient_specific_branch_diagnostic"] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
    else:
        report["validation"]["patient_specific_branch_diagnostic"] = {
            "status": "not_run_by_contract"
        }
    report["runtime_seconds"] = float(time.perf_counter() - started)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    report = run(CONFIG)
    learned = report["validation"]["learned"]
    branch = report["validation"]["patient_specific_branch_diagnostic"]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "learned_median_tracking_error_m": learned[
                    "median_tracking_error_m"
                ],
                "learned_maximum_tracking_error_m": learned[
                    "maximum_tracking_error_m"
                ],
                "learned_mean_robot_force_n": learned["mean_robot_force_n"],
                "branch_diagnostic_status": branch["status"],
                "exact_measured_best_selection_accuracy": branch.get(
                    "exact_measured_best_selection_accuracy"
                ),
                "report": str(REPORT),
                "model_retained": report["model_retained"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
