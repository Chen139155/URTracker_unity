"""Audit a temporary 0.5 s assistance response to a controlled gaze event.

Candidate residuals are applied only during the evidence-defined 0.5 s motor
response window. The residual then returns to zero for a 1.0 s follow-up so
the label does not mistake permanent withdrawal for an event response. This
script does not train or update a policy.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import copy
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_controlled_gaze_onset_value_v10 import (  # noqa: E402
    _bootstrap_mean_interval,
    _file_sha256,
    _physical_vector,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_env.reward import RewardConfig  # noqa: E402


CONFIG_REVISION = "V10-R20260802-03"
SEEDS = tuple(range(20268401, 20268425))
WARMUP_SECONDS = 4.0
WARMUP_JITTER_SECONDS = 2.0
ACTION_WINDOW_SECONDS = 0.50
FOLLOWUP_SECONDS = 1.00
LINEAR_SAFE_ERROR_M = 0.01397966323319469
LINEAR_BUFFER_WEIGHT = 0.08900256274181037


def _scheduled_return(
    base_env: V10AssistEnv,
    candidate_action: np.ndarray,
    *,
    action_steps: int,
    followup_steps: int,
    gamma: float,
    reward_mode: str,
    linear_window_steps: int,
) -> dict[str, float | bool]:
    env = copy.deepcopy(base_env)
    zero_action = np.zeros_like(candidate_action)
    total_return = 0.0
    action_window_return = 0.0
    followup_return = 0.0
    robot_forces = []
    patient_forces = []
    tracking_errors = []
    replacement_fractions = []
    recovery_multipliers = []
    recovered = False
    recovery_step: int | None = None
    force_limited = False
    capacity_limited = False
    error_window: deque[float] = deque(maxlen=linear_window_steps)
    squared_error_sum = 0.0
    reward_defaults = RewardConfig()
    total_steps = action_steps + followup_steps
    for step in range(total_steps):
        action = candidate_action if step < action_steps else zero_action
        _, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            env.close()
            raise RuntimeError("local-response branch ended before follow-up")
        error = float(info["raw_observation"]["e_current_m"])
        squared_error = error**2
        if len(error_window) == error_window.maxlen:
            squared_error_sum -= error_window[0]
        error_window.append(squared_error)
        squared_error_sum += squared_error
        if reward_mode == "linear_candidate":
            rolling_rms_error = float(
                np.sqrt(squared_error_sum / len(error_window))
            )
            buffer_ratio = max(
                rolling_rms_error - LINEAR_SAFE_ERROR_M,
                0.0,
            ) / (reward_defaults.trajectory_tolerance_m - LINEAR_SAFE_ERROR_M)
            excess_ratio = max(
                error - reward_defaults.trajectory_tolerance_m,
                0.0,
            ) / reward_defaults.error_scale_m
            reward = (
                -LINEAR_BUFFER_WEIGHT * buffer_ratio
                -env.cfg.reward_tracking_excess_weight * excess_ratio**2
                + float(info["r_robot_contribution"])
                + float(info["r_action_smoothness"])
            )
        discounted = (gamma**step) * float(reward)
        total_return += discounted
        if step < action_steps:
            action_window_return += discounted
        else:
            followup_return += discounted
        robot_forces.append(
            float(np.linalg.norm(info["robot_command_force_n"]))
        )
        patient_forces.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        tracking_errors.append(error)
        replacement_fractions.append(
            float(info["gaze_patient_support_replacement_fraction"])
        )
        recovery_multipliers.append(
            float(info["gaze_recovery_clock_multiplier"])
        )
        recovered_now = bool(info["gaze_deviation_event_recovery"])
        if recovered_now and recovery_step is None:
            recovery_step = step + 1
        recovered = recovered or recovered_now
        force_limited = force_limited or bool(info["robot_force_limited"])
        capacity_limited = capacity_limited or bool(
            info["patient_active_torque_limited"]
        )
    env.close()
    return {
        "discounted_return": total_return,
        "action_window_discounted_return": action_window_return,
        "followup_discounted_return": followup_return,
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_force_n": float(np.mean(patient_forces)),
        "mean_tracking_error_m": float(np.mean(tracking_errors)),
        "maximum_tracking_error_m": float(np.max(tracking_errors)),
        "maximum_patient_support_replacement_fraction": float(
            np.max(replacement_fractions)
        ),
        "maximum_recovery_clock_multiplier": float(
            np.max(recovery_multipliers)
        ),
        "event_recovered": recovered,
        "event_recovery_seconds_from_branch_start": (
            recovery_step * env.cfg.outer_dt if recovery_step is not None else None
        ),
        "robot_force_limited": force_limited,
        "patient_capacity_limited": capacity_limited,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reward-mode",
        choices=("current", "linear_candidate"),
        default="current",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--followup-seconds",
        type=float,
        default=FOLLOWUP_SECONDS,
    )
    parser.add_argument(
        "--action-window-seconds",
        type=float,
        default=ACTION_WINDOW_SECONDS,
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_path = ROOT / "configs" / "v10_default.yaml"
    base = V10EnvConfig.from_yaml(config_path)
    config = replace(
        base,
        episode_seconds=10.0,
        gaze=replace(base.gaze, event_rates_per_minute=(0.0, 0.0, 0.0)),
    )
    prototype = V10AssistEnv(config)
    feature_names = list(prototype.observation_contract.order)
    gaze_indices = np.asarray(
        [
            index
            for index, name in enumerate(feature_names)
            if name == "e_c_norm" or name.startswith("response_gaze_")
        ],
        dtype=np.int64,
    )
    mechanical_indices = np.asarray(
        [index for index in range(len(feature_names)) if index not in gaze_indices],
        dtype=np.int64,
    )
    residual_grid = np.asarray(
        prototype.action_contract.calibration_residual_grid,
        dtype=np.float64,
    )
    actions = [
        prototype.action_contract.residual_to_normalized([value]).astype(np.float32)
        for value in residual_grid
    ]
    prototype.close()
    if args.action_window_seconds <= 0.0:
        raise ValueError("action-window-seconds must be positive")
    action_steps = int(round(args.action_window_seconds / config.outer_dt))
    if args.followup_seconds <= 0.0:
        raise ValueError("followup-seconds must be positive")
    followup_steps = int(round(args.followup_seconds / config.outer_dt))
    linear_window_steps = int(round(0.50 / config.outer_dt))
    zero_action = np.zeros(1, dtype=np.float32)

    rows = []
    for seed in SEEDS:
        checkpoint_rng = np.random.default_rng(seed + 900_000)
        checkpoint_steps = int(
            round(
                checkpoint_rng.uniform(
                    WARMUP_SECONDS,
                    WARMUP_SECONDS + WARMUP_JITTER_SECONDS,
                )
                / config.outer_dt
            )
        )
        env = V10AssistEnv(config, seed=seed)
        observation, info = env.reset(
            seed=seed,
            options={
                "ability": 0.80,
                "engagement_level": 0.95,
                "attention_level": 0.60,
                "trajectory_period_seconds": 8.0,
            },
        )
        for _ in range(checkpoint_steps):
            observation, _, terminated, truncated, info = env.step(zero_action)
            if terminated or truncated:
                env.close()
                raise RuntimeError("warmup ended before local-response checkpoint")

        normal = copy.deepcopy(env)
        event = copy.deepcopy(env)
        event.gaze.force_deviation_event_on_next_update_for_audit()
        normal_observation = observation.copy()
        event_observation = observation.copy()
        normal_info = copy.deepcopy(info)
        event_info = copy.deepcopy(info)
        for _ in range(2):
            normal_observation, _, nt, nx, normal_info = normal.step(zero_action)
            event_observation, _, et, ex, event_info = event.step(zero_action)
            if nt or nx or et or ex:
                raise RuntimeError("paired onset step ended unexpectedly")
            if bool(event_info["gaze_deviation_event_onset"]):
                break
        else:
            raise RuntimeError("controlled event did not start at the next update")

        normal_outcomes = [
            _scheduled_return(
                normal,
                action,
                action_steps=action_steps,
                followup_steps=followup_steps,
                gamma=config.reward_discount_gamma,
                reward_mode=args.reward_mode,
                linear_window_steps=linear_window_steps,
            )
            for action in actions
        ]
        event_outcomes = [
            _scheduled_return(
                event,
                action,
                action_steps=action_steps,
                followup_steps=followup_steps,
                gamma=config.reward_discount_gamma,
                reward_mode=args.reward_mode,
                linear_window_steps=linear_window_steps,
            )
            for action in actions
        ]
        normal_returns = np.asarray(
            [outcome["discounted_return"] for outcome in normal_outcomes],
            dtype=np.float64,
        )
        event_returns = np.asarray(
            [outcome["discounted_return"] for outcome in event_outcomes],
            dtype=np.float64,
        )
        normal_best = float(residual_grid[int(np.argmax(normal_returns))])
        event_best = float(residual_grid[int(np.argmax(event_returns))])
        rows.append(
            {
                "seed": seed,
                "checkpoint_seconds": checkpoint_steps * config.outer_dt,
                "physical_max_abs_difference": float(
                    np.max(
                        np.abs(
                            _physical_vector(event_info)
                            - _physical_vector(normal_info)
                        )
                    )
                ),
                "mechanical_observation_max_abs_difference": float(
                    np.max(
                        np.abs(
                            event_observation[mechanical_indices]
                            - normal_observation[mechanical_indices]
                        )
                    )
                ),
                "gaze_observation_l2_difference": float(
                    np.linalg.norm(
                        event_observation[gaze_indices]
                        - normal_observation[gaze_indices]
                    )
                ),
                "event_onset_increment_relative_error": float(
                    event_info["gaze_event_onset_increment_relative_error"]
                ),
                "normal_best_delta_k": normal_best,
                "event_best_delta_k": event_best,
                "event_minus_normal_best_delta_k": event_best - normal_best,
                "normal_outcomes": normal_outcomes,
                "event_outcomes": event_outcomes,
            }
        )
        env.close()
        normal.close()
        event.close()

    effects = np.asarray(
        [row["event_minus_normal_best_delta_k"] for row in rows],
        dtype=np.float64,
    )
    interval = _bootstrap_mean_interval(effects)
    lower_index = int(np.argmin(residual_grid))
    upper_index = int(np.argmax(residual_grid))
    low_recovery = np.mean(
        [row["event_outcomes"][lower_index]["event_recovered"] for row in rows]
    )
    high_recovery = np.mean(
        [row["event_outcomes"][upper_index]["event_recovered"] for row in rows]
    )
    low_recovery_times = [
        row["event_outcomes"][lower_index][
            "event_recovery_seconds_from_branch_start"
        ]
        for row in rows
        if row["event_outcomes"][lower_index][
            "event_recovery_seconds_from_branch_start"
        ]
        is not None
    ]
    high_recovery_times = [
        row["event_outcomes"][upper_index][
            "event_recovery_seconds_from_branch_start"
        ]
        for row in rows
        if row["event_outcomes"][upper_index][
            "event_recovery_seconds_from_branch_start"
        ]
        is not None
    ]
    low_patient_force = np.mean(
        [
            row["event_outcomes"][lower_index]["mean_patient_active_force_n"]
            for row in rows
        ]
    )
    high_patient_force = np.mean(
        [
            row["event_outcomes"][upper_index]["mean_patient_active_force_n"]
            for row in rows
        ]
    )
    all_outcomes = [
        outcome
        for row in rows
        for branch in ("normal_outcomes", "event_outcomes")
        for outcome in row[branch]
    ]
    gates = {
        "identical_physical_state_at_observable_onset": all(
            row["physical_max_abs_difference"] <= 1.0e-12 for row in rows
        ),
        "identical_mechanical_policy_features_at_observable_onset": all(
            row["mechanical_observation_max_abs_difference"] <= 1.0e-12
            for row in rows
        ),
        "observable_gaze_features_differ_at_onset": all(
            row["gaze_observation_l2_difference"] > 0.0 for row in rows
        ),
        "every_event_crosses_measured_onset_threshold": all(
            row["event_onset_increment_relative_error"]
            >= config.gaze.event_onset_increment_relative_error - 1.0e-12
            for row in rows
        ),
        "temporary_response_prefers_less_assistance": bool(
            interval[1] < 0.0
        ),
        "lower_assistance_does_not_reduce_event_recovery": (
            bool(low_recovery >= high_recovery)
        ),
        "lower_assistance_increases_patient_active_force": bool(
            low_patient_force > high_patient_force
        ),
        "all_branches_remain_inside_recoverable_tracking_range": all(
            outcome["maximum_tracking_error_m"]
            <= config.gaze.recoverable_tracking_error_m
            for outcome in all_outcomes
        ),
        "no_robot_force_limits": all(
            not outcome["robot_force_limited"] for outcome in all_outcomes
        ),
    }
    report = {
        "scope": "controlled_gaze_patient_compensation_response_audit",
        "training_started": False,
        "project": "V10",
        "configuration_revision": CONFIG_REVISION,
        "reward_mode": args.reward_mode,
        "linear_candidate_reward": (
            {
                "safe_error_m": LINEAR_SAFE_ERROR_M,
                "buffer_weight": LINEAR_BUFFER_WEIGHT,
                "buffer_shape": "linear",
                "rolling_rms_window_seconds": 0.50,
                "tracking_excess": "current quadratic excess penalty",
                "robot_contribution": "current executed-force quadratic penalty",
                "action_smoothness": "current L1 action-change penalty",
            }
            if args.reward_mode == "linear_candidate"
            else None
        ),
        "observation_contract": "0.4-direct",
        "observation_profile": config.observation_profile,
        "action_contract": "0.4-range-calibrated",
        "action_profile": config.action_profile,
        "config_source": str(config_path.resolve()),
        "config_sha256": _file_sha256(config_path),
        "seeds": list(SEEDS),
        "checkpoint_range_seconds": [4.0, 6.0],
        "candidate_action_window_seconds": args.action_window_seconds,
        "zero_residual_followup_seconds": args.followup_seconds,
        "residual_grid": residual_grid.tolist(),
        "event_minus_normal_best_delta_k": {
            "mean": float(np.mean(effects)),
            "pair_bootstrap_95_interval": interval,
            "negative_pair_fraction": float(np.mean(effects < 0.0)),
            "equal_pair_fraction": float(np.mean(effects == 0.0)),
        },
        "event_recovery_fraction": {
            "minimum_delta_k": float(low_recovery),
            "maximum_delta_k": float(high_recovery),
        },
        "event_recovery_seconds_among_recovered": {
            "minimum_delta_k_mean": (
                float(np.mean(low_recovery_times)) if low_recovery_times else None
            ),
            "maximum_delta_k_mean": (
                float(np.mean(high_recovery_times)) if high_recovery_times else None
            ),
            "minimum_delta_k_count": len(low_recovery_times),
            "maximum_delta_k_count": len(high_recovery_times),
        },
        "event_patient_active_force_n": {
            "minimum_delta_k": float(low_patient_force),
            "maximum_delta_k": float(high_patient_force),
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "rows": rows,
        "next_step": (
            "build a separately identified controlled-onset supplement"
            if all(gates.values())
            else "stop before dataset supplementation or policy training"
        ),
    }
    output = args.output or (
        ROOT
        / "reports"
        / "E1_CONTROLLED_GAZE_PATIENT_RESPONSE_AUDIT.json"
    )
    if not output.is_absolute():
        output = ROOT / output
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps(report["event_minus_normal_best_delta_k"], indent=2))
    print(json.dumps(report["event_recovery_fraction"], indent=2))
    print(json.dumps(report["event_patient_active_force_n"], indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
