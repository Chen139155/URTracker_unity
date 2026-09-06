"""Screen the candidate gaze-recovery response to assistance withdrawal.

This controlled intervention is not policy training. Each trial holds a high
stiffness residual until the first gaze-deviation event. The fixed branch
keeps that residual, while the withdrawal branch requests the minimum
stiffness residual after onset. The paired branches share the same seed and
pre-event trajectory.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402


GAIN_LEVELS = (0.0, 0.5, 1.0, 2.0)
TRIALS_PER_LEVEL = 8
SEED_START = 20268001
PRE_EVENT_STABILITY_SECONDS = 1.0
MAX_EPISODE_SECONDS = 6.0


def _intervention_actions(env: V10AssistEnv) -> tuple[np.ndarray, np.ndarray]:
    high = np.zeros(env.action_space.shape, dtype=np.float32)
    low = np.zeros(env.action_space.shape, dtype=np.float32)
    stiffness_index = env.action_contract.order.index("delta_k")
    high[stiffness_index] = 1.0
    low[stiffness_index] = -1.0
    return high, low


def _run_first_event(
    config: V10EnvConfig,
    *,
    seed: int,
    withdraw_after_onset: bool,
) -> dict[str, float | bool]:
    env = V10AssistEnv(config, seed=seed)
    _, _ = env.reset(
        seed=seed,
        options={
            "ability": 0.90,
            "engagement_level": 0.80,
            "attention_level": 0.60,
            "trajectory_period_seconds": 10.0,
            "initial_phase_rad": float((seed * 0.61803398875) % (2.0 * np.pi)),
            "initial_joint_offset_rad": [0.001, -0.001],
        },
    )
    high_action, low_action = _intervention_actions(env)
    event_started = False
    onset_step = -1
    event_rows: list[dict[str, float]] = []
    numerical_failure = False
    robot_force_limited = False
    patient_capacity_limited = False

    for step in range(config.max_steps):
        action = (
            low_action
            if withdraw_after_onset and event_started
            else high_action
        )
        _, _, terminated, truncated, info = env.step(action)
        numerical_failure = numerical_failure or bool(terminated)
        robot_force_limited = robot_force_limited or bool(
            info["robot_force_limited"]
        )
        if info["gaze_deviation_event_onset"]:
            if event_started:
                raise RuntimeError("gaze event retriggered before recovery")
            event_started = True
            onset_step = step
        if event_started:
            patient_capacity_limited = patient_capacity_limited or bool(
                info["patient_active_torque_limited"]
            )
            event_rows.append(
                {
                    "robot_force_n": float(
                        np.linalg.norm(info["robot_command_force_n"])
                    ),
                    "patient_active_force_n": float(
                        np.linalg.norm(info["patient_active_endpoint_force_n"])
                    ),
                    "tracking_error_m": float(
                        info["raw_observation"]["e_current_m"]
                    ),
                    "withdrawal_fraction": float(
                        info["gaze_assistance_withdrawal_fraction"]
                    ),
                    "recovery_clock_multiplier": float(
                        info["gaze_recovery_clock_multiplier"]
                    ),
                }
            )
        if info["gaze_deviation_event_recovery"]:
            recovery_step = step
            break
        if terminated or truncated:
            recovery_step = -1
            break
    else:
        recovery_step = -1

    env.close()
    recovered = onset_step >= 0 and recovery_step >= onset_step
    if not recovered or not event_rows:
        return {
            "event_found": onset_step >= 0,
            "event_recovered": False,
            "event_duration_seconds": float("nan"),
            "mean_robot_force_n": float("nan"),
            "mean_patient_active_force_n": float("nan"),
            "mean_tracking_error_m": float("nan"),
            "maximum_tracking_error_m": float("nan"),
            "mean_withdrawal_fraction": float("nan"),
            "maximum_recovery_clock_multiplier": float("nan"),
            "patient_capacity_limited": patient_capacity_limited,
            "robot_force_limited": robot_force_limited,
            "numerical_failure": numerical_failure,
        }

    def values(name: str) -> np.ndarray:
        return np.asarray([row[name] for row in event_rows], dtype=np.float64)

    return {
        "event_found": True,
        "event_recovered": True,
        "event_duration_seconds": float(
            (recovery_step - onset_step) * config.outer_dt
        ),
        "mean_robot_force_n": float(np.mean(values("robot_force_n"))),
        "mean_patient_active_force_n": float(
            np.mean(values("patient_active_force_n"))
        ),
        "mean_tracking_error_m": float(
            np.mean(values("tracking_error_m"))
        ),
        "maximum_tracking_error_m": float(
            np.max(values("tracking_error_m"))
        ),
        "mean_withdrawal_fraction": float(
            np.mean(values("withdrawal_fraction"))
        ),
        "maximum_recovery_clock_multiplier": float(
            np.max(values("recovery_clock_multiplier"))
        ),
        "patient_capacity_limited": patient_capacity_limited,
        "robot_force_limited": robot_force_limited,
        "numerical_failure": numerical_failure,
    }


def _summarize(rows: list[dict[str, float | bool]]) -> dict[str, object]:
    numeric_names = (
        "event_duration_seconds",
        "mean_robot_force_n",
        "mean_patient_active_force_n",
        "mean_tracking_error_m",
        "maximum_tracking_error_m",
        "mean_withdrawal_fraction",
        "maximum_recovery_clock_multiplier",
    )
    summary: dict[str, object] = {}
    for name in numeric_names:
        values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        summary[name] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
    for name in (
        "event_found",
        "event_recovered",
        "patient_capacity_limited",
        "robot_force_limited",
        "numerical_failure",
    ):
        summary[f"{name}_fraction"] = float(
            np.mean([bool(row[name]) for row in rows])
        )
    return summary


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    conditions: list[dict[str, object]] = []
    for gain in GAIN_LEVELS:
        config = replace(
            base,
            episode_seconds=MAX_EPISODE_SECONDS,
            gaze=replace(
                base.gaze,
                event_rates_per_minute=(22.0, 22.0, 22.0),
                recovery_stability_seconds=PRE_EVENT_STABILITY_SECONDS,
                recovery_withdrawal_gain=gain,
            ),
        )
        fixed_rows = []
        withdrawal_rows = []
        for trial in range(TRIALS_PER_LEVEL):
            seed = SEED_START + trial
            print(
                f"gain={gain:.1f} trial={trial + 1}/{TRIALS_PER_LEVEL}",
                flush=True,
            )
            fixed_rows.append(
                _run_first_event(
                    config,
                    seed=seed,
                    withdraw_after_onset=False,
                )
            )
            withdrawal_rows.append(
                _run_first_event(
                    config,
                    seed=seed,
                    withdraw_after_onset=True,
                )
            )
        paired_duration_change = np.asarray(
            [
                float(withdrawal["event_duration_seconds"])
                - float(fixed["event_duration_seconds"])
                for fixed, withdrawal in zip(
                    fixed_rows,
                    withdrawal_rows,
                    strict=True,
                )
            ],
            dtype=np.float64,
        )
        conditions.append(
            {
                "recovery_withdrawal_gain": gain,
                "fixed": _summarize(fixed_rows),
                "withdrawal": _summarize(withdrawal_rows),
                "paired_event_duration_change_seconds": {
                    "mean": float(np.mean(paired_duration_change)),
                    "median": float(np.median(paired_duration_change)),
                    "minimum": float(np.min(paired_duration_change)),
                    "maximum": float(np.max(paired_duration_change)),
                },
                "paired_trials": [
                    {"fixed": fixed, "withdrawal": withdrawal}
                    for fixed, withdrawal in zip(
                        fixed_rows,
                        withdrawal_rows,
                        strict=True,
                    )
                ],
            }
        )

    by_gain = {
        float(condition["recovery_withdrawal_gain"]): condition
        for condition in conditions
    }
    zero = by_gain[0.0]
    candidate = by_gain[1.0]
    withdrawal_medians = [
        float(
            by_gain[gain]["withdrawal"]["event_duration_seconds"]["median"]
        )
        for gain in GAIN_LEVELS
    ]
    candidate_fixed = candidate["fixed"]
    candidate_withdrawal = candidate["withdrawal"]
    gates = {
        "all_controlled_events_found_and_recovered": all(
            condition[branch]["event_found_fraction"] == 1.0
            and condition[branch]["event_recovered_fraction"] == 1.0
            for condition in conditions
            for branch in ("fixed", "withdrawal")
        ),
        "zero_gain_does_not_change_recovery_duration": bool(
            abs(
                float(
                    zero["paired_event_duration_change_seconds"]["mean"]
                )
            )
            < 1.0e-12
        ),
        "withdrawal_recovery_duration_is_monotonic_with_gain": bool(
            np.all(np.diff(withdrawal_medians) <= 1.0e-12)
        ),
        "unit_gain_shortens_recovery": bool(
            candidate["paired_event_duration_change_seconds"]["maximum"] < 0.0
        ),
        "minimum_half_second_state_is_preserved": all(
            condition[branch]["event_duration_seconds"]["minimum"] >= 0.50
            for condition in conditions
            for branch in ("fixed", "withdrawal")
        ),
        "unit_gain_withdrawal_reduces_robot_force": bool(
            candidate_withdrawal["mean_robot_force_n"]["mean"]
            < candidate_fixed["mean_robot_force_n"]["mean"]
        ),
        "unit_gain_withdrawal_increases_patient_active_force": bool(
            candidate_withdrawal["mean_patient_active_force_n"]["mean"]
            > candidate_fixed["mean_patient_active_force_n"]["mean"]
        ),
        "unit_gain_remains_in_recoverable_error_range": bool(
            candidate_withdrawal["maximum_tracking_error_m"]["maximum"]
            <= base.gaze.recoverable_tracking_error_m
        ),
        "no_capacity_force_or_numerical_limits": all(
            condition[branch]["patient_capacity_limited_fraction"] == 0.0
            and condition[branch]["robot_force_limited_fraction"] == 0.0
            and condition[branch]["numerical_failure_fraction"] == 0.0
            for condition in conditions
            for branch in ("fixed", "withdrawal")
        ),
    }
    report = {
        "scope": "gaze_recovery_assistance_withdrawal_gain_screen",
        "training_started": False,
        "mechanism": {
            "controlled_event_onset": (
                "high event hazard after one second of stable normal gaze"
            ),
            "fixed_branch": "keep maximum normalized stiffness action",
            "withdrawal_branch": (
                "request minimum normalized stiffness action after event onset"
            ),
            "candidate_gain_interpretation": (
                "gain 1.0 makes full withdrawal of event-onset robot support "
                "double the recovery clock while eligibility holds"
            ),
            "minimum_deviation_duration_seconds": (
                base.gaze.minimum_event_duration_seconds
            ),
        },
        "gain_levels": list(GAIN_LEVELS),
        "trials_per_level": TRIALS_PER_LEVEL,
        "seed_range": [SEED_START, SEED_START + TRIALS_PER_LEVEL - 1],
        "conditions": conditions,
        "candidate_gain": 1.0,
        "selection_basis": (
            "predeclared unit interpretation; other levels are sensitivity checks"
        ),
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "next_step": (
            "rescreen reaction delay under stateful event durations"
            if all(gates.values())
            else "stop before policy training and revise recovery mechanism"
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_RECOVERY_GAIN_SCREEN.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output, flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
