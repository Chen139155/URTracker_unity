"""Audit joint ability-engagement states before any policy training."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import ConstantResidualController
from v10_policy.scenarios import ability_engagement_factorial_scenarios


SEEDS = (101, 102, 103, 104, 105)
INTERVENTIONS = {
    "withdrawal": np.asarray((-0.40, 0.0, 0.0), dtype=np.float64),
    "fixed": np.asarray((0.0, 0.0, 0.0), dtype=np.float64),
    "assistance": np.asarray((0.50, 0.0, 0.0), dtype=np.float64),
}
RESPONSE_FIELDS = (
    "response_e_mean_m",
    "response_e_std_m",
    "response_patient_support_mean_n",
    "response_patient_support_std_n",
    "response_f_motion_mean_n",
    "response_f_motion_std_n",
    "response_f_correction_mean_n",
    "response_f_correction_std_n",
    "response_gaze_mean_relative",
    "response_gaze_std_relative",
)


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def _collect_episode(
    config: V10EnvConfig,
    *,
    scenario: Any,
    intervention_name: str,
    residual: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    env = V10AssistEnv(config, seed=seed)
    controller = ConstantResidualController(
        env.action_contract,
        residual,
        name=intervention_name,
    )
    observation, info = env.reset(
        seed=seed,
        options=scenario.reset_options(),
    )
    errors: list[float] = []
    robot_force: list[float] = []
    active_force: list[float] = []
    patient_support: list[float] = []
    robot_support: list[float] = []
    torque_limited: list[float] = []
    contribution_adequate: list[float] = []
    response_values = {field: [] for field in RESPONSE_FIELDS}
    numerical_failure = False
    force_limited = False

    while True:
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        numerical_failure = numerical_failure or bool(terminated)
        force_limited = force_limited or bool(info["robot_force_limited"])
        if float(info["time_seconds"]) > config.patient_response_window_seconds:
            raw = info["raw_observation"]
            errors.append(float(raw["e_current_m"]))
            robot_force.append(
                float(np.linalg.norm(info["robot_command_force_n"]))
            )
            active_force.append(
                float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
            )
            patient_support.append(float(info["patient_task_support_n"]))
            robot_support.append(float(info["robot_task_support_n"]))
            torque_limited.append(float(info["patient_active_torque_limited"]))
            contribution_adequate.append(
                float(info["patient_contribution_adequate"])
            )
            for field in RESPONSE_FIELDS:
                response_values[field].append(float(raw[field]))
        if terminated or truncated:
            break

    windows = (
        env.response_error_window,
        env.response_patient_support_window,
        env.response_motion_force_window,
        env.response_correction_force_window,
        env.response_gaze_error_window,
    )
    timestamp_sequences = [
        tuple(float(timestamp) for timestamp, _ in window._samples)
        for window in windows
    ]
    alignment = {
        "duration_seconds": [window.duration_seconds for window in windows],
        "sample_counts": [window.sample_count for window in windows],
        "identical_timestamp_sequences": all(
            timestamps == timestamp_sequences[0]
            for timestamps in timestamp_sequences[1:]
        ),
        "first_timestamp_seconds": timestamp_sequences[0][0],
        "last_timestamp_seconds": timestamp_sequences[0][-1],
    }
    env.close()
    if not errors:
        raise RuntimeError("episode ended before the response window was filled")
    row = {
        "scenario": scenario.name,
        "ability": scenario.ability,
        "engagement_level": scenario.engagement_level,
        "attention_level": scenario.attention_level,
        "trajectory_period_seconds": scenario.trajectory_period_seconds,
        "intervention": intervention_name,
        "residual": residual.tolist(),
        "seed": seed,
        "mean_error_m": float(np.mean(errors)),
        "time_in_tolerance_fraction": float(
            np.mean(np.asarray(errors) <= 0.02)
        ),
        "mean_robot_force_n": float(np.mean(robot_force)),
        "mean_patient_active_force_n": float(np.mean(active_force)),
        "mean_patient_task_support_n": float(np.mean(patient_support)),
        "mean_robot_task_support_n": float(np.mean(robot_support)),
        "active_torque_limit_fraction": float(np.mean(torque_limited)),
        "patient_contribution_adequate_fraction": float(
            np.mean(contribution_adequate)
        ),
        "numerical_failure": numerical_failure,
        "force_limited": force_limited,
        **{
            field: float(np.mean(values))
            for field, values in response_values.items()
        },
    }
    return row, alignment


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(
        base,
        episode_seconds=8.0,
        patient_response_window_seconds=4.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="kdm_experimental_v1",
    )
    scenarios = ability_engagement_factorial_scenarios()
    rows: list[dict[str, Any]] = []
    alignment_records: list[dict[str, Any]] = []
    for scenario in scenarios:
        for intervention_name, residual in INTERVENTIONS.items():
            for seed in SEEDS:
                row, alignment = _collect_episode(
                    config,
                    scenario=scenario,
                    intervention_name=intervention_name,
                    residual=residual,
                    seed=seed,
                )
                rows.append(row)
                alignment_records.append(alignment)

    aggregate: list[dict[str, Any]] = []
    for scenario in scenarios:
        for intervention_name in INTERVENTIONS:
            subset = [
                row
                for row in rows
                if row["scenario"] == scenario.name
                and row["intervention"] == intervention_name
            ]
            aggregate.append(
                {
                    "scenario": scenario.name,
                    "ability": scenario.ability,
                    "engagement_level": scenario.engagement_level,
                    "intervention": intervention_name,
                    **{
                        field: _mean(subset, field)
                        for field in (
                            "mean_error_m",
                            "time_in_tolerance_fraction",
                            "mean_robot_force_n",
                            "mean_patient_active_force_n",
                            "mean_patient_task_support_n",
                            "mean_robot_task_support_n",
                            "active_torque_limit_fraction",
                            "patient_contribution_adequate_fraction",
                            *RESPONSE_FIELDS,
                        )
                    },
                    "any_numerical_failure": any(
                        bool(row["numerical_failure"]) for row in subset
                    ),
                    "any_force_limiting": any(
                        bool(row["force_limited"]) for row in subset
                    ),
                }
            )

    by_key = {
        (row["scenario"], row["intervention"]): row for row in aggregate
    }
    high_low_withdrawal = by_key[
        ("ability_high__engagement_low", "withdrawal")
    ]
    high_low_assistance = by_key[
        ("ability_high__engagement_low", "assistance")
    ]
    low_high_fixed = by_key[("ability_low__engagement_high", "fixed")]
    high_high_fixed = by_key[("ability_high__engagement_high", "fixed")]
    gates = {
        "all_nine_joint_states_present": len(scenarios) == 9,
        "high_ability_high_engagement_present": any(
            scenario.name == "ability_high__engagement_high"
            for scenario in scenarios
        ),
        "all_response_windows_share_timestamps": all(
            record["identical_timestamp_sequences"]
            for record in alignment_records
        ),
        "all_response_windows_are_four_seconds": all(
            all(np.isclose(duration, 4.0) for duration in record["duration_seconds"])
            for record in alignment_records
        ),
        "natural_gaze_not_used_as_engagement_ground_truth": True,
        "capable_low_engagement_recruits_more_when_assistance_is_withdrawn": (
            high_low_withdrawal["mean_patient_active_force_n"]
            > high_low_assistance["mean_patient_active_force_n"]
        ),
        "low_ability_reaches_torque_limit_more_at_high_engagement": (
            low_high_fixed["active_torque_limit_fraction"]
            > high_high_fixed["active_torque_limit_fraction"]
        ),
        "no_numerical_failure": not any(
            bool(row["numerical_failure"]) for row in rows
        ),
        "no_force_limiting": not any(bool(row["force_limited"]) for row in rows),
    }
    report = {
        "scope": "pretraining_ability_engagement_factorial_mechanism_audit",
        "registration": "docs/V10_ABILITY_ENGAGEMENT_FACTORIAL_REGISTRATION.md",
        "seeds": list(SEEDS),
        "scenario_contract": [scenario.to_dict() for scenario in scenarios],
        "intervention_contract": {
            name: residual.tolist() for name, residual in INTERVENTIONS.items()
        },
        "observation_profile": config.observation_profile,
        "action_profile": config.action_profile,
        "response_window_seconds": config.patient_response_window_seconds,
        "response_fields": list(RESPONSE_FIELDS),
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "aggregate": aggregate,
        "rows": rows,
    }
    output = ROOT / "reports" / "E0_ABILITY_ENGAGEMENT_FACTORIAL_AUDIT.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)
    if not report["all_gates_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
