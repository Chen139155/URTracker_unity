"""Audit the virtual patient's closed-loop response to robot assistance."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import ConstantResidualController
from v10_policy.scenarios import one_factor_scenarios


def _run_episode(
    config: V10EnvConfig,
    *,
    residual: np.ndarray,
    seed: int,
    reset_options: dict[str, float],
) -> dict[str, float | bool]:
    env = V10AssistEnv(config)
    controller = ConstantResidualController(
        env.action_contract,
        residual,
        name="constant_residual",
    )
    observation, info = env.reset(seed=seed, options=reset_options)
    controller.reset()
    active_force_norms: list[float] = []
    robot_force_norms: list[float] = []
    assistance_fractions: list[float] = []
    errors: list[float] = []
    active_limit_count = 0
    numerical_failure = False
    while True:
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        active_force_norms.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        robot_force_norms.append(
            float(np.linalg.norm(info["robot_command_force_n"]))
        )
        assistance_fractions.append(
            float(info["patient_robot_assistance_fraction"])
        )
        errors.append(float(info["raw_observation"]["e_current_m"]))
        active_limit_count += int(info["patient_active_torque_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        if terminated or truncated:
            break
    env.close()
    count = len(errors)
    return {
        "mean_patient_active_force_n": float(np.mean(active_force_norms)),
        "mean_robot_force_n": float(np.mean(robot_force_norms)),
        "mean_robot_assistance_fraction": float(
            np.mean(assistance_fractions)
        ),
        "mean_error_m": float(np.mean(errors)),
        "time_in_tolerance_fraction": float(
            np.mean(np.asarray(errors) <= 0.02)
        ),
        "active_torque_limit_fraction": float(active_limit_count / count),
        "numerical_failure": numerical_failure,
    }


def main() -> None:
    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=10.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    scenarios = {
        scenario.name: scenario
        for scenario in one_factor_scenarios()
        if scenario.name in ("reference", "ability_low", "engagement_low")
    }
    residuals = {
        "minimum": np.asarray([-0.40]),
        "baseline": np.asarray([0.0]),
        "high_kd": np.asarray([0.50]),
        "maximum": np.asarray([1.00]),
    }
    seeds = (101, 102, 103)
    rows: list[dict[str, object]] = []
    for scenario_name, scenario in scenarios.items():
        for residual_name, residual in residuals.items():
            episodes = [
                _run_episode(
                    config,
                    residual=residual,
                    seed=seed,
                    reset_options=scenario.reset_options(),
                )
                for seed in seeds
            ]
            rows.append(
                {
                    "scenario": scenario_name,
                    "residual": residual_name,
                    "delta_k": float(residual[0]),
                    "damping_scale": float(np.sqrt(1.0 + residual[0])),
                    **{
                        key: float(np.mean([float(row[key]) for row in episodes]))
                        for key in (
                            "mean_patient_active_force_n",
                            "mean_robot_force_n",
                            "mean_robot_assistance_fraction",
                            "mean_error_m",
                            "time_in_tolerance_fraction",
                            "active_torque_limit_fraction",
                        )
                    },
                    "any_numerical_failure": any(
                        bool(row["numerical_failure"]) for row in episodes
                    ),
                }
            )

    by_key = {
        (str(row["scenario"]), str(row["residual"])): row
        for row in rows
    }
    low_engagement_minimum = by_key[("engagement_low", "minimum")]
    low_engagement_high = by_key[("engagement_low", "high_kd")]
    low_ability_minimum = by_key[("ability_low", "minimum")]
    gates = {
        "low_engagement_active_force_increases_when_assistance_is_reduced": (
            float(low_engagement_minimum["mean_patient_active_force_n"])
            > float(low_engagement_high["mean_patient_active_force_n"])
        ),
        "low_engagement_robot_force_decreases_with_lower_impedance": (
            float(low_engagement_minimum["mean_robot_force_n"])
            < float(low_engagement_high["mean_robot_force_n"])
        ),
        "low_ability_reaches_active_torque_limit": (
            float(low_ability_minimum["active_torque_limit_fraction"]) > 0.0
        ),
        "no_numerical_failure": not any(
            bool(row["any_numerical_failure"]) for row in rows
        ),
    }
    report = {
        "scope": "patient_assistance_response_mechanism_gate",
        "episode_seconds": config.episode_seconds,
        "seeds": list(seeds),
        "response_delay": "existing attention-dependent target delay",
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "rows": rows,
    }
    output = ROOT / "reports" / "E0_PATIENT_ASSISTANCE_RESPONSE_AUDIT.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    if not report["all_gates_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
