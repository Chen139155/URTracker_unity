"""Verify the physical effect of the experimental equivalent-inertia action."""

from __future__ import annotations

import argparse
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


def run_episode(
    *,
    config: V10EnvConfig,
    seed: int,
    reset_options: dict[str, float],
    delta_m: float,
) -> dict[str, object]:
    env = V10AssistEnv(config, seed=seed)
    controller = ConstantResidualController(
        env.action_contract,
        np.asarray([0.0, 0.0, delta_m], dtype=np.float64),
        name=f"delta_m_{delta_m:+.2f}",
    )
    observation, info = env.reset(seed=seed, options=reset_options)
    inertia_force_norms: list[float] = []
    endpoint_acceleration_norms: list[float] = []
    controller_valid_count = 0
    force_limited_count = 0
    numerical_failure = False
    step_count = 0
    while True:
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        inertia_force_norms.append(
            float(np.linalg.norm(info["robot_inertia_force_n"]))
        )
        if info["endpoint_acceleration_valid"]:
            endpoint_acceleration_norms.append(
                float(np.linalg.norm(info["endpoint_acceleration_mps2"]))
            )
        controller_valid_count += int(
            info["controller_endpoint_acceleration_valid"]
        )
        force_limited_count += int(info["robot_force_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        step_count += 1
        if terminated or truncated:
            break
    result = {
        "seed": seed,
        "delta_k": 0.0,
        "delta_d": 0.0,
        "delta_m": delta_m,
        "mean_inertia_force_n": float(np.mean(inertia_force_norms)),
        "mean_endpoint_acceleration_mps2": (
            float(np.mean(endpoint_acceleration_norms))
            if endpoint_acceleration_norms
            else 0.0
        ),
        "controller_acceleration_valid_fraction": (
            controller_valid_count / step_count
        ),
        "force_limit_fraction": force_limited_count / step_count,
        "final_endpoint_position_m": np.asarray(
            info["endpoint_position_m"], dtype=np.float64
        ).tolist(),
        "numerical_failure": numerical_failure,
    }
    env.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-seconds", type=float, default=5.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_INERTIA_INTERVENTION.json",
    )
    args = parser.parse_args()
    if args.episode_seconds <= 0.0:
        raise ValueError("episode duration must be positive")

    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        action_profile="kdm_experimental_v1",
        episode_seconds=args.episode_seconds,
    )
    selected_names = {"reference", "task_speed_fast"}
    scenarios = [
        scenario
        for scenario in one_factor_scenarios()
        if scenario.name in selected_names
    ]
    seeds = [101, 102, 103, 104, 105]
    delta_m_values = (-0.20, 0.0, 0.40)
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for seed in seeds:
            for delta_m in delta_m_values:
                rows.append(
                    {
                        "scenario": scenario.name,
                        **run_episode(
                            config=config,
                            seed=seed,
                            reset_options=scenario.reset_options(),
                            delta_m=delta_m,
                        ),
                    }
                )

    paired_effects: list[dict[str, object]] = []
    for scenario in scenarios:
        for seed in seeds:
            subset = {
                float(row["delta_m"]): row
                for row in rows
                if row["scenario"] == scenario.name
                and row["seed"] == seed
            }
            low = subset[-0.20]
            high = subset[0.40]
            low_position = np.asarray(
                low["final_endpoint_position_m"], dtype=np.float64
            )
            high_position = np.asarray(
                high["final_endpoint_position_m"], dtype=np.float64
            )
            paired_effects.append(
                {
                    "scenario": scenario.name,
                    "seed": seed,
                    "high_minus_low_mean_inertia_force_n": (
                        float(high["mean_inertia_force_n"])
                        - float(low["mean_inertia_force_n"])
                    ),
                    "high_minus_low_mean_endpoint_acceleration_mps2": (
                        float(high["mean_endpoint_acceleration_mps2"])
                        - float(low["mean_endpoint_acceleration_mps2"])
                    ),
                    "final_endpoint_position_difference_m": float(
                        np.linalg.norm(high_position - low_position)
                    ),
                }
            )

    numerical_tolerance = 1e-10
    checks = {
        "measured_endpoint_acceleration_reaches_controller": all(
            float(row["controller_acceleration_valid_fraction"]) > 0.0
            for row in rows
        ),
        "delta_m_changes_inertia_force": any(
            abs(float(item["high_minus_low_mean_inertia_force_n"]))
            > numerical_tolerance
            for item in paired_effects
        ),
        "delta_m_changes_following_endpoint_state": any(
            float(item["final_endpoint_position_difference_m"])
            > numerical_tolerance
            for item in paired_effects
        ),
        "no_numerical_failure": not any(
            bool(row["numerical_failure"]) for row in rows
        ),
    }
    maximum_force_limit_fraction = max(
        float(row["force_limit_fraction"]) for row in rows
    )
    training_enable_decision = {
        "status": (
            "eligible_for_kdm_training"
            if all(checks.values()) and maximum_force_limit_fraction == 0.0
            else "remain_experimental"
        ),
        "mechanistic_effect_verified": all(checks.values()),
        "maximum_force_limit_fraction": maximum_force_limit_fraction,
        "force_budget_criterion": (
            "No intervention condition may be dominated by command-force "
            "clipping before the inertia action is enabled for policy training."
        ),
        "reason": (
            "The current equivalent-inertia scale must be calibrated against "
            "measured acceleration and the configured command-force budget."
            if maximum_force_limit_fraction > 0.0
            else "Mechanistic and command-force checks are satisfied."
        ),
    }
    report = {
        "scope": "mechanistic_inertia_validation_not_policy_evidence",
        "action_profile": config.action_profile,
        "base_m_kg": config.base_m_kg,
        "axis_force_limit_n": config.axis_force_limit_n,
        "fixed_residuals": {"delta_k": 0.0, "delta_d": 0.0},
        "intervened_residual": {
            "name": "delta_m",
            "values": delta_m_values,
        },
        "scenarios": [scenario.to_dict() for scenario in scenarios],
        "seeds": seeds,
        "episode_seconds": config.episode_seconds,
        "numerical_effect_tolerance": numerical_tolerance,
        "checks": checks,
        "all_mechanistic_checks_pass": all(checks.values()),
        "training_enable_decision": training_enable_decision,
        "paired_effects": paired_effects,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output)
    if not report["all_mechanistic_checks_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
