"""Measure when paired assistance actions become distinguishable in reward."""

from __future__ import annotations

import argparse
from dataclasses import replace
import copy
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import ConstantResidualController
from v10_policy.scenarios import (
    ability_engagement_factorial_scenarios,
    one_factor_scenarios,
)


def _run_branch(
    base_env: V10AssistEnv,
    initial_observation: np.ndarray,
    initial_info: dict[str, object],
    *,
    delta_k: float,
    horizon_steps: int,
    gamma: float,
) -> list[dict[str, float]]:
    env = copy.deepcopy(base_env)
    observation = initial_observation.copy()
    info = copy.deepcopy(initial_info)
    controller = ConstantResidualController(
        env.action_contract,
        np.asarray([delta_k], dtype=np.float64),
        name=f"constant_delta_k_{delta_k:+.2f}",
    )
    controller.reset()
    cumulative = {
        "reward": 0.0,
        "tracking": 0.0,
        "robot_contribution": 0.0,
        "action_smoothness": 0.0,
    }
    rows: list[dict[str, float]] = []
    for step in range(1, horizon_steps + 1):
        action = controller.predict(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        discount = gamma ** (step - 1)
        cumulative["reward"] += discount * float(reward)
        cumulative["tracking"] += discount * float(info["r_tracking"])
        cumulative["robot_contribution"] += discount * float(
            info["r_robot_contribution"]
        )
        cumulative["action_smoothness"] += discount * float(
            info["r_action_smoothness"]
        )
        rows.append(
            {
                "step": step,
                "discounted_reward": cumulative["reward"],
                "discounted_tracking": cumulative["tracking"],
                "discounted_robot_contribution": cumulative[
                    "robot_contribution"
                ],
                "discounted_action_smoothness": cumulative[
                    "action_smoothness"
                ],
                "error_m": float(info["raw_observation"]["e_current_m"]),
                "robot_force_n": float(
                    np.linalg.norm(info["robot_command_force_n"])
                ),
                "applied_delta_k": float(info["policy_action"][0]),
            }
        )
        if terminated or truncated:
            env.close()
            raise RuntimeError("paired action branch ended before horizon")
    env.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "--config-json", dest="config", type=Path, required=True
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E2_PAIRED_ACTION_HORIZON.json",
    )
    parser.add_argument("--warmup-seconds", type=float, default=4.0)
    parser.add_argument(
        "--horizons-seconds",
        type=float,
        nargs="+",
        default=[0.02, 0.08, 0.10, 0.20, 0.50, 1.0, 2.0, 4.0],
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[101, 102, 103, 104, 105],
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["ability_low", "engagement_low"],
    )
    parser.add_argument("--low-action", type=float, default=-0.40)
    parser.add_argument("--high-action", type=float, default=0.50)
    args = parser.parse_args()
    if args.config.suffix.lower() in {".yaml", ".yml"}:
        config = V10EnvConfig.from_yaml(args.config)
    else:
        config = V10EnvConfig.from_json(args.config)
    config = replace(
        config,
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    if args.warmup_seconds < 0.0:
        raise ValueError("warmup seconds must be non-negative")
    if any(value <= 0.0 for value in args.horizons_seconds):
        raise ValueError("all horizons must be positive")
    horizon_steps = {
        value: int(round(value / config.outer_dt))
        for value in args.horizons_seconds
    }
    if any(steps <= 0 for steps in horizon_steps.values()):
        raise ValueError("each horizon must contain at least one environment step")
    maximum_steps = max(horizon_steps.values())
    warmup_steps = int(round(args.warmup_seconds / config.outer_dt))
    available_scenarios = {
        scenario.name: scenario
        for scenario in (
            *one_factor_scenarios(),
            *ability_engagement_factorial_scenarios(),
        )
    }
    unknown_scenarios = set(args.scenarios).difference(available_scenarios)
    if unknown_scenarios:
        raise ValueError(f"unknown scenarios: {sorted(unknown_scenarios)}")
    scenarios = {
        name: available_scenarios[name]
        for name in args.scenarios
    }

    paired_rows: list[dict[str, float | int | str]] = []
    for scenario_name, scenario in scenarios.items():
        for seed in args.seeds:
            base_env = V10AssistEnv(config, seed=seed)
            observation, info = base_env.reset(
                seed=seed,
                options=scenario.reset_options(),
            )
            zero_action = np.zeros(base_env.action_contract.dimension, dtype=np.float32)
            for _ in range(warmup_steps):
                observation, _, terminated, truncated, info = base_env.step(
                    zero_action
                )
                if terminated or truncated:
                    base_env.close()
                    raise RuntimeError("warmup ended before paired checkpoint")
            low = _run_branch(
                base_env,
                observation,
                info,
                delta_k=args.low_action,
                horizon_steps=maximum_steps,
                gamma=config.reward_discount_gamma,
            )
            high = _run_branch(
                base_env,
                observation,
                info,
                delta_k=args.high_action,
                horizon_steps=maximum_steps,
                gamma=config.reward_discount_gamma,
            )
            base_env.close()
            for seconds, steps in horizon_steps.items():
                low_row = low[steps - 1]
                high_row = high[steps - 1]
                paired_rows.append(
                    {
                        "scenario": scenario_name,
                        "seed": seed,
                        "horizon_seconds": seconds,
                        "horizon_steps": steps,
                        "high_minus_low_discounted_reward": (
                            high_row["discounted_reward"]
                            - low_row["discounted_reward"]
                        ),
                        "high_minus_low_discounted_tracking": (
                            high_row["discounted_tracking"]
                            - low_row["discounted_tracking"]
                        ),
                        "high_minus_low_discounted_robot_contribution": (
                            high_row["discounted_robot_contribution"]
                            - low_row["discounted_robot_contribution"]
                        ),
                        "high_minus_low_discounted_action_smoothness": (
                            high_row["discounted_action_smoothness"]
                            - low_row["discounted_action_smoothness"]
                        ),
                        "high_minus_low_final_error_m": (
                            high_row["error_m"] - low_row["error_m"]
                        ),
                        "high_minus_low_final_robot_force_n": (
                            high_row["robot_force_n"] - low_row["robot_force_n"]
                        ),
                    }
                )

    aggregate: list[dict[str, float | int | str]] = []
    for scenario_name in scenarios:
        for seconds, steps in horizon_steps.items():
            selected = [
                row
                for row in paired_rows
                if row["scenario"] == scenario_name
                and row["horizon_seconds"] == seconds
            ]
            reward_contrasts = np.asarray(
                [row["high_minus_low_discounted_reward"] for row in selected],
                dtype=np.float64,
            )
            aggregate.append(
                {
                    "scenario": scenario_name,
                    "horizon_seconds": seconds,
                    "horizon_steps": steps,
                    "mean_high_minus_low_discounted_reward": float(
                        np.mean(reward_contrasts)
                    ),
                    "high_action_better_fraction": float(
                        np.mean(reward_contrasts > 0.0)
                    ),
                    "mean_high_minus_low_discounted_tracking": float(
                        np.mean(
                            [
                                row["high_minus_low_discounted_tracking"]
                                for row in selected
                            ]
                        )
                    ),
                    "mean_high_minus_low_discounted_robot_contribution": float(
                        np.mean(
                            [
                                row[
                                    "high_minus_low_discounted_robot_contribution"
                                ]
                                for row in selected
                            ]
                        )
                    ),
                    "mean_high_minus_low_final_error_m": float(
                        np.mean(
                            [
                                row["high_minus_low_final_error_m"]
                                for row in selected
                            ]
                        )
                    ),
                    "mean_high_minus_low_final_robot_force_n": float(
                        np.mean(
                            [
                                row["high_minus_low_final_robot_force_n"]
                                for row in selected
                            ]
                        )
                    ),
                }
            )

    report = {
        "scope": "paired_constant_action_temporal_credit_diagnostic",
        "config_source": str(args.config.resolve()),
        "discount_gamma_per_outer_step": config.reward_discount_gamma,
        "outer_dt_seconds": config.outer_dt,
        "warmup_seconds": args.warmup_seconds,
        "low_delta_k": args.low_action,
        "high_delta_k": args.high_action,
        "seeds": args.seeds,
        "aggregate": aggregate,
        "paired_rows": paired_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
