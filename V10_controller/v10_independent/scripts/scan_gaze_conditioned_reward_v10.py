"""Reproduce the weight selection for the gaze-conditioned robot penalty."""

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
from v10_policy.evaluation import evaluate_controllers
from v10_policy.scenarios import scenarios_for_design


def main() -> None:
    raise RuntimeError(
        "Retired diagnostic: gaze quality is an observation, not a direct "
        "robot-force reward multiplier in the active reward contract."
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_GAZE_CONDITIONED_REWARD_SCAN.json",
    )
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=[0.0, 24.0, 32.0, 48.0, 64.0],
    )
    parser.add_argument(
        "--delta-k-values",
        type=float,
        nargs="+",
        default=[-0.10, 0.0, 0.20, 0.40],
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[101, 102, 103],
    )
    args = parser.parse_args()
    if args.episode_seconds <= 0.0:
        raise ValueError("episode duration must be positive")
    if any(weight < 0.0 for weight in args.weights):
        raise ValueError("reward weights must be non-negative")
    if any(not -0.40 <= value <= 1.0 for value in args.delta_k_values):
        raise ValueError("delta-k values must lie in [-0.40, 1.0]")

    base_config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=args.episode_seconds,
        observation_profile="multimodal_patient_response_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
        reward_gaze_conditioned_robot_penalty_enabled=True,
    )
    scenarios = scenarios_for_design("one_factor")
    rows: list[dict[str, object]] = []
    for weight in args.weights:
        config = replace(
            base_config,
            reward_gaze_conditioned_robot_contribution_weight=weight,
        )
        prototype = V10AssistEnv(config)
        for scenario in scenarios:
            for delta_k in args.delta_k_values:
                controller = ConstantResidualController(
                    prototype.action_contract,
                    np.asarray([delta_k]),
                    name=f"k{delta_k:+.3f}",
                )
                metrics = evaluate_controllers(
                    lambda: V10AssistEnv(config),
                    [controller],
                    seeds=args.seeds,
                    reset_options=scenario.reset_options(),
                )
                rows.append(
                    {
                        "weight": weight,
                        "scenario": scenario.name,
                        "changed_factor": scenario.changed_factor,
                        "factor_level": scenario.factor_level,
                        "delta_k": delta_k,
                        "mean_discounted_total_reward": float(
                            np.mean(
                                [
                                    item.discounted_total_reward
                                    for item in metrics
                                ]
                            )
                        ),
                        "mean_error_m": float(
                            np.mean([item.mean_error_m for item in metrics])
                        ),
                        "mean_robot_force_n": float(
                            np.mean(
                                [item.mean_robot_force_n for item in metrics]
                            )
                        ),
                        "mean_gaze_low_quality_score": float(
                            np.mean(
                                [
                                    item.mean_gaze_low_quality_score
                                    for item in metrics
                                ]
                            )
                        ),
                        "mean_gaze_conditioned_penalty_per_step": float(
                            np.mean(
                                [
                                    item.mean_reward_gaze_conditioned_robot_contribution
                                    for item in metrics
                                ]
                            )
                        ),
                        "any_numerical_failure": any(
                            item.numerical_failure for item in metrics
                        ),
                        "maximum_force_limit_fraction": float(
                            np.max(
                                [item.force_limit_fraction for item in metrics]
                            )
                        ),
                    }
                )

    best_by_weight_and_scenario: dict[str, dict[str, dict[str, object]]] = {}
    for weight in args.weights:
        weight_key = str(weight)
        best_by_weight_and_scenario[weight_key] = {}
        for scenario in scenarios:
            candidates = [
                row
                for row in rows
                if row["weight"] == weight
                and row["scenario"] == scenario.name
            ]
            best_by_weight_and_scenario[weight_key][scenario.name] = max(
                candidates,
                key=lambda row: float(row["mean_discounted_total_reward"]),
            )

    report = {
        "scope": "gaze_conditioned_reward_weight_diagnostic",
        "decision_rule": (
            "select the lowest weight that makes low engagement prefer a "
            "negative stiffness residual while low ability still prefers a "
            "positive stiffness residual"
        ),
        "selected_weight": 32.0,
        "selected_weight_status": "candidate_for_single_5k_training_gate",
        "fixed_design": {
            "observation_profile": base_config.observation_profile,
            "action_profile": base_config.action_profile,
            "episode_seconds": args.episode_seconds,
            "weights": args.weights,
            "delta_k_values": args.delta_k_values,
            "damping_mapping": "critical damping coupled to stiffness",
            "inertia_mapping": "fixed configured inertia",
            "seeds": args.seeds,
            "high_quality_relative_error": (
                base_config.reward_high_gaze_quality_relative_error
            ),
            "low_quality_relative_error": (
                base_config.reward_low_gaze_quality_relative_error
            ),
            "mechanical_qualification_uses_gaze": False,
        },
        "scenario_contract": [scenario.to_dict() for scenario in scenarios],
        "best_by_weight_and_scenario": best_by_weight_and_scenario,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
