"""Select an interpretable unrecruited-capacity reward weight."""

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
        "Retired diagnostic: nominal_ability * (1 - engagement_level) has no "
        "validated reward interpretation and is not used for training."
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_UNRECRUITED_CAPACITY_REWARD_SCAN.json"
        ),
    )
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=[0.0, 32.0, 48.0, 64.0, 80.0, 96.0],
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
        reward_gaze_conditioned_robot_penalty_enabled=False,
        reward_unrecruited_capacity_robot_penalty_enabled=True,
    )
    scenarios = scenarios_for_design("one_factor")
    rows: list[dict[str, object]] = []
    for weight in args.weights:
        config = replace(
            base_config,
            reward_unrecruited_capacity_robot_contribution_weight=weight,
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
                        "mean_unrecruited_capacity_score": float(
                            np.mean(
                                [
                                    item.mean_unrecruited_capacity_score
                                    for item in metrics
                                ]
                            )
                        ),
                        "mean_unrecruited_capacity_penalty_per_step": float(
                            np.mean(
                                [
                                    item.mean_reward_unrecruited_capacity_robot_contribution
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

    selected_weight: float | None = None
    for weight in args.weights:
        best = best_by_weight_and_scenario[str(weight)]
        stable = all(
            not bool(row["any_numerical_failure"])
            and float(row["maximum_force_limit_fraction"]) == 0.0
            for row in rows
            if row["weight"] == weight
        )
        if (
            float(best["ability_low"]["delta_k"]) > 0.0
            and float(best["engagement_low"]["delta_k"]) < 0.0
            and stable
        ):
            selected_weight = float(weight)
            break

    report = {
        "scope": "unrecruited_capacity_reward_weight_diagnostic",
        "score_definition": "nominal_ability * (1 - engagement_level)",
        "policy_observes_score": False,
        "decision_rule": (
            "select the lowest scanned weight for which low ability prefers "
            "positive delta-K, low engagement prefers negative delta-K, and "
            "all scanned scenarios have no numerical failure or force limiting"
        ),
        "selected_weight": selected_weight,
        "selected_weight_status": (
            "candidate_for_single_5k_training_gate"
            if selected_weight is not None
            else "no_scanned_weight_passed"
        ),
        "fixed_design": {
            "observation_profile": base_config.observation_profile,
            "action_profile": base_config.action_profile,
            "episode_seconds": args.episode_seconds,
            "weights": args.weights,
            "delta_k_values": args.delta_k_values,
            "damping_mapping": "critical damping coupled to stiffness",
            "inertia_mapping": "fixed configured inertia",
            "seeds": args.seeds,
            "gaze_conditioned_robot_penalty_enabled": False,
            "mechanical_qualification_uses_latent_score": False,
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
