"""Evaluate a pilot model with factorized, seed-paired controller comparisons."""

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
from v10_policy.controllers import FixedController, SACController
from v10_policy.evaluation import evaluate_controllers
from v10_policy.inference import load_validated_sac
from v10_policy.paired_analysis import paired_controller_summary
from v10_policy.scenarios import scenarios_for_design


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory",
        type=Path,
        default=ROOT / "experiments" / "E1_training" / "pilot_seed42",
    )
    parser.add_argument("--model-name", default="v10_sac_pilot")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--config-path", type=Path, default=None)
    parser.add_argument("--output-name", default="pilot_evaluation.json")
    parser.add_argument(
        "--scope",
        default="factorized_pilot_diagnostic_not_final_evidence",
    )
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument(
        "--design",
        choices=(
            "one_factor",
            "ability_engagement_factorial",
            "full_factorial",
        ),
        default="one_factor",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[101, 102, 103, 104, 105],
    )
    parser.add_argument(
        "--tracking-noninferiority-margin",
        type=float,
        default=None,
        help=(
            "Optional preregistered absolute margin for the "
            "time-in-tolerance fraction. No pass/fail decision is made when "
            "this argument is omitted."
        ),
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args()
    if args.episode_seconds <= 0.0:
        raise ValueError("episode duration must be positive")
    if len(set(args.seeds)) < 2:
        raise ValueError("at least two distinct paired seeds are required")

    directory = args.directory
    model_path = args.model_path or directory / f"{args.model_name}.zip"
    metadata_path = (
        args.metadata_path
        or directory / f"{args.model_name}.metadata.json"
    )
    config_path = (
        args.config_path
        or directory / f"{args.model_name}.config.json"
    )
    config = replace(
        V10EnvConfig.from_json(config_path),
        episode_seconds=args.episode_seconds,
    )
    model, metadata = load_validated_sac(
        model_path=model_path,
        metadata_path=metadata_path,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    prototype = V10AssistEnv(config)
    controller_names = ("fixed", "sac")
    scenarios = scenarios_for_design(args.design)
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        metrics = evaluate_controllers(
            lambda: V10AssistEnv(config),
            [
                FixedController(prototype.action_contract.dimension),
                SACController(model),
            ],
            seeds=args.seeds,
            reset_options=scenario.reset_options(),
        )
        rows.extend(
            [
                {
                    "scenario": scenario.name,
                    "changed_factor": scenario.changed_factor,
                    "factor_level": scenario.factor_level,
                    **metric.to_dict(),
                }
                for metric in metrics
            ]
        )

    aggregate: list[dict[str, object]] = []
    aggregate_metrics = (
        "discounted_total_reward",
        "mean_error_m",
        "time_in_tolerance_fraction",
        "mean_robot_force_n",
        "robot_force_impulse_n_s",
        "positive_robot_work_j",
        "mean_mechanical_assistance_need_score",
        "mean_patient_support_share",
        "mean_patient_task_support_n",
        "mean_robot_task_support_n",
        "median_patient_active_endpoint_force_n",
        "patient_contribution_adequate_fraction",
        "mechanical_state_qualified_fraction",
        "mean_reward_tracking",
        "mean_reward_robot_contribution",
        "mean_reward_action_smoothness",
        "mean_delta_k",
        "mean_delta_d",
        "mean_delta_m",
        "action_saturation_fraction",
        "longest_action_saturation_seconds",
        "force_limit_fraction",
    )
    for scenario in scenarios:
        for controller in controller_names:
            subset = [
                row
                for row in rows
                if row["scenario"] == scenario.name
                and row["controller"] == controller
            ]
            aggregate.append(
                {
                    "scenario": scenario.name,
                    "changed_factor": scenario.changed_factor,
                    "factor_level": scenario.factor_level,
                    "controller": controller,
                    **{
                        metric_name: float(
                            np.mean(
                                [
                                    float(row[metric_name])
                                    for row in subset
                                ]
                            )
                        )
                        for metric_name in aggregate_metrics
                    },
                    "any_numerical_failure": any(
                        bool(row["numerical_failure"]) for row in subset
                    ),
                }
            )

    comparisons: list[dict[str, object]] = []
    for scenario in scenarios:
        reference_by_seed = {
            int(row["seed"]): row
            for row in rows
            if row["scenario"] == scenario.name
            and row["controller"] == "fixed"
        }
        for candidate_name in ("sac",):
            candidate_by_seed = {
                int(row["seed"]): row
                for row in rows
                if row["scenario"] == scenario.name
                and row["controller"] == candidate_name
            }
            comparisons.append(
                {
                    "scenario": scenario.name,
                    "reference_controller": "fixed",
                    "candidate_controller": candidate_name,
                    **paired_controller_summary(
                        reference_by_seed,
                        candidate_by_seed,
                        tracking_noninferiority_margin=(
                            args.tracking_noninferiority_margin
                        ),
                        resamples=args.bootstrap_resamples,
                    ),
                }
            )

    report = {
        "scope": args.scope,
        "design": args.design,
        "statistical_unit": "complete seeded episode",
        "seeds": args.seeds,
        "scenario_contract": [scenario.to_dict() for scenario in scenarios],
        "model_metadata": metadata,
        "tracking_noninferiority_margin": (
            args.tracking_noninferiority_margin
        ),
        "decision_policy": (
            "No tracking non-inferiority pass/fail decision is produced "
            "without a preregistered margin."
        ),
        "validity": {
            "no_numerical_failure": not any(
                bool(row["numerical_failure"]) for row in rows
            ),
            "all_controllers_use_matched_seeds": True,
            "combined_hard_medium_easy_labels_used": False,
        },
        "aggregate": aggregate,
        "paired_comparisons": comparisons,
        "rows": rows,
    }
    output = directory / args.output_name
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
