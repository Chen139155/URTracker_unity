"""Report or select SAC checkpoints under a registered evaluation protocol."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from stable_baselines3 import SAC


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.controllers import FixedController, SACController
from v10_policy.evaluation import evaluate_controllers
from v10_policy.model_metadata import ModelMetadata
from v10_policy.paired_analysis import paired_controller_summary
from v10_policy.scenarios import one_factor_scenarios


def checkpoint_step(path: Path) -> int:
    match = re.search(r"_(\d+)_steps\.zip$", path.name)
    if match is None:
        raise ValueError(f"cannot parse checkpoint step: {path}")
    return int(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--selected-name", default="selected_model")
    parser.add_argument(
        "--tracking-noninferiority-margin",
        type=float,
        default=None,
        help=(
            "Preregistered absolute margin for time in tolerance. If omitted, "
            "the script reports a Pareto set and does not promote a model."
        ),
    )
    parser.add_argument(
        "--validation-seeds",
        type=int,
        nargs="+",
        default=[401, 402, 403, 404, 405],
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args()
    if len(set(args.validation_seeds)) < 5:
        raise ValueError(
            "checkpoint evaluation requires at least five distinct seeds"
        )

    config_path = args.directory / f"{args.model_name}.config.json"
    config = replace(
        V10EnvConfig.from_json(config_path),
        episode_seconds=10.0,
    )
    checkpoint_paths = sorted(
        (args.directory / "checkpoints").glob(
            f"{args.model_name}_*_steps.zip"
        ),
        key=checkpoint_step,
    )
    final_path = args.directory / f"{args.model_name}.zip"
    final_step = (
        int(SAC.load(final_path, device="cpu").num_timesteps)
        if final_path.exists()
        else None
    )
    if final_path.exists() and (
        not checkpoint_paths
        or checkpoint_step(checkpoint_paths[-1]) != final_step
    ):
        checkpoint_paths.append(final_path)
    if not checkpoint_paths:
        raise SystemExit("no checkpoint models found")

    prototype = V10AssistEnv(config)
    scenarios = one_factor_scenarios()
    records: list[dict[str, object]] = []
    for path in checkpoint_paths:
        model = SAC.load(path, device="cpu")
        step = (
            checkpoint_step(path)
            if path != final_path
            else int(model.num_timesteps)
        )
        scenario_reports: list[dict[str, object]] = []
        candidate_force_means: list[float] = []
        any_numerical_failure = False
        for scenario in scenarios:
            metrics = evaluate_controllers(
                lambda: V10AssistEnv(config),
                [
                    FixedController(prototype.action_contract.dimension),
                    SACController(model),
                ],
                seeds=args.validation_seeds,
                reset_options=scenario.reset_options(),
            )
            reference_by_seed = {
                metric.seed: metric.to_dict()
                for metric in metrics
                if metric.controller == "fixed"
            }
            candidate_by_seed = {
                metric.seed: metric.to_dict()
                for metric in metrics
                if metric.controller == "sac"
            }
            summary = paired_controller_summary(
                reference_by_seed,
                candidate_by_seed,
                tracking_noninferiority_margin=(
                    args.tracking_noninferiority_margin
                ),
                resamples=args.bootstrap_resamples,
            )
            candidate_force_means.append(
                float(
                    summary["estimates"]["mean_robot_force_n"][
                        "candidate_mean"
                    ]
                )
            )
            scenario_failure = any(
                metric.numerical_failure for metric in metrics
            )
            any_numerical_failure = (
                any_numerical_failure or scenario_failure
            )
            scenario_reports.append(
                {
                    "scenario": scenario.to_dict(),
                    "paired_summary": summary,
                    "numerical_failure": scenario_failure,
                }
            )
        registered_eligible = (
            args.tracking_noninferiority_margin is not None
            and not any_numerical_failure
            and all(
                bool(
                    item["paired_summary"]["tracking_noninferiority"].get(
                        "passes", False
                    )
                )
                for item in scenario_reports
            )
        )
        records.append(
            {
                "path": str(path),
                "step": step,
                "scenario_reports": scenario_reports,
                "mean_candidate_robot_force_across_scenarios_n": float(
                    np.mean(candidate_force_means)
                ),
                "any_numerical_failure": any_numerical_failure,
                "eligible_under_registered_margin": registered_eligible,
            }
        )

    eligible = [
        record
        for record in records
        if record["eligible_under_registered_margin"]
    ]
    selected = (
        min(
            eligible,
            key=lambda record: (
                record["mean_candidate_robot_force_across_scenarios_n"],
                record["step"],
            ),
        )
        if eligible
        else None
    )
    if selected is not None:
        selected_model_path = args.directory / f"{args.selected_name}.zip"
        shutil.copy2(selected["path"], selected_model_path)
        config_mapping = asdict(V10EnvConfig.from_json(config_path))
        metadata = ModelMetadata.create(
            model_path=selected_model_path,
            config=config_mapping,
            observation_contract_version=OBSERVATION_CONTRACT_VERSION,
            observation_profile=config.observation_profile,
            action_contract_version=ACTION_CONTRACT_VERSION,
            action_profile=config.action_profile,
        )
        (
            args.directory / f"{args.selected_name}.metadata.json"
        ).write_text(
            json.dumps(metadata.to_dict(), indent=2),
            encoding="utf-8",
        )
        shutil.copy2(
            config_path,
            args.directory / f"{args.selected_name}.config.json",
        )

    report = {
        "scope": "factorized_seed_paired_checkpoint_evaluation",
        "statistical_unit": "complete seeded episode",
        "selection_rule": (
            "Without a preregistered tracking margin, report only. With a "
            "margin, require tracking non-inferiority in every factorized "
            "scenario and no numerical failure, then minimize mean executed "
            "robot force across scenarios."
        ),
        "tracking_noninferiority_margin": (
            args.tracking_noninferiority_margin
        ),
        "validation_seeds": args.validation_seeds,
        "records": records,
        "selected": selected,
    }
    output = args.directory / "checkpoint_selection.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
