"""Evaluate a macro-action SAC policy on the original physical outer loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import ActionHoldController, SACController
from v10_policy.evaluation import evaluate_episode
from v10_policy.inference import load_validated_sac
from v10_policy.scenarios import one_factor_scenarios


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=[
            "ability_low",
            "ability_high",
            "engagement_low",
            "engagement_high",
            "attention_low",
            "attention_high",
        ],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    args = parser.parse_args()

    base = args.directory / args.model_name
    config_path = base.with_suffix(".config.json")
    training_path = base.with_suffix(".training.json")
    config = V10EnvConfig.from_json(config_path)
    training = json.loads(training_path.read_text(encoding="utf-8"))
    model, metadata = load_validated_sac(
        model_path=base.with_suffix(".zip"),
        metadata_path=base.with_suffix(".metadata.json"),
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    hold_steps = int(training["physical_outer_steps_per_macro_transition"])
    if hold_steps <= 0:
        raise ValueError("macro hold steps must be positive")
    scenarios = {scenario.name: scenario for scenario in one_factor_scenarios()}
    unknown = set(args.scenarios).difference(scenarios)
    if unknown:
        raise ValueError(f"unknown scenarios: {sorted(unknown)}")

    rows: list[dict[str, object]] = []
    for scenario_name in args.scenarios:
        scenario = scenarios[scenario_name]
        for seed in args.seeds:
            controller = ActionHoldController(
                SACController(model), hold_steps=hold_steps
            )
            env = V10AssistEnv(config, seed=seed)
            try:
                metrics = evaluate_episode(
                    env,
                    controller,
                    seed=seed,
                    reset_options=scenario.reset_options(),
                )
            finally:
                env.close()
            rows.append({"scenario": scenario_name, **metrics.to_dict()})

    aggregate: dict[str, dict[str, float | bool]] = {}
    for scenario_name in args.scenarios:
        selected = [row for row in rows if row["scenario"] == scenario_name]
        aggregate[scenario_name] = {
            "mean_delta_k": float(np.mean([row["mean_delta_k"] for row in selected])),
            "mean_error_m": float(np.mean([row["mean_error_m"] for row in selected])),
            "time_in_tolerance_fraction": float(
                np.mean([row["time_in_tolerance_fraction"] for row in selected])
            ),
            "mean_robot_force_n": float(
                np.mean([row["mean_robot_force_n"] for row in selected])
            ),
            "action_saturation_fraction": float(
                np.mean([row["action_saturation_fraction"] for row in selected])
            ),
            "maximum_force_limit_fraction": float(
                np.max([row["force_limit_fraction"] for row in selected])
            ),
            "any_numerical_failure": bool(
                any(row["numerical_failure"] for row in selected)
            ),
        }
    report = {
        "scope": "macro_action_policy_physical_outer_loop_evaluation",
        "model_metadata": metadata,
        "action_horizon_seconds": training["action_horizon_seconds"],
        "physical_outer_steps_per_macro_transition": hold_steps,
        "seeds": args.seeds,
        "aggregate": aggregate,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
