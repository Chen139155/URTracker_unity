"""Evaluate a frozen SAC policy under controlled task-relative force inputs."""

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
from v10_policy.controllers import SACController
from v10_policy.inference import load_validated_sac


def evaluate_force_window(
    *,
    config: V10EnvConfig,
    model,
    seed: int,
    reset_options: dict[str, float | str],
) -> dict[str, float]:
    env = V10AssistEnv(config)
    controller = SACController(model)
    observation, info = env.reset(seed=seed, options=reset_options)
    controller.reset()
    rows = []
    while True:
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        if (
            reset_options["controlled_force_start_seconds"]
            <= info["time_seconds"]
            < reset_options["controlled_force_end_seconds"]
        ):
            rows.append(
                {
                    "delta_k": float(info["policy_action"][0]),
                    "delta_d": float(info["policy_action"][1]),
                    "error_m": float(info["raw_observation"]["e_current_m"]),
                    "in_tolerance": float(
                        info["raw_observation"]["e_current_m"] <= 0.02
                    ),
                    "robot_force_n": float(
                        np.linalg.norm(info["robot_command_force_n"])
                    ),
                    "force_motion_n": float(info["force_motion_n"]),
                    "force_correction_n": float(info["force_correction_n"]),
                    "action_saturated": float(
                        np.any(np.abs(info["normalized_policy_action"]) >= 0.99)
                    ),
                }
            )
        if terminated or truncated:
            break
    env.close()
    if not rows:
        raise RuntimeError("controlled-force window produced no samples")
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--output-name",
        default="direction_response.json",
    )
    args = parser.parse_args()

    model_path = args.directory / f"{args.model_name}.zip"
    metadata_path = args.directory / f"{args.model_name}.metadata.json"
    config_path = args.directory / f"{args.model_name}.config.json"
    config = replace(
        V10EnvConfig.from_json(config_path),
        episode_seconds=10.0,
    )
    model, _ = load_validated_sac(
        model_path=model_path,
        metadata_path=metadata_path,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )

    modes = (
        "along_motion",
        "against_motion",
        "toward_target",
        "away_target",
    )
    magnitudes = (2.0, 4.0, 8.0)
    rows = []
    for magnitude in magnitudes:
        for mode in modes:
            seed_rows = []
            for seed in (201, 202, 203):
                seed_rows.append(
                    evaluate_force_window(
                        config=config,
                        model=model,
                        seed=seed,
                        reset_options={
                    "ability": 0.6,
                    "attention_level": 0.8,
                    "trajectory_period_seconds": 10.0,
                    "controlled_force_mode": mode,
                    "controlled_force_magnitude_n": magnitude,
                    "controlled_force_start_seconds": 2.0,
                    "controlled_force_end_seconds": 8.0,
                        },
                    )
                )
            rows.append(
                {
                    "mode": mode,
                    "magnitude_n": magnitude,
                    "mean_delta_k": float(
                        np.mean([row["delta_k"] for row in seed_rows])
                    ),
                    "mean_delta_d": float(
                        np.mean([row["delta_d"] for row in seed_rows])
                    ),
                    "mean_error_m": float(
                        np.mean([row["error_m"] for row in seed_rows])
                    ),
                    "time_in_tolerance_fraction": float(
                        np.mean([row["in_tolerance"] for row in seed_rows])
                    ),
                    "mean_robot_force_n": float(
                        np.mean([row["robot_force_n"] for row in seed_rows])
                    ),
                    "action_saturation_fraction": float(
                        np.mean(
                            [row["action_saturated"] for row in seed_rows]
                        )
                    ),
                    "mean_force_motion_n": float(
                        np.mean([row["force_motion_n"] for row in seed_rows])
                    ),
                    "mean_force_correction_n": float(
                        np.mean(
                            [row["force_correction_n"] for row in seed_rows]
                        )
                    ),
                }
            )

    by_key = {(row["mode"], row["magnitude_n"]): row for row in rows}
    contrasts = []
    for magnitude in magnitudes:
        contrasts.extend(
            [
                {
                    "contrast": "away_minus_toward_delta_k",
                    "magnitude_n": magnitude,
                    "value": (
                        by_key[("away_target", magnitude)]["mean_delta_k"]
                        - by_key[("toward_target", magnitude)]["mean_delta_k"]
                    ),
                },
                {
                    "contrast": "against_minus_along_delta_k",
                    "magnitude_n": magnitude,
                    "value": (
                        by_key[("against_motion", magnitude)]["mean_delta_k"]
                        - by_key[("along_motion", magnitude)]["mean_delta_k"]
                    ),
                },
            ]
        )
    report = {
        "scope": "controlled_input_mechanism_test",
        "force_window_seconds": [2.0, 8.0],
        "seeds": [201, 202, 203],
        "rows": rows,
        "contrasts": contrasts,
    }
    output = args.directory / args.output_name
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
