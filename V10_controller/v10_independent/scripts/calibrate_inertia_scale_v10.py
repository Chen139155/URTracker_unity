"""Calibrate the experimental equivalent-inertia scale to the force budget."""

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
    config: V10EnvConfig,
    *,
    seed: int,
    options: dict[str, float],
    delta_m: float,
) -> dict[str, object]:
    env = V10AssistEnv(config, seed=seed)
    controller = ConstantResidualController(
        env.action_contract,
        np.asarray([0.0, 0.0, delta_m], dtype=np.float64),
    )
    observation, info = env.reset(seed=seed, options=options)
    limit_count = 0
    inertia_norms: list[float] = []
    step_count = 0
    numerical_failure = False
    while True:
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        limit_count += int(info["robot_force_limited"])
        inertia_norms.append(
            float(np.linalg.norm(info["robot_inertia_force_n"]))
        )
        numerical_failure = numerical_failure or bool(terminated)
        step_count += 1
        if terminated or truncated:
            break
    result = {
        "seed": seed,
        "delta_m": delta_m,
        "force_limit_fraction": limit_count / step_count,
        "mean_inertia_force_n": float(np.mean(inertia_norms)),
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
        "--base-m-candidates",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_INERTIA_SCALE_CALIBRATION.json",
    )
    args = parser.parse_args()
    if args.episode_seconds <= 0.0:
        raise ValueError("episode duration must be positive")
    if (
        not args.base_m_candidates
        or any(
            not np.isfinite(value) or value <= 0.0
            for value in args.base_m_candidates
        )
    ):
        raise ValueError("all inertia candidates must be finite and positive")

    base_config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        action_profile="kdm_experimental_v1",
        episode_seconds=args.episode_seconds,
    )
    scenarios = [
        scenario
        for scenario in one_factor_scenarios()
        if scenario.name in {"reference", "task_speed_fast"}
    ]
    seeds = [101, 102, 103, 104, 105]
    delta_m_values = (-0.20, 0.0, 0.40)
    numerical_tolerance = 1e-10
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for base_m in sorted(set(args.base_m_candidates)):
        config = replace(base_config, base_m_kg=base_m)
        candidate_rows: list[dict[str, object]] = []
        for scenario in scenarios:
            for seed in seeds:
                for delta_m in delta_m_values:
                    row = {
                        "base_m_kg": base_m,
                        "scenario": scenario.name,
                        **run_episode(
                            config,
                            seed=seed,
                            options=scenario.reset_options(),
                            delta_m=delta_m,
                        ),
                    }
                    rows.append(row)
                    candidate_rows.append(row)

        paired_position_differences: list[float] = []
        for scenario in scenarios:
            for seed in seeds:
                subset = {
                    float(row["delta_m"]): row
                    for row in candidate_rows
                    if row["scenario"] == scenario.name
                    and row["seed"] == seed
                }
                low = np.asarray(
                    subset[-0.20]["final_endpoint_position_m"],
                    dtype=np.float64,
                )
                high = np.asarray(
                    subset[0.40]["final_endpoint_position_m"],
                    dtype=np.float64,
                )
                paired_position_differences.append(
                    float(np.linalg.norm(high - low))
                )
        maximum_force_limit_fraction = max(
            float(row["force_limit_fraction"]) for row in candidate_rows
        )
        summary = {
            "base_m_kg": base_m,
            "maximum_force_limit_fraction": maximum_force_limit_fraction,
            "minimum_high_low_endpoint_difference_m": min(
                paired_position_differences
            ),
            "mean_high_low_endpoint_difference_m": float(
                np.mean(paired_position_differences)
            ),
            "any_numerical_failure": any(
                bool(row["numerical_failure"]) for row in candidate_rows
            ),
        }
        summary["eligible"] = (
            maximum_force_limit_fraction == 0.0
            and not summary["any_numerical_failure"]
            and summary["minimum_high_low_endpoint_difference_m"]
            > numerical_tolerance
        )
        summaries.append(summary)

    eligible = [item for item in summaries if item["eligible"]]
    selected = (
        max(eligible, key=lambda item: float(item["base_m_kg"]))
        if eligible
        else None
    )
    report = {
        "scope": "simulation_inertia_scale_calibration_not_real_robot_evidence",
        "selection_rule": (
            "Select the largest predefined equivalent-inertia baseline with "
            "zero command-force limiting in every matched intervention run, "
            "no numerical failure, and a nonzero high-minus-low inertia "
            "effect on the following endpoint state."
        ),
        "axis_force_limit_n": base_config.axis_force_limit_n,
        "scenarios": [scenario.to_dict() for scenario in scenarios],
        "seeds": seeds,
        "delta_m_values": delta_m_values,
        "base_m_candidates_kg": sorted(set(args.base_m_candidates)),
        "selected": selected,
        "summaries": summaries,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output)
    if selected is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

