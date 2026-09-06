"""Verify that policy-facing observation profiles do not alter physics."""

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


def main() -> None:
    base = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=10.0,
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    profiles = (
        "multimodal_direct_v1",
        "multimodal_patient_response_gaze_history_v1",
        "mechanical_patient_response_v1",
    )
    seeds = (101, 102, 103)
    rows: list[dict[str, float | int]] = []
    for seed in seeds:
        environments = [
            V10AssistEnv(replace(base, observation_profile=profile))
            for profile in profiles
        ]
        options = {
            "ability": 0.50,
            "engagement_level": 0.50,
            "attention_level": 0.60,
            "trajectory_period_seconds": 8.0,
        }
        for environment in environments:
            environment.reset(seed=seed, options=options)
        maximums = {
            "maximum_position_difference_m": 0.0,
            "maximum_interaction_force_difference_n": 0.0,
            "maximum_robot_force_difference_n": 0.0,
            "maximum_patient_active_force_difference_n": 0.0,
        }
        action = np.asarray([0.50], dtype=np.float32)
        steps = 0
        while True:
            first = environments[0].step(action)
            comparisons = [
                environment.step(action)
                for environment in environments[1:]
            ]
            first_info = first[4]
            for comparison in comparisons:
                comparison_info = comparison[4]
                pairs = {
                    "maximum_position_difference_m": (
                        first_info["endpoint_position_m"],
                        comparison_info["endpoint_position_m"],
                    ),
                    "maximum_interaction_force_difference_n": (
                        first_info["interaction_force_n"],
                        comparison_info["interaction_force_n"],
                    ),
                    "maximum_robot_force_difference_n": (
                        first_info["robot_command_force_n"],
                        comparison_info["robot_command_force_n"],
                    ),
                    "maximum_patient_active_force_difference_n": (
                        first_info["patient_active_endpoint_force_n"],
                        comparison_info["patient_active_endpoint_force_n"],
                    ),
                }
                for name, (first_value, comparison_value) in pairs.items():
                    maximums[name] = max(
                        maximums[name],
                        float(
                            np.max(
                                np.abs(
                                    np.asarray(first_value, dtype=np.float64)
                                    - np.asarray(
                                        comparison_value,
                                        dtype=np.float64,
                                    )
                                )
                            )
                        ),
                    )
            steps += 1
            if first[2] or first[3]:
                if any(
                    (first[2], first[3]) != (comparison[2], comparison[3])
                    for comparison in comparisons
                ):
                    raise RuntimeError(
                        "paired environments ended differently"
                    )
                break
        rows.append({"seed": seed, "steps": steps, **maximums})
        for environment in environments:
            environment.close()

    maximum_differences = {
        name: max(float(row[name]) for row in rows)
        for name in rows[0]
        if name.startswith("maximum_")
    }
    report = {
        "scope": "policy_observation_profile_physics_invariance",
        "profiles": list(profiles),
        "action_profile": base.action_profile,
        "constant_delta_k": 0.50,
        "seeds": list(seeds),
        "maximum_differences": maximum_differences,
        "physics_match_exactly": all(
            value == 0.0 for value in maximum_differences.values()
        ),
        "rows": rows,
    }
    output = ROOT / "reports" / "E0_OBSERVATION_PROFILE_INVARIANCE_AUDIT.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    if not report["physics_match_exactly"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
