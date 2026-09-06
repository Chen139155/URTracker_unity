"""Verify that a versioned gaze ablation changes observation access only."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, choices=(3, 4), default=3)
    args = parser.parse_args()
    multimodal_profile = f"multimodal_v{args.version}"
    mechanical_profile = f"mechanical_v{args.version}"
    base = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=5.0,
    )
    seeds = [11, 22, 33, 44, 55]
    rows: list[dict[str, float | int]] = []
    for seed in seeds:
        multimodal = V10AssistEnv(
            replace(base, observation_profile=multimodal_profile),
            seed=seed,
        )
        mechanical = V10AssistEnv(
            replace(base, observation_profile=mechanical_profile),
            seed=seed,
        )
        options = {
            "ability": 0.45,
            "engagement_level": 0.55,
            "attention_level": 0.35,
            "trajectory_period_seconds": 8.0,
            "initial_phase_rad": 0.4,
        }
        multimodal.reset(seed=seed, options=options)
        mechanical.reset(seed=seed, options=options)
        action_rng = np.random.default_rng(seed + 1000)
        differences = {
            "maximum_position_difference_m": 0.0,
            "maximum_interaction_force_difference_n": 0.0,
            "maximum_robot_force_difference_n": 0.0,
            "maximum_patient_support_difference_n": 0.0,
            "maximum_robot_support_difference_n": 0.0,
            "maximum_assistance_need_difference": 0.0,
        }
        if args.version >= 4:
            differences["maximum_assistance_gap_difference"] = 0.0
        steps = 0
        while True:
            action = action_rng.uniform(-0.5, 0.5, size=2).astype(
                np.float32
            )
            _, _, mm_terminated, mm_truncated, mm_info = multimodal.step(
                action
            )
            _, _, me_terminated, me_truncated, me_info = mechanical.step(
                action
            )
            pairs = {
                "maximum_position_difference_m": (
                    mm_info["endpoint_position_m"],
                    me_info["endpoint_position_m"],
                ),
                "maximum_interaction_force_difference_n": (
                    mm_info["interaction_force_n"],
                    me_info["interaction_force_n"],
                ),
                "maximum_robot_force_difference_n": (
                    mm_info["robot_command_force_n"],
                    me_info["robot_command_force_n"],
                ),
                "maximum_patient_support_difference_n": (
                    mm_info["patient_task_support_n"],
                    me_info["patient_task_support_n"],
                ),
                "maximum_robot_support_difference_n": (
                    mm_info["robot_task_support_n"],
                    me_info["robot_task_support_n"],
                ),
                "maximum_assistance_need_difference": (
                    mm_info["assistance_need_score"],
                    me_info["assistance_need_score"],
                ),
            }
            if args.version >= 4:
                pairs["maximum_assistance_gap_difference"] = (
                    mm_info["raw_observation"]["assistance_gap_score"],
                    me_info["raw_observation"]["assistance_gap_score"],
                )
            for field, (first, second) in pairs.items():
                differences[field] = max(
                    differences[field],
                    float(
                        np.max(
                            np.abs(
                                np.asarray(first, dtype=np.float64)
                                - np.asarray(second, dtype=np.float64)
                            )
                        )
                    ),
                )
            steps += 1
            if mm_terminated or mm_truncated:
                if (mm_terminated, mm_truncated) != (
                    me_terminated,
                    me_truncated,
                ):
                    raise RuntimeError("paired environments ended differently")
                break
        rows.append({"seed": seed, "steps": steps, **differences})
        multimodal.close()
        mechanical.close()

    maximums = {
        field: max(float(row[field]) for row in rows)
        for field in rows[0]
        if field.startswith("maximum_")
    }
    report = {
        "scope": (
            f"paired_v{args.version}_observation_access_audit_"
            "not_policy_benefit"
        ),
        "contract": (
            "The paired environments receive identical patient factors, "
            "target, disturbances, random seeds, and action sequence. "
            f"Mechanical V{args.version} removes only the policy-facing "
            "gaze feature."
        ),
        "profiles": [multimodal_profile, mechanical_profile],
        "seeds": seeds,
        "maximum_differences": maximums,
        "physics_and_mechanical_summaries_match_exactly": all(
            value == 0.0 for value in maximums.values()
        ),
        "rows": rows,
    }
    output = (
        ROOT
        / "reports"
        / f"E0_PAIRED_V{args.version}_OBSERVATION_AUDIT.json"
    )
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
