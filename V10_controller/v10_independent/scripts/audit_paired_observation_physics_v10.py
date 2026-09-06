"""Verify that the V2 gaze ablation changes observation access only."""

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
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    base = replace(base, episode_seconds=5.0)
    seeds = [11, 22, 33, 44, 55]
    rows: list[dict[str, float | int]] = []

    for seed in seeds:
        multimodal = V10AssistEnv(
            replace(base, observation_profile="multimodal_v2"),
            seed=seed,
        )
        mechanical = V10AssistEnv(
            replace(base, observation_profile="mechanical_v2"),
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
        maximum_position_difference = 0.0
        maximum_interaction_force_difference = 0.0
        maximum_robot_force_difference = 0.0
        steps = 0
        while True:
            action = action_rng.uniform(-0.5, 0.5, size=2).astype(np.float32)
            _, _, mm_terminated, mm_truncated, mm_info = multimodal.step(action)
            _, _, me_terminated, me_truncated, me_info = mechanical.step(action)
            maximum_position_difference = max(
                maximum_position_difference,
                float(
                    np.max(
                        np.abs(
                            np.asarray(mm_info["endpoint_position_m"])
                            - np.asarray(me_info["endpoint_position_m"])
                        )
                    )
                ),
            )
            maximum_interaction_force_difference = max(
                maximum_interaction_force_difference,
                float(
                    np.max(
                        np.abs(
                            np.asarray(mm_info["interaction_force_n"])
                            - np.asarray(me_info["interaction_force_n"])
                        )
                    )
                ),
            )
            maximum_robot_force_difference = max(
                maximum_robot_force_difference,
                float(
                    np.max(
                        np.abs(
                            np.asarray(mm_info["robot_command_force_n"])
                            - np.asarray(me_info["robot_command_force_n"])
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
        rows.append(
            {
                "seed": seed,
                "steps": steps,
                "maximum_position_difference_m": (
                    maximum_position_difference
                ),
                "maximum_interaction_force_difference_n": (
                    maximum_interaction_force_difference
                ),
                "maximum_robot_force_difference_n": (
                    maximum_robot_force_difference
                ),
            }
        )
        multimodal.close()
        mechanical.close()

    maximums = {
        field: max(float(row[field]) for row in rows)
        for field in (
            "maximum_position_difference_m",
            "maximum_interaction_force_difference_n",
            "maximum_robot_force_difference_n",
        )
    }
    report = {
        "scope": "paired_observation_access_audit_not_policy_benefit",
        "contract": (
            "The paired environments receive identical patient factors, "
            "target, disturbances, random seeds, and action sequence. Only "
            "the policy-facing gaze feature is removed in mechanical_v2."
        ),
        "profiles": ["multimodal_v2", "mechanical_v2"],
        "seeds": seeds,
        "maximum_differences": maximums,
        "physics_matched_exactly": all(value == 0.0 for value in maximums.values()),
        "rows": rows,
    }
    output = ROOT / "reports" / "E0_PAIRED_OBSERVATION_PHYSICS_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
