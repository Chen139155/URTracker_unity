"""Audit episode and replay coverage in the mechanics-first pilot."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = ROOT / "experiments" / "E1_training" / "mechanics_first_pilot"
CONDITIONS = (
    "pilot_mechanical_kd",
    "pilot_multimodal_kd",
    "pilot_mechanical_kd_fixed_m",
    "pilot_mechanical_kdm",
)


def read_monitor(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8").splitlines()
    header_index = next(
        index for index, line in enumerate(lines) if line.startswith("r,")
    )
    return pd.read_csv(path, skiprows=header_index)


def main() -> None:
    manifest = json.loads(
        (PILOT_ROOT / "experiment_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    training = manifest["training"]
    expected_steps_per_episode = int(
        round(training["episode_seconds"] * 50.0)
    )
    rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        directory = PILOT_ROOT / condition / "seed_3101"
        model_name = f"v10_{condition}_seed3101"
        monitor = read_monitor(directory / "monitor.csv")
        prefill = json.loads(
            (
                directory / f"{model_name}.replay_prefill.json"
            ).read_text(encoding="utf-8")
        )
        rewards = monitor["r"].to_numpy(dtype=np.float64)
        lengths = monitor["l"].to_numpy(dtype=np.int64)
        rows.append(
            {
                "condition": condition,
                "complete_online_training_episodes": int(len(monitor)),
                "logged_online_steps": int(np.sum(lengths)),
                "expected_steps_per_complete_episode": (
                    expected_steps_per_episode
                ),
                "mean_episode_reward": float(np.mean(rewards)),
                "first_half_mean_episode_reward": float(
                    np.mean(rewards[: max(1, len(rewards) // 2)])
                ),
                "second_half_mean_episode_reward": float(
                    np.mean(rewards[len(rewards) // 2 :])
                ),
                "episode_reward_minimum": float(np.min(rewards)),
                "episode_reward_maximum": float(np.max(rewards)),
                "replay_prefill_steps": int(prefill["added_steps"]),
                "replay_source_counts": prefill["source_counts"],
                "replay_scenario_counts": prefill["scenario_counts"],
                "replay_mean_reward": float(prefill["mean_reward"]),
                "replay_minimum_reward": float(prefill["minimum_reward"]),
                "replay_maximum_reward": float(prefill["maximum_reward"]),
                "replay_action_minimum": prefill["action_minimum"],
                "replay_action_maximum": prefill["action_maximum"],
            }
        )

    minimum_complete_episodes = min(
        int(row["complete_online_training_episodes"]) for row in rows
    )
    report = {
        "scope": "pilot_learning_coverage_audit_not_performance_evidence",
        "registered_training_steps": training["timesteps"],
        "registered_episode_seconds": training["episode_seconds"],
        "outer_decision_hz": 50,
        "expected_steps_per_complete_episode": expected_steps_per_episode,
        "registered_one_factor_scenario_count": 9,
        "minimum_complete_online_episodes_across_conditions": (
            minimum_complete_episodes
        ),
        "coverage_interpretation": (
            "Ten thousand steps at 25 s per episode provide only eight "
            "complete online episodes. This is fewer than the nine registered "
            "one-factor conditions and is insufficient for repeated coverage "
            "of factorized patient states. Structured replay supplies broad "
            "initial transitions but does not replace independently evolving "
            "online episodes."
        ),
        "next_budget_basis": {
            "episode_seconds": 10.0,
            "steps_per_episode": 500,
            "minimum_complete_episodes": 90,
            "corresponding_minimum_environment_steps": 45000,
            "reason": (
                "Ten complete online episodes per registered one-factor "
                "condition provide repeated state trajectories while keeping "
                "the budget expressed in interpretable episode coverage."
            ),
        },
        "conditions": rows,
    }
    output = PILOT_ROOT / "pilot_learning_coverage_audit.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    sys.exit(main())
