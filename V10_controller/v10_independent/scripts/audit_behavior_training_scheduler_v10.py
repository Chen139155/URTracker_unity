"""Audit episode-level patient coverage without training a learner."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_bridge.observation_contract import ObservationContract
from v10_env.behavior import BEHAVIOR_PROFILE_NAMES
from v10_env.config import V10EnvConfig
from v10_policy.behavior_training_env import (
    BehaviorPatientScenarioEnv,
    behavior_training_scenarios,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(config: V10EnvConfig, seed: int) -> list[dict[str, Any]]:
    scenarios = behavior_training_scenarios()
    environment = BehaviorPatientScenarioEnv(
        config,
        scheduler_seed=seed,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48)),
    )
    rows = []
    try:
        for episode_index in range(len(scenarios)):
            observation, info = environment.reset(
                seed=seed if episode_index == 0 else None
            )
            rows.append(
                {
                    "scenario_id": int(info["training_scenario_id"]),
                    "group_id": int(info["training_scenario_group_id"]),
                    "epoch": int(info["training_schedule_epoch"]),
                    "episode_index": int(info["training_episode_index"]),
                    "episode_seed": int(info["training_episode_seed"]),
                    "ability": float(info["episode_initial_ability"]),
                    "behavior_profile": str(info["episode_behavior_profile"]),
                    "low_recruitment_fraction": float(
                        info["low_participation_recruitment_fraction"]
                    ),
                    "phase_rad": float(info["initial_phase_rad"]),
                    "period_seconds": float(
                        info["trajectory_period_seconds"]
                    ),
                    "gaze_source": int(
                        info["training_gaze_source_sequence_index"]
                    ),
                    "observation_shape": list(observation.shape),
                    "current_delta_k_norm": float(observation[-1]),
                }
            )
    finally:
        environment.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument("--seed", type=int, default=2026080402)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_TRAINING_SCHEDULER_AUDIT.json",
    )
    args = parser.parse_args()
    config = V10EnvConfig.from_yaml(args.config)
    scenarios = behavior_training_scenarios()
    first = collect(config, args.seed)
    second = collect(config, args.seed)
    scenario_ids = [row["scenario_id"] for row in first]
    profiles = {row["behavior_profile"] for row in first}
    abilities = {row["ability"] for row in first}
    fractions = {row["low_recruitment_fraction"] for row in first}
    phases = {row["phase_rad"] for row in first}
    periods = {row["period_seconds"] for row in first}
    reproducibility_fields = (
        "scenario_id",
        "episode_seed",
        "gaze_source",
        "ability",
        "behavior_profile",
        "low_recruitment_fraction",
        "phase_rad",
        "period_seconds",
    )
    reproducible = all(
        all(left[field] == right[field] for field in reproducibility_fields)
        for left, right in zip(first, second, strict=True)
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "behavior-patient online environment schedule audit",
        "learner_training_steps": 0,
        "optimizer_steps": 0,
        "simulator_transition_steps": 0,
        "scheduler_seed": args.seed,
        "scenario_count": len(scenarios),
        "coverage": {
            "abilities": sorted(abilities),
            "behavior_profiles": sorted(profiles),
            "low_recruitment_fractions": sorted(fractions),
            "phases_rad": sorted(phases),
            "periods_seconds": sorted(periods),
            "gaze_sources_used": sorted(
                {row["gaze_source"] for row in first}
            ),
        },
        "policy_observation_order": list(
            ObservationContract(config.observation_profile).order
        ),
        "hidden_patient_fields_excluded_from_policy": [
            "ability",
            "behavior_profile",
            "participation_state",
            "low_recruitment_fraction",
            "scenario_id",
            "episode_seed",
        ],
        "gates": {
            "one_complete_coverage_epoch": len(first) == len(scenarios),
            "every_scenario_once": (
                len(set(scenario_ids)) == len(scenarios)
                and set(scenario_ids) == set(range(len(scenarios)))
            ),
            "all_behavior_profiles_present": profiles == set(BEHAVIOR_PROFILE_NAMES),
            "all_ability_anchors_present": abilities == {0.2, 0.5, 0.8},
            "all_low_recruitment_anchors_present": fractions == {0.25, 0.5, 0.75},
            "all_trajectory_phases_present": len(phases) == 4,
            "both_trajectory_periods_present": periods == {8.0, 11.0},
            "training_gaze_pool_only": all(
                0 <= row["gaze_source"] <= 47 for row in first
            ),
            "compact_observation_shape": all(
                row["observation_shape"] == [14] for row in first
            ),
            "reset_action_state_is_zero": all(
                row["current_delta_k_norm"] == 0.0 for row in first
            ),
            "schedule_reproducible": reproducible,
        },
        "source_hashes": {
            str(args.config.resolve()): sha256(args.config),
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
            str(
                (ROOT / "src" / "v10_policy" / "behavior_training_env.py").resolve()
            ): sha256(ROOT / "src" / "v10_policy" / "behavior_training_env.py"),
        },
    }
    report["all_gates_passed"] = all(report["gates"].values())
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "scenario_count": report["scenario_count"],
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
