"""Build audited 0.5 s learner blocks from the frozen 20 ms replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_policy.block_replay import (
    BLOCK_REPLAY_PROFILE,
    project_behavior_replay_to_blocks,
)
from v10_policy.frozen_replay import load_frozen_behavior_replay
from v10_policy.model_metadata import sha256_file
from v10_policy.replay_testbench import DEFAULT_JOINT_STATE_QUOTAS


def build_split(
    *,
    source_path: Path,
    destination_path: Path,
    split: str,
    config: V10EnvConfig,
    outer_steps_per_block: int,
) -> dict[str, object]:
    source = load_frozen_behavior_replay(source_path, split=split, config=config)
    projected, summary = project_behavior_replay_to_blocks(
        source.dataset,
        outer_steps_per_block=outer_steps_per_block,
        outer_dt_seconds=config.outer_dt,
        micro_discount_gamma=config.reward_discount_gamma,
    )
    projected.manifest["block_projection"] = {
        "source_dataset_path": str(source_path.resolve()),
        "source_dataset_sha256": sha256_file(source_path),
        "source_manifest_path": str(source_path.with_suffix(".manifest.json").resolve()),
        "source_manifest_sha256": sha256_file(
            source_path.with_suffix(".manifest.json")
        ),
        "dynamics_recomputed": False,
    }
    if destination_path.exists() or destination_path.with_suffix(
        ".manifest.json"
    ).exists():
        raise FileExistsError(f"block replay destination exists: {destination_path}")
    artifacts = projected.save(destination_path)
    gaze_trials_used = sorted(
        {
            int(value)
            for value in projected.arrays[
                "episode_gaze_source_sequence_indices"
            ]
        }
    )
    return {
        "source": str(source_path.resolve()),
        "destination": str(destination_path.resolve()),
        "artifacts": artifacts,
        "summary": asdict(summary),
        "validation": projected.validate(),
        "gaze_trials_used": gaze_trials_used,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train-source",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_COMPACT_OBSERVABLE_FULL.npz",
    )
    parser.add_argument(
        "--validation-source",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_COMPACT_OBSERVABLE_FULL.npz",
    )
    parser.add_argument(
        "--train-destination",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_BLOCK_0P5S.npz",
    )
    parser.add_argument(
        "--validation-destination",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_BLOCK_0P5S.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_BLOCK_0P5S_AUDIT.json",
    )
    args = parser.parse_args()

    config = V10EnvConfig.from_yaml(args.config)
    outer_steps_per_block = int(round(0.5 / config.outer_dt))
    if not np.isclose(
        outer_steps_per_block * config.outer_dt, 0.5, rtol=0.0, atol=1e-12
    ):
        raise ValueError("0.5 s decision interval does not align with outer dt")
    train = build_split(
        source_path=args.train_source,
        destination_path=args.train_destination,
        split="train",
        config=config,
        outer_steps_per_block=outer_steps_per_block,
    )
    validation = build_split(
        source_path=args.validation_source,
        destination_path=args.validation_destination,
        split="validation",
        config=config,
        outer_steps_per_block=outer_steps_per_block,
    )
    train_gaze = set(train["gaze_trials_used"])
    validation_gaze = set(validation["gaze_trials_used"])
    quota = np.asarray(DEFAULT_JOINT_STATE_QUOTAS, dtype=np.float64)
    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "frozen_behavior_0p5s_action_block_replay",
        "contract": str(
            (ROOT / "docs" / "V10_FROZEN_BEHAVIOR_BLOCK_REPLAY_CONTRACT.md").resolve()
        ),
        "temporal_contract": BLOCK_REPLAY_PROFILE,
        "simulator_steps": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "online_sac_steps": 0,
        "train": train,
        "validation": validation,
    }
    summaries = (train["summary"], validation["summary"])
    report["gates"] = {
        "every_episode_has_50_blocks": all(
            summary["blocks_per_episode"] == 50 for summary in summaries
        ),
        "all_blocks_hold_one_command": all(
            summary["nonconstant_command_block_count"] == 0
            for summary in summaries
        ),
        "all_blocks_complete": all(
            summary["incomplete_block_count"] == 0 for summary in summaries
        ),
        "block_rewards_exact": all(
            summary["maximum_reward_reconstruction_error"] == 0.0
            for summary in summaries
        ),
        "block_observation_continuity_exact": all(
            summary["maximum_observation_continuity_error"] == 0.0
            for summary in summaries
        ),
        "all_held_targets_reached": all(
            summary["target_not_reached_count"] == 0 for summary in summaries
        ),
        "weighted_state_quotas_exact": all(
            np.allclose(
                list(summary["weighted_joint_state_shares"].values()),
                quota,
                rtol=0.0,
                atol=1e-6,
            )
            for summary in summaries
        ),
        "no_numerical_failure": all(
            item["validation"]["numerical_failure_count"] == 0
            for item in (train, validation)
        ),
        "no_robot_force_limit": all(
            item["validation"]["robot_force_limited_count"] == 0
            for item in (train, validation)
        ),
        "source_gaze_splits_remain_disjoint": not bool(train_gaze & validation_gaze),
        "zero_simulator_and_learner_updates": True,
    }
    report["all_gates_passed"] = all(report["gates"].values())
    report["decision"] = (
        "register block-level Critic effect audit"
        if report["all_gates_passed"]
        else "stop before block-level Critic fitting"
    )
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "gates": report["gates"],
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
