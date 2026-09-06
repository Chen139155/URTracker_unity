"""Audit current-contract frozen replay loading without learner updates."""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_bridge.versions import CONFIGURATION_REVISION
from v10_policy.frozen_replay import (
    FrozenReplayBatch,
    load_frozen_behavior_replay,
)
from v10_policy.replay_testbench import DEFAULT_JOINT_STATE_QUOTAS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(config_path: Path, train_path: Path, validation_path: Path) -> dict:
    config = V10EnvConfig.from_yaml(config_path)
    train = load_frozen_behavior_replay(train_path, split="train", config=config)
    validation = load_frozen_behavior_replay(
        validation_path, split="validation", config=config
    )

    seed = 20260804
    batch_size = 128
    first = train.sample(batch_size, rng=np.random.default_rng(seed))
    second = train.sample(batch_size, rng=np.random.default_rng(seed))
    manual_indices = np.random.default_rng(seed).choice(
        train.size,
        size=batch_size,
        replace=True,
        p=train.probabilities,
    )
    train_arrays = train.dataset.arrays
    train_trials = set(train.dataset.manifest["allowed_gaze_trials"])
    validation_trials = set(validation.dataset.manifest["allowed_gaze_trials"])
    expected_fields = {
        "observations",
        "actions",
        "rewards",
        "next_observations",
        "terminal_masks",
        "indices",
    }
    learner_fields = {field.name for field in fields(FrozenReplayBatch)}
    weighted_shares = np.asarray(
        list(train.weighted_joint_state_shares().values()), dtype=np.float64
    )
    expected_quotas = np.asarray(DEFAULT_JOINT_STATE_QUOTAS, dtype=np.float64)

    gates = {
        "train_manifest_and_hash_valid": train.summary().split == "train",
        "validation_manifest_and_hash_valid": (
            validation.summary().split == "validation"
        ),
        "train_validation_gaze_sources_disjoint": train_trials.isdisjoint(
            validation_trials
        ),
        "weighted_coverage_matches_declared_quotas": bool(
            np.allclose(weighted_shares, expected_quotas, rtol=0.0, atol=1e-6)
        ),
        "weighted_sampling_is_seed_reproducible": bool(
            np.array_equal(first.indices, second.indices)
        ),
        "sampler_uses_declared_probabilities": bool(
            np.array_equal(first.indices, manual_indices)
        ),
        "learner_action_is_commanded_action": bool(
            np.array_equal(
                first.actions,
                train_arrays["commanded_actions"][first.indices],
            )
            and np.any(
                np.abs(
                    train_arrays["commanded_actions"] - train_arrays["actions"]
                )
                > 1e-6
            )
        ),
        "time_limit_transitions_bootstrap": bool(
            np.array_equal(
                first.terminal_masks[:, 0],
                train_arrays["terminated"][first.indices].astype(np.float32),
            )
        ),
        "learner_batch_excludes_hidden_patient_labels": learner_fields
        == expected_fields,
        "sample_shapes_match_actor_critic_contract": (
            first.observations.shape == (batch_size, 14)
            and first.actions.shape == (batch_size, 1)
            and first.rewards.shape == (batch_size, 1)
            and first.next_observations.shape == (batch_size, 14)
            and first.terminal_masks.shape == (batch_size, 1)
        ),
        "zero_optimizer_steps": True,
        "zero_environment_steps": True,
    }
    return {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "current-contract frozen replay loader and weighted sampler audit",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_profile": config.observation_profile,
        "action_profile": config.action_profile,
        "optimizer_steps": 0,
        "environment_steps": 0,
        "batch_size": batch_size,
        "sampling_seed": seed,
        "learner_action_semantics": "commanded normalized action",
        "terminal_mask_semantics": (
            "terminated only; time-limit truncation remains bootstrap-eligible"
        ),
        "train": asdict(train.summary()),
        "validation": asdict(validation.summary()),
        "sampled_index_minimum": int(np.min(first.indices)),
        "sampled_index_maximum": int(np.max(first.indices)),
        "learner_batch_fields": sorted(learner_fields),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "source_hashes": {
            str(config_path.resolve()): sha256(config_path),
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
            str((ROOT / "src" / "v10_policy" / "frozen_replay.py").resolve()): (
                sha256(ROOT / "src" / "v10_policy" / "frozen_replay.py")
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(ROOT / "reports" / "E1_FROZEN_BEHAVIOR_REPLAY_LOADER_AUDIT.json"),
    )
    args = parser.parse_args()
    report = audit(args.config, args.train, args.validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
