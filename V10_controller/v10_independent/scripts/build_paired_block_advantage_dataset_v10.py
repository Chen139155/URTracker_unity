"""Collect paired training branches and project the fixed validation audit."""

from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit_frozen_critic_paired_counterfactual_v10 import (
    reconstruct_checkpoint,
    sha256,
)
from audit_frozen_block_critic_paired_counterfactual_v10 import build_scenarios
from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_policy.frozen_replay import load_frozen_behavior_replay
from v10_policy.paired_block_advantage import (
    PAIRED_ADVANTAGE_PROFILE,
    PairedBlockAdvantageDataset,
    center_action_returns,
    coverage_weights_from_codes,
)


TRAIN_CHECKPOINT_SEED = 20260806
CHECKPOINT_START_BLOCK = 8
CHECKPOINT_STOP_BLOCK = 41
CANDIDATE_BLOCK_STEPS = 25


def collect_shard(
    *,
    config_path: str,
    source_path: str,
    block_path: str,
    episode_ids: list[int],
    checkpoint_blocks: list[int],
    normalized_grid: list[list[float]],
    residual_grid: list[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = V10EnvConfig.from_yaml(Path(config_path))
    source = load_frozen_behavior_replay(
        Path(source_path), split="train", config=config
    )
    block = load_frozen_behavior_replay(
        Path(block_path), split="train", config=config
    )
    source_arrays = source.dataset.arrays
    block_arrays = block.dataset.arrays
    scenarios = build_scenarios(block_arrays)
    normalized_actions = np.asarray(normalized_grid, dtype=np.float32)
    residual_actions = np.asarray(residual_grid, dtype=np.float64)
    records: list[dict[str, Any]] = []
    maximum_source_observation_error = 0.0
    maximum_block_observation_error = 0.0
    maximum_paired_initial_error = 0.0
    source_index_mismatches = 0
    gaze_source_mismatches = 0
    gaze_start_mismatches = 0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    early_end_count = 0
    simulator_steps = 0
    for episode_id in episode_ids:
        checkpoint_block = int(checkpoint_blocks[episode_id])
        checkpoint_step = checkpoint_block * CANDIDATE_BLOCK_STEPS
        env, observation, _, source_indices, commands = reconstruct_checkpoint(
            config=config,
            arrays=source_arrays,
            scenarios=scenarios,
            episode_id=episode_id,
            checkpoint_step=checkpoint_step,
        )
        simulator_steps += checkpoint_step
        block_indices = np.flatnonzero(block_arrays["episode_ids"] == episode_id)
        block_transition = int(block_indices[checkpoint_block])
        source_transition = int(source_indices[checkpoint_step])
        maximum_source_observation_error = max(
            maximum_source_observation_error,
            float(
                np.max(
                    np.abs(
                        observation
                        - source_arrays["observations"][source_transition]
                    )
                )
            ),
        )
        maximum_block_observation_error = max(
            maximum_block_observation_error,
            float(
                np.max(
                    np.abs(
                        observation
                        - block_arrays["observations"][block_transition]
                    )
                )
            ),
        )
        source_index_mismatches += int(
            int(block_arrays["block_source_start_indices"][block_transition])
            != source_transition
        )
        gaze_source_mismatches += int(
            env.gaze.source_sequence_index
            != int(source_arrays["episode_gaze_source_sequence_indices"][episode_id])
        )
        gaze_start_mismatches += int(
            env.gaze.source_start_index
            != int(source_arrays["episode_gaze_source_start_indices"][episode_id])
        )

        empirical_returns = []
        branch_initials = []
        for candidate in normalized_actions:
            branch = copy.deepcopy(env)
            branch_initials.append(observation.copy())
            discounted_return = 0.0
            discount = 1.0
            candidate_stop = checkpoint_step + CANDIDATE_BLOCK_STEPS
            for local_step in range(checkpoint_step, len(source_indices)):
                command = candidate if local_step < candidate_stop else commands[local_step]
                _, reward, terminated, truncated, info = branch.step(command)
                simulator_steps += 1
                discounted_return += discount * float(reward)
                discount *= config.reward_discount_gamma
                numerical_failure_count += int(bool(terminated))
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                if terminated or truncated:
                    if local_step != len(source_indices) - 1:
                        early_end_count += 1
                    break
            empirical_returns.append(discounted_return)
            branch.close()
        env.close()
        for branch_initial in branch_initials[1:]:
            maximum_paired_initial_error = max(
                maximum_paired_initial_error,
                float(np.max(np.abs(branch_initials[0] - branch_initial))),
            )
        records.append(
            {
                "episode_id": episode_id,
                "scenario_id": int(block_arrays["scenario_ids"][block_transition]),
                "checkpoint_block": checkpoint_block,
                "checkpoint_step": checkpoint_step,
                "observation": observation.astype(np.float32),
                "empirical_returns": np.asarray(
                    empirical_returns, dtype=np.float64
                ),
                "joint_state_code": int(
                    block_arrays["joint_state_codes"][block_transition]
                ),
                "ability": float(block_arrays["abilities"][block_transition]),
                "behavior_profile_code": int(
                    block_arrays["behavior_profile_codes"][block_transition]
                ),
                "participation_low": bool(
                    block_arrays["participation_low"][block_transition]
                ),
                "gaze_grade_code": int(
                    block_arrays["gaze_grade_codes"][block_transition]
                ),
                "gaze_source_sequence_index": int(
                    block_arrays["episode_gaze_source_sequence_indices"][episode_id]
                ),
                "residual_grid": residual_actions,
            }
        )
    return records, {
        "maximum_source_observation_absolute_error": (
            maximum_source_observation_error
        ),
        "maximum_block_observation_absolute_error": maximum_block_observation_error,
        "maximum_paired_initial_observation_absolute_error": (
            maximum_paired_initial_error
        ),
        "block_source_start_index_mismatch_count": source_index_mismatches,
        "gaze_source_mismatch_count": gaze_source_mismatches,
        "gaze_start_mismatch_count": gaze_start_mismatches,
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
        "early_end_count": early_end_count,
        "simulator_steps": simulator_steps,
    }


def records_to_dataset(
    records: list[dict[str, Any]],
    *,
    normalized_grid: np.ndarray,
    residual_grid: np.ndarray,
    manifest: dict[str, Any],
) -> PairedBlockAdvantageDataset:
    ordered = sorted(records, key=lambda row: int(row["episode_id"]))
    returns = np.asarray(
        [row["empirical_returns"] for row in ordered], dtype=np.float64
    )
    joint_codes = np.asarray(
        [row["joint_state_code"] for row in ordered], dtype=np.int8
    )
    arrays = {
        "observations": np.asarray(
            [row["observation"] for row in ordered], dtype=np.float32
        ),
        "empirical_returns": returns,
        "centered_returns": center_action_returns(returns),
        "sampling_weights": coverage_weights_from_codes(joint_codes),
        "episode_ids": np.asarray(
            [row["episode_id"] for row in ordered], dtype=np.int32
        ),
        "scenario_ids": np.asarray(
            [row["scenario_id"] for row in ordered], dtype=np.int32
        ),
        "checkpoint_blocks": np.asarray(
            [row["checkpoint_block"] for row in ordered], dtype=np.int16
        ),
        "checkpoint_steps": np.asarray(
            [row["checkpoint_step"] for row in ordered], dtype=np.int16
        ),
        "joint_state_codes": joint_codes,
        "abilities": np.asarray(
            [row["ability"] for row in ordered], dtype=np.float32
        ),
        "behavior_profile_codes": np.asarray(
            [row["behavior_profile_code"] for row in ordered], dtype=np.int8
        ),
        "participation_low": np.asarray(
            [row["participation_low"] for row in ordered], dtype=np.bool_
        ),
        "gaze_grade_codes": np.asarray(
            [row["gaze_grade_code"] for row in ordered], dtype=np.int8
        ),
        "gaze_source_sequence_indices": np.asarray(
            [row["gaze_source_sequence_index"] for row in ordered],
            dtype=np.int16,
        ),
        "normalized_action_grid": np.asarray(normalized_grid, dtype=np.float32),
        "residual_action_grid": np.asarray(residual_grid, dtype=np.float64),
    }
    return PairedBlockAdvantageDataset(arrays=arrays, manifest=manifest)


def validation_records(
    *,
    report: dict[str, Any],
    block_arrays: dict[str, np.ndarray],
    residual_grid: np.ndarray,
) -> list[dict[str, Any]]:
    records = []
    expected_keys = [f"{value:+.2f}" for value in residual_grid]
    for row in report["rows"]:
        episode_id = int(row["episode_id"])
        checkpoint_block = int(row["checkpoint_block"])
        block_indices = np.flatnonzero(block_arrays["episode_ids"] == episode_id)
        block_transition = int(block_indices[checkpoint_block])
        if list(row["empirical_returns"].keys()) != expected_keys:
            raise ValueError("validation report action order does not match contract")
        records.append(
            {
                "episode_id": episode_id,
                "scenario_id": int(block_arrays["scenario_ids"][block_transition]),
                "checkpoint_block": checkpoint_block,
                "checkpoint_step": int(row["checkpoint_step"]),
                "observation": block_arrays["observations"][block_transition],
                "empirical_returns": np.asarray(
                    list(row["empirical_returns"].values()), dtype=np.float64
                ),
                "joint_state_code": int(
                    block_arrays["joint_state_codes"][block_transition]
                ),
                "ability": float(block_arrays["abilities"][block_transition]),
                "behavior_profile_code": int(
                    block_arrays["behavior_profile_codes"][block_transition]
                ),
                "participation_low": bool(
                    block_arrays["participation_low"][block_transition]
                ),
                "gaze_grade_code": int(
                    block_arrays["gaze_grade_codes"][block_transition]
                ),
                "gaze_source_sequence_index": int(
                    block_arrays["episode_gaze_source_sequence_indices"][episode_id]
                ),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train-source",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--train-block",
        type=Path,
        default=(
            ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_BLOCK_0P5S.npz"
        ),
    )
    parser.add_argument(
        "--validation-block",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_BLOCK_0P5S.npz"
        ),
    )
    parser.add_argument(
        "--validation-report",
        type=Path,
        default=(
            ROOT / "reports" / "E1_BLOCK_CRITIC_PAIRED_COUNTERFACTUAL_AUDIT.json"
        ),
    )
    parser.add_argument(
        "--train-output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_PAIRED_BLOCK_ADVANTAGE_TRAIN_DATASET.npz"
        ),
    )
    parser.add_argument(
        "--validation-output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_PAIRED_BLOCK_ADVANTAGE_VALIDATION_DATASET.npz"
        ),
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=(ROOT / "reports" / "E1_PAIRED_BLOCK_ADVANTAGE_DATA_AUDIT.json"),
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    destinations = (
        args.train_output,
        args.train_output.with_suffix(".manifest.json"),
        args.validation_output,
        args.validation_output.with_suffix(".manifest.json"),
        args.audit_output,
    )
    if any(path.exists() for path in destinations):
        raise FileExistsError("a paired advantage destination already exists")
    if args.workers <= 0:
        raise ValueError("worker count must be positive")

    config = V10EnvConfig.from_yaml(args.config)
    train_block = load_frozen_behavior_replay(
        args.train_block, split="train", config=config
    )
    validation_block = load_frozen_behavior_replay(
        args.validation_block, split="validation", config=config
    )
    episode_count = len(train_block.dataset.arrays["episode_episode_ids"])
    checkpoint_blocks = np.random.default_rng(TRAIN_CHECKPOINT_SEED).choice(
        np.arange(CHECKPOINT_START_BLOCK, CHECKPOINT_STOP_BLOCK + 1),
        size=episode_count,
        replace=True,
    )
    action_contract = ActionContract(config.action_profile)
    residual_grid = np.asarray(
        action_contract.calibration_residual_grid, dtype=np.float64
    )
    normalized_grid = np.asarray(
        [
            action_contract.residual_to_normalized([value])
            for value in residual_grid
        ],
        dtype=np.float32,
    )
    worker_count = min(args.workers, episode_count)
    shards = [
        shard.astype(np.int64).tolist()
        for shard in np.array_split(np.arange(episode_count), worker_count)
        if len(shard)
    ]
    records = []
    audit_parts = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                collect_shard,
                config_path=str(args.config.resolve()),
                source_path=str(args.train_source.resolve()),
                block_path=str(args.train_block.resolve()),
                episode_ids=shard,
                checkpoint_blocks=checkpoint_blocks.tolist(),
                normalized_grid=normalized_grid.tolist(),
                residual_grid=residual_grid.tolist(),
            )
            for shard in shards
        ]
        for completed_count, future in enumerate(as_completed(futures), start=1):
            shard_records, shard_audit = future.result()
            records.extend(shard_records)
            audit_parts.append(shard_audit)
            print(
                f"[INFO] completed shard {completed_count}/{len(futures)} "
                f"({len(records)}/{episode_count} states)"
            )

    common_manifest = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "paired_advantage_profile": PAIRED_ADVANTAGE_PROFILE,
        "contract": str(
            (ROOT / "docs" / "V10_PAIRED_BLOCK_ADVANTAGE_DATA_CONTRACT.md").resolve()
        ),
        "micro_discount_gamma": config.reward_discount_gamma,
        "candidate_action_outer_steps": CANDIDATE_BLOCK_STEPS,
        "candidate_action_seconds": CANDIDATE_BLOCK_STEPS * config.outer_dt,
    }
    train_dataset = records_to_dataset(
        records,
        normalized_grid=normalized_grid,
        residual_grid=residual_grid,
        manifest={
            **common_manifest,
            "split": "train",
            "checkpoint_seed": TRAIN_CHECKPOINT_SEED,
            "source_hashes": {
                str(args.config.resolve()): sha256(args.config),
                str(args.train_source.resolve()): sha256(args.train_source),
                str(args.train_block.resolve()): sha256(args.train_block),
                str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
            },
        },
    )
    validation_report = json.loads(
        args.validation_report.read_text(encoding="utf-8")
    )
    validation_dataset = records_to_dataset(
        validation_records(
            report=validation_report,
            block_arrays=validation_block.dataset.arrays,
            residual_grid=residual_grid,
        ),
        normalized_grid=normalized_grid,
        residual_grid=residual_grid,
        manifest={
            **common_manifest,
            "split": "validation",
            "source_hashes": {
                str(args.config.resolve()): sha256(args.config),
                str(args.validation_block.resolve()): sha256(args.validation_block),
                str(args.validation_report.resolve()): sha256(
                    args.validation_report
                ),
                str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
            },
        },
    )
    train_validation = train_dataset.validate()
    validation_validation = validation_dataset.validate()
    aggregate_audit = {
        "maximum_source_observation_absolute_error": max(
            part["maximum_source_observation_absolute_error"]
            for part in audit_parts
        ),
        "maximum_block_observation_absolute_error": max(
            part["maximum_block_observation_absolute_error"]
            for part in audit_parts
        ),
        "maximum_paired_initial_observation_absolute_error": max(
            part["maximum_paired_initial_observation_absolute_error"]
            for part in audit_parts
        ),
        "block_source_start_index_mismatch_count": sum(
            part["block_source_start_index_mismatch_count"]
            for part in audit_parts
        ),
        "gaze_source_mismatch_count": sum(
            part["gaze_source_mismatch_count"] for part in audit_parts
        ),
        "gaze_start_mismatch_count": sum(
            part["gaze_start_mismatch_count"] for part in audit_parts
        ),
        "numerical_failure_count": sum(
            part["numerical_failure_count"] for part in audit_parts
        ),
        "robot_force_limit_count": sum(
            part["robot_force_limit_count"] for part in audit_parts
        ),
        "early_end_count": sum(part["early_end_count"] for part in audit_parts),
        "simulator_steps": sum(part["simulator_steps"] for part in audit_parts),
        "worker_count": worker_count,
    }
    train_gaze = set(train_validation["gaze_trials_used"])
    validation_gaze = set(validation_validation["gaze_trials_used"])
    train_empirical = train_validation["empirical_summary"]
    validation_empirical = validation_validation["empirical_summary"]
    gates = {
        "all_384_training_states_collected": train_dataset.state_count == 384,
        "all_192_validation_states_projected": (
            validation_dataset.state_count == 192
        ),
        "all_states_have_seven_actions": (
            train_validation["action_count"] == 7
            and validation_validation["action_count"] == 7
        ),
        "checkpoint_reconstruction_within_tolerance": (
            aggregate_audit["maximum_source_observation_absolute_error"] <= 1e-6
            and aggregate_audit["maximum_block_observation_absolute_error"] <= 1e-6
        ),
        "paired_initial_observations_exact": (
            aggregate_audit[
                "maximum_paired_initial_observation_absolute_error"
            ]
            == 0.0
        ),
        "source_indices_and_gaze_provenance_exact": (
            aggregate_audit["block_source_start_index_mismatch_count"] == 0
            and aggregate_audit["gaze_source_mismatch_count"] == 0
            and aggregate_audit["gaze_start_mismatch_count"] == 0
        ),
        "centered_targets_exact": (
            train_validation["maximum_centering_error"] == 0.0
            and validation_validation["maximum_centering_error"] == 0.0
        ),
        "all_four_joint_states_present": (
            len(train_validation["joint_state_counts"]) == 4
            and len(validation_validation["joint_state_counts"]) == 4
        ),
        "train_validation_gaze_sources_disjoint": not bool(
            train_gaze & validation_gaze
        ),
        "individualized_oracle_not_below_best_shared": (
            train_empirical["weighted_mean_oracle_gain_over_shared"] >= 0.0
            and validation_empirical["weighted_mean_oracle_gain_over_shared"]
            >= 0.0
        ),
        "individualized_oracle_has_positive_value": (
            train_empirical["weighted_mean_oracle_gain_over_shared"] > 0.0
            and validation_empirical["weighted_mean_oracle_gain_over_shared"]
            > 0.0
        ),
        "no_numerical_failure_or_early_end": (
            aggregate_audit["numerical_failure_count"] == 0
            and aggregate_audit["early_end_count"] == 0
        ),
        "no_robot_force_limit": (
            aggregate_audit["robot_force_limit_count"] == 0
        ),
        "zero_learner_updates": True,
    }
    if not all(gates.values()):
        report = {
            "project": "V10",
            "timestamp": datetime.now().astimezone().isoformat(),
            "scope": "paired_block_advantage_data_pretraining_audit",
            "aggregate_audit": aggregate_audit,
            "train_validation": train_validation,
            "validation_validation": validation_validation,
            "gates": gates,
            "all_gates_passed": False,
            "decision": "stop before saving paired data and Critic fitting",
        }
        args.audit_output.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2))
        raise SystemExit(2)

    train_artifacts = train_dataset.save(args.train_output)
    validation_artifacts = validation_dataset.save(args.validation_output)
    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "paired_block_advantage_data_audit",
        "contract": str(
            (ROOT / "docs" / "V10_PAIRED_BLOCK_ADVANTAGE_DATA_CONTRACT.md").resolve()
        ),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "paired_advantage_profile": PAIRED_ADVANTAGE_PROFILE,
        "checkpoint_seed": TRAIN_CHECKPOINT_SEED,
        "checkpoint_range_seconds": [4.0, 20.5],
        "train_artifacts": train_artifacts,
        "validation_artifacts": validation_artifacts,
        "aggregate_audit": aggregate_audit,
        "train_validation": train_validation,
        "validation_validation": validation_validation,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "online_sac_steps": 0,
        "gates": gates,
        "all_gates_passed": True,
        "decision": "authorize centered action-advantage Critic seed 4701",
    }
    args.audit_output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.audit_output),
                "simulator_steps": aggregate_audit["simulator_steps"],
                "train_empirical": train_empirical,
                "validation_empirical": validation_empirical,
                "gates": gates,
                "all_gates_passed": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
