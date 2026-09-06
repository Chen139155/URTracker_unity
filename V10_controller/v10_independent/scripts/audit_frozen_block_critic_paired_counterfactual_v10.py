"""Audit frozen block Critics with same-state 0.5 s held-action branches."""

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
from stable_baselines3 import SAC


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit_frozen_critic_paired_counterfactual_v10 import (
    q_values,
    reconstruct_checkpoint,
    sha256,
    summarize,
)
from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_policy.block_replay import BLOCK_REPLAY_PROFILE
from v10_policy.frozen_replay import load_frozen_behavior_replay
from v10_policy.replay_testbench import (
    JOINT_STATE_NAMES,
    ReplayScenario,
    enumerate_replay_scenarios,
)


CHECKPOINT_SEED = 20260804
CHECKPOINT_START_SECONDS = 4.0
CHECKPOINT_STOP_SECONDS = 20.5
CANDIDATE_BLOCK_STEPS = 25


def run_branches(
    *,
    config: V10EnvConfig,
    source_arrays: dict[str, np.ndarray],
    block_arrays: dict[str, np.ndarray],
    scenarios: dict[int, ReplayScenario],
    checkpoint_blocks: np.ndarray,
    models: dict[int, SAC],
    normalized_grid: np.ndarray,
    residual_grid: np.ndarray,
    episode_ids: np.ndarray | None = None,
    emit_progress: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    maximum_paired_observation_error = 0.0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    early_end_count = 0
    simulator_steps = 0
    selected_episode_ids = (
        np.arange(len(checkpoint_blocks), dtype=np.int64)
        if episode_ids is None
        else np.asarray(episode_ids, dtype=np.int64)
    )
    for batch_index, episode_id_value in enumerate(selected_episode_ids):
        episode_id = int(episode_id_value)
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
        empirical_returns: list[float] = []
        branch_initials: list[np.ndarray] = []
        for candidate in normalized_grid:
            branch = copy.deepcopy(env)
            branch_observation = observation.copy()
            branch_initials.append(branch_observation.copy())
            discounted_return = 0.0
            discount = 1.0
            candidate_stop = checkpoint_step + CANDIDATE_BLOCK_STEPS
            for local_step in range(checkpoint_step, len(source_indices)):
                command = candidate if local_step < candidate_stop else commands[local_step]
                (
                    branch_observation,
                    reward,
                    terminated,
                    truncated,
                    branch_info,
                ) = branch.step(command)
                simulator_steps += 1
                discounted_return += discount * float(reward)
                discount *= config.reward_discount_gamma
                numerical_failure_count += int(bool(terminated))
                robot_force_limit_count += int(
                    bool(branch_info["robot_force_limited"])
                )
                if terminated or truncated:
                    if local_step != len(source_indices) - 1:
                        early_end_count += 1
                    break
            empirical_returns.append(discounted_return)
            branch.close()
        env.close()
        for candidate_initial in branch_initials[1:]:
            maximum_paired_observation_error = max(
                maximum_paired_observation_error,
                float(np.max(np.abs(branch_initials[0] - candidate_initial))),
            )

        empirical = np.asarray(empirical_returns, dtype=np.float64)
        critic_q = {
            seed: q_values(model, observation, normalized_grid)
            for seed, model in models.items()
        }
        selected_indices = {
            seed: int(np.argmax(values)) for seed, values in critic_q.items()
        }
        rows.append(
            {
                "episode_id": episode_id,
                "scenario_id": int(
                    block_arrays["scenario_ids"][block_transition]
                ),
                "checkpoint_block": checkpoint_block,
                "checkpoint_step": checkpoint_step,
                "checkpoint_time_seconds": checkpoint_step * config.outer_dt,
                "joint_state": JOINT_STATE_NAMES[
                    int(block_arrays["joint_state_codes"][block_transition])
                ],
                "sampling_weight": float(
                    block_arrays["sampling_weights"][block_transition]
                ),
                "empirical_returns": {
                    f"{residual:+.2f}": float(value)
                    for residual, value in zip(
                        residual_grid, empirical, strict=True
                    )
                },
                "empirical_best_index": int(np.argmax(empirical)),
                "empirical_best_delta_k": float(
                    residual_grid[int(np.argmax(empirical))]
                ),
                "critic_selected_index": selected_indices,
                "critic_selected_delta_k": {
                    seed: float(residual_grid[index])
                    for seed, index in selected_indices.items()
                },
                "critic_q_values": {
                    seed: values.tolist() for seed, values in critic_q.items()
                },
            }
        )
        if emit_progress and (batch_index + 1) % 24 == 0:
            print(
                f"[INFO] completed {batch_index + 1}/"
                f"{len(selected_episode_ids)} episodes"
            )
    return rows, {
        "maximum_paired_initial_observation_absolute_error": (
            maximum_paired_observation_error
        ),
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
        "early_end_count": early_end_count,
        "simulator_steps": simulator_steps,
    }


def build_scenarios(block_arrays: dict[str, np.ndarray]) -> dict[int, ReplayScenario]:
    return {
        scenario.scenario_id: scenario
        for scenario in enumerate_replay_scenarios(
            group_ids=tuple(
                int(value)
                for value in np.unique(block_arrays["episode_group_ids"])
            ),
            periods_seconds=tuple(
                float(value)
                for value in np.unique(
                    block_arrays["episode_trajectory_periods_seconds"]
                )
            ),
            seed_namespace=20260805,
        )
    }


def run_branch_shard(
    *,
    config_path: str,
    source_path: str,
    block_path: str,
    critic_report_paths: list[str],
    episode_ids: list[int],
    checkpoint_blocks: list[int],
    normalized_grid: list[list[float]],
    residual_grid: list[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = V10EnvConfig.from_yaml(Path(config_path))
    source = load_frozen_behavior_replay(
        Path(source_path), split="validation", config=config
    )
    block = load_frozen_behavior_replay(
        Path(block_path), split="validation", config=config
    )
    reports = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in critic_report_paths
    ]
    seeds = [int(report["seed"]) for report in reports]
    model_paths = [Path(report["critic_model"]) for report in reports]
    models = {
        seed: SAC.load(str(path), device="cpu")
        for seed, path in zip(seeds, model_paths, strict=True)
    }
    return run_branches(
        config=config,
        source_arrays=source.dataset.arrays,
        block_arrays=block.dataset.arrays,
        scenarios=build_scenarios(block.dataset.arrays),
        checkpoint_blocks=np.asarray(checkpoint_blocks, dtype=np.int64),
        models=models,
        normalized_grid=np.asarray(normalized_grid, dtype=np.float32),
        residual_grid=np.asarray(residual_grid, dtype=np.float64),
        episode_ids=np.asarray(episode_ids, dtype=np.int64),
        emit_progress=False,
    )


def reused_precheck(
    *,
    report_path: Path,
    config_path: Path,
    source_path: Path,
    source_arrays: dict[str, np.ndarray],
    block_arrays: dict[str, np.ndarray],
    checkpoint_blocks: np.ndarray,
) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_steps = checkpoint_blocks * CANDIDATE_BLOCK_STEPS
    recorded_steps = np.asarray(
        [int(row["checkpoint_step"]) for row in report["rows"]],
        dtype=np.int64,
    )
    source_hashes = report.get("source_hashes", {})
    source_hashes_match = (
        source_hashes.get(str(config_path.resolve())) == sha256(config_path)
        and source_hashes.get(str(source_path.resolve())) == sha256(source_path)
    )
    source_indices = []
    block_indices = []
    for episode_id, checkpoint_block in enumerate(checkpoint_blocks):
        source_episode = np.flatnonzero(source_arrays["episode_ids"] == episode_id)
        block_episode = np.flatnonzero(block_arrays["episode_ids"] == episode_id)
        source_indices.append(int(source_episode[int(checkpoint_block) * 25]))
        block_indices.append(int(block_episode[int(checkpoint_block)]))
    source_indices_array = np.asarray(source_indices, dtype=np.int64)
    block_indices_array = np.asarray(block_indices, dtype=np.int64)
    maximum_projection_observation_error = float(
        np.max(
            np.abs(
                source_arrays["observations"][source_indices_array]
                - block_arrays["observations"][block_indices_array]
            )
        )
    )
    block_source_index_mismatches = int(
        np.sum(
            block_arrays["block_source_start_indices"][block_indices_array]
            != source_indices_array
        )
    )
    prior = report["precheck"]
    return {
        "reused_report": str(report_path.resolve()),
        "reused_report_sha256": sha256(report_path),
        "source_hashes_match": source_hashes_match,
        "checkpoint_protocol_matches": bool(
            report.get("checkpoint_seed") == CHECKPOINT_SEED
            and report.get("checkpoint_range_seconds")
            == [CHECKPOINT_START_SECONDS, CHECKPOINT_STOP_SECONDS]
            and report.get("checkpoint_spacing_seconds") == 0.5
            and np.array_equal(recorded_steps, expected_steps)
        ),
        "maximum_source_reconstruction_observation_error": float(
            prior["maximum_compact_observation_absolute_error"]
        ),
        "gaze_source_mismatch_count": int(prior["gaze_source_mismatch_count"]),
        "gaze_start_mismatch_count": int(prior["gaze_start_mismatch_count"]),
        "maximum_projection_observation_error": (
            maximum_projection_observation_error
        ),
        "block_source_start_index_mismatch_count": block_source_index_mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--source-validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--block-validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_BLOCK_0P5S.npz"
        ),
    )
    parser.add_argument(
        "--critic-reports",
        type=Path,
        nargs=3,
        default=[
            ROOT / "reports" / f"E1_BLOCK_BEHAVIOR_CRITIC_EFFECT_SEED{seed}.json"
            for seed in (4701, 4702, 4703)
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_BLOCK_CRITIC_PAIRED_COUNTERFACTUAL_AUDIT.json"
        ),
    )
    parser.add_argument(
        "--reconstruction-report",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_FROZEN_CRITIC_PAIRED_COUNTERFACTUAL_EXACT_METADATA_AUDIT.json"
        ),
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"block paired audit already exists: {args.output}")
    if args.workers <= 0:
        raise ValueError("worker count must be positive")

    config = V10EnvConfig.from_yaml(args.config)
    source = load_frozen_behavior_replay(
        args.source_validation, split="validation", config=config
    )
    block = load_frozen_behavior_replay(
        args.block_validation, split="validation", config=config
    )
    source_arrays = source.dataset.arrays
    block_arrays = block.dataset.arrays
    episode_count = len(block_arrays["episode_episode_ids"])
    checkpoint_candidates = np.arange(
        int(round(CHECKPOINT_START_SECONDS / 0.5)),
        int(round(CHECKPOINT_STOP_SECONDS / 0.5)) + 1,
        dtype=np.int64,
    )
    checkpoint_blocks = np.random.default_rng(CHECKPOINT_SEED).choice(
        checkpoint_candidates, size=episode_count, replace=True
    )
    precheck = reused_precheck(
        report_path=args.reconstruction_report,
        config_path=args.config,
        source_path=args.source_validation,
        source_arrays=source_arrays,
        block_arrays=block_arrays,
        checkpoint_blocks=checkpoint_blocks,
    )
    precheck_passed = (
        precheck["source_hashes_match"]
        and precheck["checkpoint_protocol_matches"]
        and precheck["maximum_source_reconstruction_observation_error"] <= 1e-6
        and precheck["maximum_projection_observation_error"] == 0.0
        and precheck["block_source_start_index_mismatch_count"] == 0
        and precheck["gaze_source_mismatch_count"] == 0
        and precheck["gaze_start_mismatch_count"] == 0
    )
    if not precheck_passed:
        report = {
            "project": "V10",
            "scope": "frozen_block_critic_paired_counterfactual_precheck",
            "optimizer_steps": 0,
            "actor_updates": 0,
            "critic_updates": 0,
            "online_sac_steps": 0,
            "environment_steps": 0,
            "precheck": precheck,
            "all_gates_passed": False,
            "decision": "stop before paired branches and Actor fitting",
        }
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2))
        raise SystemExit(2)

    critic_reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.critic_reports
    ]
    if not all(
        report.get("all_gates_passed")
        and report.get("temporal_contract") == BLOCK_REPLAY_PROFILE
        for report in critic_reports
    ):
        raise ValueError("all Critic reports must be passing block-level artifacts")
    seeds = [int(report["seed"]) for report in critic_reports]
    model_paths = [Path(report["critic_model"]) for report in critic_reports]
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
    rows = []
    branch_parts = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                run_branch_shard,
                config_path=str(args.config.resolve()),
                source_path=str(args.source_validation.resolve()),
                block_path=str(args.block_validation.resolve()),
                critic_report_paths=[str(path.resolve()) for path in args.critic_reports],
                episode_ids=shard,
                checkpoint_blocks=checkpoint_blocks.tolist(),
                normalized_grid=normalized_grid.tolist(),
                residual_grid=residual_grid.tolist(),
            )
            for shard in shards
        ]
        for completed_count, future in enumerate(as_completed(futures), start=1):
            shard_rows, shard_audit = future.result()
            rows.extend(shard_rows)
            branch_parts.append(shard_audit)
            print(
                f"[INFO] completed shard {completed_count}/{len(futures)} "
                f"({len(rows)}/{episode_count} episodes)"
            )
    rows.sort(key=lambda row: int(row["episode_id"]))
    branch_audit = {
        "maximum_paired_initial_observation_absolute_error": max(
            part["maximum_paired_initial_observation_absolute_error"]
            for part in branch_parts
        ),
        "numerical_failure_count": sum(
            int(part["numerical_failure_count"]) for part in branch_parts
        ),
        "robot_force_limit_count": sum(
            int(part["robot_force_limit_count"]) for part in branch_parts
        ),
        "early_end_count": sum(
            int(part["early_end_count"]) for part in branch_parts
        ),
        "simulator_steps": sum(
            int(part["simulator_steps"]) for part in branch_parts
        ),
        "worker_count": worker_count,
    }
    outcome = summarize(rows, seeds=seeds, residual_grid=residual_grid)
    oracle_boundary = outcome["empirical_oracle_boundary_fraction"]
    critic_summaries = outcome["critics"]
    gates = {
        "all_checkpoints_reconstructed": precheck_passed,
        "paired_initial_observations_exact": (
            branch_audit["maximum_paired_initial_observation_absolute_error"]
            == 0.0
        ),
        "all_branch_returns_finite": all(
            np.isfinite(list(row["empirical_returns"].values())).all()
            for row in rows
        ),
        "no_branch_numerical_failure": (
            branch_audit["numerical_failure_count"] == 0
            and branch_audit["early_end_count"] == 0
        ),
        "no_branch_robot_force_limit": (
            branch_audit["robot_force_limit_count"] == 0
        ),
        "all_critics_mean_gain_over_shared_positive": all(
            summary["weighted_mean_gain_over_best_shared"] > 0.0
            for summary in critic_summaries.values()
        ),
        "all_critics_median_gain_over_shared_positive": all(
            summary["weighted_median_gain_over_best_shared"] > 0.0
            for summary in critic_summaries.values()
        ),
        "critics_do_not_add_boundary_selection": all(
            summary["selected_boundary_fraction"] <= oracle_boundary + 1e-12
            for summary in critic_summaries.values()
        ),
        "all_selected_boundaries_have_same_state_empirical_support": all(
            summary["unsupported_boundary_fraction"] == 0.0
            for summary in critic_summaries.values()
        ),
        "zero_optimizer_actor_critic_and_online_sac_updates": True,
    }
    environment_steps = int(branch_audit["simulator_steps"])
    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "frozen_block_critic_same_state_0p5s_counterfactual_audit",
        "contract": str(
            (
                ROOT
                / "docs"
                / "V10_FROZEN_BLOCK_CRITIC_PAIRED_COUNTERFACTUAL_CONTRACT.md"
            ).resolve()
        ),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "temporal_contract": BLOCK_REPLAY_PROFILE,
        "checkpoint_seed": CHECKPOINT_SEED,
        "checkpoint_range_seconds": [
            CHECKPOINT_START_SECONDS,
            CHECKPOINT_STOP_SECONDS,
        ],
        "checkpoint_spacing_seconds": 0.5,
        "candidate_action_duration_outer_steps": CANDIDATE_BLOCK_STEPS,
        "candidate_action_duration_seconds": (
            CANDIDATE_BLOCK_STEPS * config.outer_dt
        ),
        "continuation": "recorded block-command sequence to episode boundary",
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "online_sac_steps": 0,
        "environment_steps": environment_steps,
        "precheck": precheck,
        "branch_audit": branch_audit,
        "outcome": outcome,
        "rows": rows,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "decision": (
            "authorize separate Actor effect protocol"
            if all(gates.values())
            else "stop before Actor fitting; block Critic action argmax is not validated"
        ),
        "source_hashes": {
            str(args.config.resolve()): sha256(args.config),
            str(args.source_validation.resolve()): sha256(args.source_validation),
            str(args.block_validation.resolve()): sha256(args.block_validation),
            str(args.reconstruction_report.resolve()): sha256(
                args.reconstruction_report
            ),
            **{str(path.resolve()): sha256(path) for path in args.critic_reports},
            **{str(path.resolve()): sha256(path) for path in model_paths},
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
        },
    }
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "environment_steps": environment_steps,
                "outcome": outcome,
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
