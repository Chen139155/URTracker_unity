"""Rebuild matched branches by session and fit one same-state action ranker."""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.train_matched_patient_task_critic_v10 import (  # noqa: E402
    ACTION_RUN_BLOCKS,
    CANDIDATE_RUN_INDEX,
    RESPONSE_BLOCKS,
    _normalized_action_grid,
    _run_stable_action,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.patient_context_sequence import (  # noqa: E402
    CALIBRATION_RESIDUALS,
    cyclic_residual_schedule,
)
from v10_candidates.patient_phenotypes import (  # noqa: E402
    JointCapacityPhenotype,
    build_joint_capacity_phenotypes,
)
from v10_candidates.patient_task_critic import (  # noqa: E402
    SequentialTwinTaskCritic,
    action_selection_summary,
    branch_action_schedule,
    pairwise_action_ranking_loss,
    trainable_parameter_count,
)
from v10_env.behavior import BehaviorProfile  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_policy.complete_session import decision_repeat_steps  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"
CONTRACT_PATH = ROOT / "docs" / "V10_SESSION_SPLIT_SAME_STATE_RANKING_CONTRACT.md"
PHENOTYPE_PATH = ROOT / "src" / "v10_candidates" / "patient_phenotypes.py"
MODEL_SOURCE_PATH = ROOT / "src" / "v10_candidates" / "patient_task_critic.py"
LEGACY_COLLECTOR_PATH = ROOT / "scripts" / "train_matched_patient_task_critic_v10.py"
DATA_REPORT_PATH = ROOT / "reports" / "E1_SESSION_SPLIT_MATCHED_BRANCH_DATA_AUDIT.json"
TRAIN_PATH = ROOT / "reports" / "E1_SESSION_SPLIT_MATCHED_BRANCH_TRAIN_DATASET.npz"
VALIDATION_PATH = ROOT / "reports" / "E1_SESSION_SPLIT_MATCHED_BRANCH_VALIDATION_DATASET.npz"
REPORT_PATH = ROOT / "reports" / "E1_SESSION_SPLIT_SAME_STATE_RANKING_SEED5701.json"
MODEL_PATH = REPORT_PATH.with_suffix(".ranker_model.pt")

TRAIN_PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
VALIDATION_PHASES = (
    math.pi / 4.0,
    3.0 * math.pi / 4.0,
    5.0 * math.pi / 4.0,
    7.0 * math.pi / 4.0,
)
TRAIN_PERIODS = (8.0, 11.0)
VALIDATION_PERIODS = (9.5, 12.0)
SPLIT_SEED_BASE = {"train": 2026081200, "validation": 2026081300}
GAZE_SOURCE_POOLS = {"train": frozenset(range(48)), "validation": frozenset(range(48, 56))}
MODEL_SEED = 5701
TRAINING_UPDATES = 600
STATE_BATCH_SIZE = 32
LEARNING_RATE = 1.0e-3


@dataclass(frozen=True)
class CollectedSplit:
    name: str
    arrays: dict[str, np.ndarray]
    audit: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _conditions(split_name: str) -> list[tuple[float, float]]:
    if split_name == "train":
        phases, periods = TRAIN_PHASES, TRAIN_PERIODS
    elif split_name == "validation":
        phases, periods = VALIDATION_PHASES, VALIDATION_PERIODS
    else:
        raise ValueError(f"unknown split: {split_name}")
    return [(period, phase) for period in periods for phase in phases]


def _reset_in_gaze_pool(
    env: V10AssistEnv,
    *,
    seed: int,
    options: dict[str, Any],
    allowed_sources: frozenset[int],
) -> int:
    selected_seed = int(seed)
    for _ in range(10_000):
        env.reset(seed=selected_seed, options=options)
        if int(env.gaze.source_sequence_index) in allowed_sources:
            return selected_seed
        selected_seed += 1_000_003
    raise RuntimeError("could not select a gaze sequence from the declared split pool")


def _collect_split(split_name: str) -> CollectedSplit:
    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    repeat_steps = decision_repeat_steps(base)
    macro_gamma = base.reward_discount_gamma**repeat_steps
    action_grid = _normalized_action_grid(base)
    phenotypes = tuple(build_joint_capacity_phenotypes())
    allowed_sources = GAZE_SOURCE_POOLS[split_name]

    histories: list[np.ndarray] = []
    returns: list[np.ndarray] = []
    responses: list[np.ndarray] = []
    trajectories: list[np.ndarray] = []
    trajectory_actions: list[np.ndarray] = []
    trajectory_rewards: list[np.ndarray] = []
    trajectory_terminated: list[np.ndarray] = []
    trajectory_truncated: list[np.ndarray] = []
    phenotype_names: list[str] = []
    root_indices: list[int] = []
    periods: list[float] = []
    phases: list[float] = []
    seeds: list[int] = []
    gaze_sources: list[int] = []
    gaze_starts: list[int] = []
    continuation_schedules: list[np.ndarray] = []

    max_initial_error = 0.0
    max_candidate_action_error = 0.0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    early_end_count = 0
    missing_final_truncation_count = 0
    simulator_steps = 0

    for root_index, (period, phase) in enumerate(_conditions(split_name)):
        requested_seed = SPLIT_SEED_BASE[split_name] + root_index
        original_schedule = cyclic_residual_schedule(root_index)
        for phenotype in phenotypes:
            env = V10AssistEnv(phenotype.apply(base), seed=requested_seed)
            selected_seed = _reset_in_gaze_pool(
                env,
                seed=requested_seed,
                options={
                    "ability": 1.0,
                    "behavior_profile": BehaviorProfile.STABLE_HIGH.value,
                    "trajectory_period_seconds": period,
                    "initial_phase_rad": phase,
                },
                allowed_sources=allowed_sources,
            )
            history: np.ndarray | None = None
            prehistory_ok = True
            try:
                for run_index, residual in enumerate(original_schedule[:CANDIDATE_RUN_INDEX]):
                    run = _run_stable_action(env, residual, repeat_steps=repeat_steps)
                    simulator_steps += len(run.block_observations) * repeat_steps
                    prehistory_ok = prehistory_ok and run.all_finite and not run.robot_force_limited
                    if np.any(run.terminated) or np.any(run.truncated):
                        prehistory_ok = False
                        break
                    if run_index == CANDIDATE_RUN_INDEX - 1:
                        history = run.block_observations[-RESPONSE_BLOCKS:].copy()
                if history is None or not prehistory_ok:
                    raise RuntimeError("matched branch prehistory did not reach its checkpoint")

                checkpoint_observation = history[-1].copy()
                state_returns: list[float] = []
                state_responses: list[np.ndarray] = []
                state_trajectories: list[np.ndarray] = []
                state_actions: list[np.ndarray] = []
                state_rewards: list[np.ndarray] = []
                state_terminated: list[np.ndarray] = []
                state_truncated: list[np.ndarray] = []
                branch_initials: list[np.ndarray] = []

                for candidate in CALIBRATION_RESIDUALS:
                    branch = copy.deepcopy(env)
                    schedule = branch_action_schedule(
                        original_schedule,
                        candidate,
                        candidate_index=CANDIDATE_RUN_INDEX,
                    )
                    branch_runs = schedule[CANDIDATE_RUN_INDEX:]
                    branch_observations = [checkpoint_observation.copy()]
                    branch_actions: list[np.ndarray] = []
                    branch_rewards: list[float] = []
                    branch_terminated: list[bool] = []
                    branch_truncated: list[bool] = []
                    response_target: np.ndarray | None = None
                    try:
                        for relative_run, residual in enumerate(branch_runs):
                            run = _run_stable_action(branch, residual, repeat_steps=repeat_steps)
                            simulator_steps += len(run.block_observations) * repeat_steps
                            numerical_failure_count += int(not run.all_finite)
                            robot_force_limit_count += int(run.robot_force_limited)
                            if relative_run == 0:
                                response_target = run.response_target.copy()
                                max_candidate_action_error = max(
                                    max_candidate_action_error,
                                    run.max_final_action_error,
                                )
                            normalized = branch.action_contract.residual_to_normalized(
                                [residual]
                            ).astype(np.float32)
                            branch_observations.extend(run.block_observations)
                            branch_actions.extend(
                                normalized.copy() for _ in range(len(run.block_observations))
                            )
                            branch_rewards.extend(run.block_rewards.tolist())
                            branch_terminated.extend(run.terminated.tolist())
                            branch_truncated.extend(run.truncated.tolist())
                            ended = bool(np.any(run.terminated) or np.any(run.truncated))
                            expected_end = relative_run == len(branch_runs) - 1
                            early_end_count += int(ended and not expected_end)
                            if ended:
                                break
                        complete_length = ACTION_RUN_BLOCKS * len(branch_runs)
                        missing_final_truncation_count += int(
                            len(branch_observations) != complete_length + 1
                            or not branch_truncated
                            or not branch_truncated[-1]
                            or any(branch_terminated)
                        )
                        if response_target is None:
                            raise RuntimeError("candidate response target was not collected")
                        branch_return = 0.0
                        discount = 1.0
                        for reward in branch_rewards:
                            branch_return += discount * reward
                            discount *= macro_gamma
                        branch_initials.append(branch_observations[0])
                        state_returns.append(branch_return)
                        state_responses.append(response_target)
                        state_trajectories.append(np.asarray(branch_observations, dtype=np.float32))
                        state_actions.append(np.asarray(branch_actions, dtype=np.float32))
                        state_rewards.append(np.asarray(branch_rewards, dtype=np.float32))
                        state_terminated.append(np.asarray(branch_terminated, dtype=bool))
                        state_truncated.append(np.asarray(branch_truncated, dtype=bool))
                    finally:
                        branch.close()

                for initial in branch_initials[1:]:
                    max_initial_error = max(
                        max_initial_error,
                        float(np.max(np.abs(initial - branch_initials[0]))),
                    )
                histories.append(history)
                returns.append(np.asarray(state_returns, dtype=np.float64))
                responses.append(np.asarray(state_responses, dtype=np.float64))
                trajectories.append(np.asarray(state_trajectories, dtype=np.float32))
                trajectory_actions.append(np.asarray(state_actions, dtype=np.float32))
                trajectory_rewards.append(np.asarray(state_rewards, dtype=np.float32))
                trajectory_terminated.append(np.asarray(state_terminated, dtype=bool))
                trajectory_truncated.append(np.asarray(state_truncated, dtype=bool))
                phenotype_names.append(phenotype.name)
                root_indices.append(root_index)
                periods.append(period)
                phases.append(phase)
                seeds.append(selected_seed)
                gaze_sources.append(int(env.gaze.source_sequence_index))
                gaze_starts.append(int(env.gaze.source_start_index))
                continuation_schedules.append(
                    np.asarray(original_schedule[CANDIDATE_RUN_INDEX + 1 :], dtype=np.float32)
                )
            finally:
                env.close()

    empirical_returns = np.asarray(returns, dtype=np.float64)
    centered_returns = empirical_returns - np.mean(empirical_returns, axis=1, keepdims=True)
    residual_grid = np.asarray(CALIBRATION_RESIDUALS, dtype=np.float32)
    arrays = {
        "histories": np.asarray(histories, dtype=np.float32),
        "normalized_action_grid": action_grid,
        "residual_action_grid": residual_grid,
        "empirical_returns": empirical_returns,
        "centered_returns": centered_returns,
        "response_targets": np.asarray(responses, dtype=np.float32),
        "branch_observations": np.asarray(trajectories, dtype=np.float32),
        "branch_actions": np.asarray(trajectory_actions, dtype=np.float32),
        "branch_block_rewards": np.asarray(trajectory_rewards, dtype=np.float32),
        "branch_terminated": np.asarray(trajectory_terminated, dtype=bool),
        "branch_truncated": np.asarray(trajectory_truncated, dtype=bool),
        "phenotype_names": np.asarray(phenotype_names),
        "root_indices": np.asarray(root_indices, dtype=np.int64),
        "period_seconds": np.asarray(periods, dtype=np.float32),
        "phase_rad": np.asarray(phases, dtype=np.float32),
        "root_seeds": np.asarray(seeds, dtype=np.int64),
        "gaze_source_sequence_indices": np.asarray(gaze_sources, dtype=np.int64),
        "gaze_source_start_indices": np.asarray(gaze_starts, dtype=np.int64),
        "continuation_residual_schedules": np.asarray(continuation_schedules, dtype=np.float32),
    }

    expected_states = len(phenotypes) * len(_conditions(split_name))
    branch_blocks = ACTION_RUN_BLOCKS * (10 - CANDIDATE_RUN_INDEX)
    continuation = arrays["branch_actions"][:, :, ACTION_RUN_BLOCKS:, :]
    continuation_error = float(np.max(np.abs(continuation - continuation[:, :1, :, :])))
    candidate_actions = arrays["branch_actions"][:, :, :ACTION_RUN_BLOCKS, :]
    candidate_error = float(
        np.max(np.abs(candidate_actions - action_grid[None, :, None, :]))
    )
    selection = action_selection_summary(
        empirical_returns,
        empirical_returns,
        residual_grid,
        arrays["phenotype_names"],
    ).summary
    realized_phenotypes = set(arrays["phenotype_names"].tolist())
    expected_phenotypes = {phenotype.name for phenotype in phenotypes}
    realized_gaze_sources = set(arrays["gaze_source_sequence_indices"].tolist())
    gates = {
        "all_nine_phenotypes_present": realized_phenotypes == expected_phenotypes,
        "every_phenotype_has_all_task_roots": all(
            int(np.sum(arrays["phenotype_names"] == phenotype.name))
            == len(_conditions(split_name))
            for phenotype in phenotypes
        ),
        "expected_state_count": len(histories) == expected_states,
        "seven_actions_per_state": empirical_returns.shape == (expected_states, 7),
        "complete_branch_block_shape": arrays["branch_actions"].shape
        == (expected_states, 7, branch_blocks, 1),
        "all_numeric_arrays_finite": all(
            np.all(np.isfinite(values))
            for name, values in arrays.items()
            if values.dtype.kind in "fiu" and name not in {"branch_terminated", "branch_truncated"}
        ),
        "paired_initial_observations_exact": max_initial_error == 0.0,
        "candidate_action_grid_exact": candidate_error <= 1.0e-7,
        "continuation_schedule_identical_across_actions": continuation_error <= 1.0e-7,
        "candidate_actions_reached": max_candidate_action_error <= 1.0e-6,
        "gaze_sources_inside_declared_pool": realized_gaze_sources <= allowed_sources,
        "no_numerical_failure": numerical_failure_count == 0,
        "no_robot_force_limit": robot_force_limit_count == 0,
        "no_early_end": early_end_count == 0,
        "every_branch_reaches_time_limit": missing_final_truncation_count == 0,
        "centered_return_rows_sum_to_zero": float(
            np.max(np.abs(np.sum(centered_returns, axis=1)))
        )
        <= 1.0e-10,
        "individualized_action_value_present": selection["oracle_mean_gain_over_shared"] > 0.0,
        "more_than_one_empirical_optimal_action": selection["oracle_unique_action_count"] > 1,
    }
    audit = {
        "split": split_name,
        "state_count": len(histories),
        "branch_count": len(histories) * 7,
        "phenotypes": sorted(realized_phenotypes),
        "task_conditions": [
            {"period_seconds": period, "phase_rad": phase}
            for period, phase in _conditions(split_name)
        ],
        "declared_gaze_source_pool": sorted(allowed_sources),
        "realized_gaze_sources": sorted(realized_gaze_sources),
        "simulator_steps": simulator_steps,
        "maximum_paired_initial_observation_error": max_initial_error,
        "maximum_candidate_action_error": max_candidate_action_error,
        "maximum_candidate_grid_error": candidate_error,
        "maximum_continuation_mismatch": continuation_error,
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
        "early_end_count": early_end_count,
        "missing_final_truncation_count": missing_final_truncation_count,
        "exhaustive_best_action_result": selection,
        "gates": gates,
        "passed": all(gates.values()),
    }
    return CollectedSplit(name=split_name, arrays=arrays, audit=audit)


def _collect_worker(split_name: str) -> CollectedSplit:
    print(f"[COLLECT] {split_name} started", flush=True)
    result = _collect_split(split_name)
    print(
        f"[COLLECT] {split_name} finished: states={result.audit['state_count']} "
        f"passed={result.audit['passed']}",
        flush=True,
    )
    return result


def _save_dataset(data: CollectedSplit, path: Path, base: V10EnvConfig) -> dict[str, str]:
    manifest_path = path.with_suffix(".manifest.json")
    if path.exists() or manifest_path.exists():
        raise FileExistsError(f"dataset artifact already exists: {path}")
    np.savez_compressed(path, **data.arrays)
    manifest = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "profile": "session_split_matched_same_state_seven_action_full_continuation",
        "split": data.name,
        "dataset_path": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "audit": data.audit,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return {
        "dataset": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
    }


def _standardize(
    train_history: np.ndarray,
    validation_history: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(train_history.reshape(-1, train_history.shape[-1]), axis=0)
    std = np.std(train_history.reshape(-1, train_history.shape[-1]), axis=0)
    std = np.where(std > 1.0e-6, std, 1.0)
    return (
        ((train_history - mean) / std).astype(np.float32),
        ((validation_history - mean) / std).astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def _scores(
    model: SequentialTwinTaskCritic,
    histories: np.ndarray,
    actions: np.ndarray,
) -> np.ndarray:
    state_count = len(histories)
    repeated_history = np.repeat(histories, len(actions), axis=0)
    tiled_actions = np.tile(actions, (state_count, 1))
    model.eval()
    with torch.no_grad():
        first, second = model(
            torch.as_tensor(repeated_history, dtype=torch.float32),
            torch.as_tensor(tiled_actions, dtype=torch.float32),
        )
    return torch.minimum(first, second).cpu().numpy().reshape(state_count, 7)


def _pair_accuracy(returns: np.ndarray, scores: np.ndarray) -> float:
    correct = 0
    count = 0
    for measured_row, score_row in zip(returns, scores, strict=True):
        for left in range(7):
            for right in range(left + 1, 7):
                measured_difference = float(measured_row[left] - measured_row[right])
                if measured_difference == 0.0:
                    continue
                score_difference = float(score_row[left] - score_row[right])
                correct += int(np.sign(score_difference) == np.sign(measured_difference))
                count += 1
    return float(correct / count)


def _evaluate(data: CollectedSplit, scores: np.ndarray) -> dict[str, Any]:
    returns = data.arrays["empirical_returns"].astype(np.float64)
    selection = action_selection_summary(
        returns,
        scores,
        data.arrays["residual_action_grid"],
        data.arrays["phenotype_names"],
    ).summary
    best_fixed_index = int(selection["best_shared_index"])
    uniform_random = np.mean(returns, axis=1)
    fixed = returns[:, best_fixed_index]
    selected_indices = np.argmax(scores, axis=1)
    selected = returns[np.arange(len(returns)), selected_indices]
    return {
        "pair_order_accuracy": _pair_accuracy(returns, scores),
        "selection": selection,
        "uniform_random_mean_gain_over_best_fixed": float(np.mean(uniform_random - fixed)),
        "selected_mean_gain_over_uniform_random": float(np.mean(selected - uniform_random)),
    }


def _train_ranker(
    train: CollectedSplit,
    validation: CollectedSplit,
) -> tuple[dict[str, Any], dict[str, Any]]:
    train_history, validation_history, feature_mean, feature_std = _standardize(
        train.arrays["histories"].astype(np.float64),
        validation.arrays["histories"].astype(np.float64),
    )
    action_grid = train.arrays["normalized_action_grid"].astype(np.float32)
    train_returns = train.arrays["empirical_returns"].astype(np.float32)

    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = SequentialTwinTaskCritic(train_history.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(MODEL_SEED)
    losses: list[float] = []
    maximum_gradient_norm = 0.0
    for _ in range(TRAINING_UPDATES):
        indices = rng.integers(0, len(train_history), size=STATE_BATCH_SIZE)
        histories = np.repeat(train_history[indices], 7, axis=0)
        actions = np.tile(action_grid, (STATE_BATCH_SIZE, 1))
        measured = torch.as_tensor(train_returns[indices], dtype=torch.float32)
        first, second = model(
            torch.as_tensor(histories, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.float32),
        )
        first = first.reshape(STATE_BATCH_SIZE, 7)
        second = second.reshape(STATE_BATCH_SIZE, 7)
        loss = 0.5 * (
            pairwise_action_ranking_loss(first, measured)
            + pairwise_action_ranking_loss(second, measured)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not np.isfinite(gradient_norm) or not bool(torch.isfinite(loss)):
            break
        optimizer.step()
        maximum_gradient_norm = max(maximum_gradient_norm, gradient_norm)
        losses.append(float(loss.detach()))

    training = _evaluate(train, _scores(model, train_history, action_grid))
    validation_metrics = _evaluate(
        validation,
        _scores(model, validation_history, action_grid),
    )
    selected = validation_metrics["selection"]
    validation_checks = {
        "selected_mean_gain_over_best_fixed_positive": selected[
            "mean_gain_over_best_shared"
        ]
        > 0.0,
        "selected_median_gain_over_best_fixed_nonnegative": selected[
            "median_gain_over_best_shared"
        ]
        >= 0.0,
        "mean_within_state_rank_correlation_positive": selected[
            "mean_within_state_spearman"
        ]
        > 0.0,
        "selected_return_better_than_uniform_random": validation_metrics[
            "selected_mean_gain_over_uniform_random"
        ]
        > 0.0,
        "unsupported_boundary_not_above_empirical_requirement": selected[
            "unsupported_boundary_fraction"
        ]
        <= selected["oracle_boundary_required_fraction"],
    }
    passed = len(losses) == TRAINING_UPDATES and all(validation_checks.values())
    checkpoint = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "model_state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "residual_action_grid": train.arrays["residual_action_grid"],
        "normalized_action_grid": action_grid,
        "validated": passed,
    }
    torch.save(checkpoint, MODEL_PATH)
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "session-split same-state seven-action pairwise ranking",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "seed": MODEL_SEED,
        "training_updates": len(losses),
        "training_state_count": int(len(train_history)),
        "validation_state_count": int(len(validation_history)),
        "historical_final_test_accessed": False,
        "trainable_parameters": trainable_parameter_count(model),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "maximum_preclip_gradient_norm": maximum_gradient_norm,
        "training": training,
        "validation": validation_metrics,
        "validation_checks": validation_checks,
        "validated": passed,
        "actor_training_started": False,
        "sac_training_started": False,
        "ranker_model": str(MODEL_PATH.resolve()),
        "ranker_model_sha256": _sha256(MODEL_PATH),
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(CONTRACT_PATH.resolve()): _sha256(CONTRACT_PATH),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(TRAIN_PATH.resolve()): _sha256(TRAIN_PATH),
            str(VALIDATION_PATH.resolve()): _sha256(VALIDATION_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
        "decision": (
            "ranking learned; stop before separately approved Actor initialization"
            if passed
            else "ranking not learned; stop before Actor or SAC"
        ),
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report, validation_checks


def main() -> None:
    paths = [
        DATA_REPORT_PATH,
        TRAIN_PATH,
        TRAIN_PATH.with_suffix(".manifest.json"),
        VALIDATION_PATH,
        VALIDATION_PATH.with_suffix(".manifest.json"),
        REPORT_PATH,
        MODEL_PATH,
    ]
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"artifact already exists: {existing}")

    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    datasets: dict[str, CollectedSplit] = {}
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(_collect_worker, split_name): split_name
            for split_name in ("train", "validation")
        }
        for future in as_completed(futures):
            split_name = futures[future]
            datasets[split_name] = future.result()

    train_sources = set(
        datasets["train"].arrays["gaze_source_sequence_indices"].tolist()
    )
    validation_sources = set(
        datasets["validation"].arrays["gaze_source_sequence_indices"].tolist()
    )
    cross_split_gates = {
        "phenotype_sets_equal": set(datasets["train"].audit["phenotypes"])
        == set(datasets["validation"].audit["phenotypes"]),
        "root_seed_sets_disjoint": set(datasets["train"].arrays["root_seeds"].tolist()).isdisjoint(
            set(datasets["validation"].arrays["root_seeds"].tolist())
        ),
        "task_condition_sets_disjoint": set(
            zip(
                datasets["train"].arrays["period_seconds"].tolist(),
                datasets["train"].arrays["phase_rad"].tolist(),
                strict=True,
            )
        ).isdisjoint(
            set(
                zip(
                    datasets["validation"].arrays["period_seconds"].tolist(),
                    datasets["validation"].arrays["phase_rad"].tolist(),
                    strict=True,
                )
            )
        ),
        "gaze_source_sets_disjoint": train_sources.isdisjoint(validation_sources),
        "historical_final_test_not_loaded": True,
    }
    artifacts = {
        "train": _save_dataset(datasets["train"], TRAIN_PATH, base),
        "validation": _save_dataset(datasets["validation"], VALIDATION_PATH, base),
    }
    all_data_gates_passed = (
        all(data.audit["passed"] for data in datasets.values())
        and all(cross_split_gates.values())
    )
    data_report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "session_split_matched_same_history_seven_action_full_continuation_data",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "candidate_run_index": CANDIDATE_RUN_INDEX,
        "candidate_run_seconds": ACTION_RUN_BLOCKS * 0.5,
        "complete_episode_seconds": base.episode_seconds,
        "splits": {name: data.audit for name, data in datasets.items()},
        "cross_split_gates": cross_split_gates,
        "artifacts": artifacts,
        "optimizer_steps": {"critic": 0, "actor": 0, "sac": 0},
        "all_data_gates_passed": all_data_gates_passed,
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(CONTRACT_PATH.resolve()): _sha256(CONTRACT_PATH),
            str(PHENOTYPE_PATH.resolve()): _sha256(PHENOTYPE_PATH),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(LEGACY_COLLECTOR_PATH.resolve()): _sha256(LEGACY_COLLECTOR_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    DATA_REPORT_PATH.write_text(
        json.dumps(data_report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "data_report": str(DATA_REPORT_PATH),
                "states": {name: data.audit["state_count"] for name, data in datasets.items()},
                "cross_split_gates": cross_split_gates,
                "all_data_gates_passed": all_data_gates_passed,
            },
            indent=2,
        )
    )
    if not all_data_gates_passed:
        raise SystemExit(2)

    report, validation_checks = _train_ranker(
        datasets["train"],
        datasets["validation"],
    )
    print(
        json.dumps(
            {
                "report": str(REPORT_PATH),
                "training_selection": report["training"]["selection"],
                "validation_selection": report["validation"]["selection"],
                "validation_checks": validation_checks,
                "validated": report["validated"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["validated"] else 2)


if __name__ == "__main__":
    main()
