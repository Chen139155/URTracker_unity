"""Collect matched full-continuation branches and conditionally train a Critic."""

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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.patient_context_sequence import (
    ACTION_RUN_BLOCKS,
    CALIBRATION_RESIDUALS,
    RESPONSE_BLOCKS,
    cyclic_residual_schedule,
)
from v10_candidates.patient_phenotypes import (
    PhenotypeSplit,
    build_joint_capacity_phenotypes,
)
from v10_candidates.patient_task_critic import (
    SequentialTwinTaskCritic,
    action_selection_summary,
    branch_action_schedule,
    center_action_returns,
    trainable_parameter_count,
)
from v10_env.behavior import BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.complete_session import decision_repeat_steps


CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"
MODEL_SOURCE_PATH = ROOT / "src" / "v10_candidates" / "patient_task_critic.py"
PHENOTYPE_PATH = ROOT / "src" / "v10_candidates" / "patient_phenotypes.py"
SCHEDULE_PATH = ROOT / "src" / "v10_candidates" / "patient_context_sequence.py"
DATA_REPORT_PATH = ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_BRANCH_DATA_AUDIT.json"
CRITIC_REPORT_PATH = ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_TWIN_CRITIC_SEED5701.json"
CRITIC_MODEL_PATH = ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_TWIN_CRITIC_SEED5701.critic_model.pt"
DATASET_PATHS = {
    split.value: ROOT / "reports" / f"E1_MATCHED_PATIENT_TASK_BRANCH_{split.value.upper()}_DATASET.npz"
    for split in PhenotypeSplit
}

TRAIN_PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
HOLDOUT_PHASES = (
    math.pi / 4.0,
    3.0 * math.pi / 4.0,
    5.0 * math.pi / 4.0,
    7.0 * math.pi / 4.0,
)
TRAIN_PERIODS = (8.0, 11.0)
HOLDOUT_PERIODS = (9.5, 12.0)
SPLIT_SEED_BASE = {
    PhenotypeSplit.TRAIN: 2026080900,
    PhenotypeSplit.VALIDATION: 2026081000,
    PhenotypeSplit.TEST: 2026081100,
}
CANDIDATE_RUN_INDEX = 4
MODEL_SEED = 5701
TRAINING_UPDATES = 600
STATE_BATCH_SIZE = 32
LEARNING_RATE = 1.0e-3


@dataclass(frozen=True)
class StableRun:
    block_observations: np.ndarray
    block_rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    response_target: np.ndarray
    all_finite: bool
    robot_force_limited: bool
    max_final_action_error: float


@dataclass(frozen=True)
class CollectedSplit:
    split: PhenotypeSplit
    arrays: dict[str, np.ndarray]
    audit: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _conditions(split: PhenotypeSplit) -> list[tuple[float, float]]:
    phases = TRAIN_PHASES if split is PhenotypeSplit.TRAIN else HOLDOUT_PHASES
    periods = TRAIN_PERIODS if split is PhenotypeSplit.TRAIN else HOLDOUT_PERIODS
    return [(period, phase) for period in periods for phase in phases]


def _normalized_action_grid(base: V10EnvConfig) -> np.ndarray:
    prototype = V10AssistEnv(base, seed=MODEL_SEED)
    try:
        return np.asarray(
            [
                prototype.action_contract.residual_to_normalized([float(residual)])
                for residual in CALIBRATION_RESIDUALS
            ],
            dtype=np.float32,
        )
    finally:
        prototype.close()


def _run_stable_action(
    env: V10AssistEnv,
    residual: float,
    *,
    repeat_steps: int,
) -> StableRun:
    action = env.action_contract.residual_to_normalized([residual]).astype(np.float32)
    block_observations: list[np.ndarray] = []
    block_rewards: list[float] = []
    terminated_flags: list[bool] = []
    truncated_flags: list[bool] = []
    errors: list[float] = []
    motion_forces: list[float] = []
    correction_forces: list[float] = []
    robot_forces: list[float] = []
    final_error = np.zeros(2, dtype=np.float64)
    all_finite = True
    robot_force_limited = False
    for block_index in range(ACTION_RUN_BLOCKS):
        block_return = 0.0
        discount = 1.0
        terminated = False
        truncated = False
        for _ in range(repeat_steps):
            observation, reward, terminated, truncated, info = env.step(action)
            block_return += discount * float(reward)
            discount *= env.cfg.reward_discount_gamma
            all_finite = all_finite and bool(
                np.all(np.isfinite(observation)) and np.isfinite(float(reward))
            )
            robot_force_limited = robot_force_limited or bool(info["robot_force_limited"])
            if block_index >= ACTION_RUN_BLOCKS - RESPONSE_BLOCKS:
                raw = info["raw_observation"]
                errors.append(float(raw["e_current_m"]))
                motion_forces.append(float(raw["f_motion_n"]))
                correction_forces.append(float(raw["f_correction_n"]))
                robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
                final_error = np.asarray(
                    info["target_position_m"] - info["endpoint_position_m"],
                    dtype=np.float64,
                )
            if terminated or truncated:
                break
        block_observations.append(np.asarray(observation, dtype=np.float64))
        block_rewards.append(block_return)
        terminated_flags.append(bool(terminated))
        truncated_flags.append(bool(truncated))
        if terminated or truncated:
            break

    response_target = np.asarray(
        [
            np.mean(errors),
            final_error[0],
            final_error[1],
            np.mean(motion_forces),
            np.mean(correction_forces),
            np.mean(robot_forces),
            np.sum(block_rewards),
        ],
        dtype=np.float64,
    )
    final_observation = block_observations[-1]
    return StableRun(
        block_observations=np.asarray(block_observations, dtype=np.float32),
        block_rewards=np.asarray(block_rewards, dtype=np.float32),
        terminated=np.asarray(terminated_flags, dtype=bool),
        truncated=np.asarray(truncated_flags, dtype=bool),
        response_target=response_target,
        all_finite=all_finite and bool(np.all(np.isfinite(response_target))),
        robot_force_limited=robot_force_limited,
        max_final_action_error=abs(float(final_observation[-1]) - float(action[0])),
    )


def _collect_split(base: V10EnvConfig, split: PhenotypeSplit) -> CollectedSplit:
    repeat_steps = decision_repeat_steps(base)
    macro_gamma = base.reward_discount_gamma ** repeat_steps
    action_grid = _normalized_action_grid(base)
    phenotypes = [
        phenotype
        for phenotype in build_joint_capacity_phenotypes()
        if phenotype.split is split
    ]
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

    for root_index, (period, phase) in enumerate(_conditions(split)):
        root_seed = SPLIT_SEED_BASE[split] + root_index
        original_schedule = cyclic_residual_schedule(root_index)
        for phenotype in phenotypes:
            env = V10AssistEnv(phenotype.apply(base), seed=root_seed)
            env.reset(
                seed=root_seed,
                options={
                    "ability": 1.0,
                    "behavior_profile": BehaviorProfile.STABLE_HIGH.value,
                    "trajectory_period_seconds": period,
                    "initial_phase_rad": phase,
                },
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
                                [normalized.copy() for _ in range(len(run.block_observations))]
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
                        block_return = 0.0
                        discount = 1.0
                        for reward in branch_rewards:
                            block_return += discount * reward
                            discount *= macro_gamma
                        branch_initials.append(branch_observations[0])
                        state_returns.append(block_return)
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
                seeds.append(root_seed)
                gaze_sources.append(int(env.gaze.source_sequence_index))
                gaze_starts.append(int(env.gaze.source_start_index))
                continuation_schedules.append(
                    np.asarray(original_schedule[CANDIDATE_RUN_INDEX + 1 :], dtype=np.float32)
                )
            finally:
                env.close()

    empirical_returns = np.asarray(returns, dtype=np.float32)
    centered_returns = center_action_returns(empirical_returns).astype(np.float32)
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

    expected_states = len(phenotypes) * len(_conditions(split))
    branch_blocks = ACTION_RUN_BLOCKS * (10 - CANDIDATE_RUN_INDEX)
    continuation = arrays["branch_actions"][:, :, ACTION_RUN_BLOCKS:, :]
    continuation_error = float(
        np.max(np.abs(continuation - continuation[:, :1, :, :]))
    )
    candidate_actions = arrays["branch_actions"][:, :, :ACTION_RUN_BLOCKS, :]
    candidate_error = float(
        np.max(
            np.abs(
                candidate_actions
                - action_grid[None, :, None, :]
            )
        )
    )
    oracle = action_selection_summary(
        empirical_returns,
        empirical_returns,
        residual_grid,
        arrays["phenotype_names"],
    ).summary
    gates = {
        "expected_state_count": len(histories) == expected_states,
        "seven_actions_per_state": empirical_returns.shape == (expected_states, 7),
        "complete_branch_block_shape": arrays["branch_actions"].shape == (
            expected_states,
            7,
            branch_blocks,
            1,
        ),
        "all_numeric_arrays_finite": all(
            np.all(np.isfinite(values))
            for name, values in arrays.items()
            if values.dtype.kind in "fiu" and name not in {"branch_terminated", "branch_truncated"}
        ),
        "paired_initial_observations_exact": max_initial_error == 0.0,
        "candidate_action_grid_exact": candidate_error <= 1e-7,
        "continuation_schedule_identical_across_actions": continuation_error <= 1e-7,
        "candidate_actions_reached": max_candidate_action_error <= 1e-6,
        "no_numerical_failure": numerical_failure_count == 0,
        "no_robot_force_limit": robot_force_limit_count == 0,
        "no_early_end": early_end_count == 0,
        "every_branch_reaches_time_limit": missing_final_truncation_count == 0,
        "centered_return_rows_sum_to_zero": float(
            np.max(np.abs(np.sum(centered_returns.astype(np.float64), axis=1)))
        ) <= 1e-5,
        "individualized_action_value_present": oracle["oracle_mean_gain_over_shared"] > 0.0,
        "more_than_one_empirical_optimal_action": oracle["oracle_unique_action_count"] > 1,
    }
    audit = {
        "split": split.value,
        "state_count": len(histories),
        "branch_count": len(histories) * 7,
        "branch_blocks_after_checkpoint": branch_blocks,
        "simulator_steps": simulator_steps,
        "maximum_paired_initial_observation_error": max_initial_error,
        "maximum_candidate_action_error": max_candidate_action_error,
        "maximum_candidate_grid_error": candidate_error,
        "maximum_continuation_mismatch": continuation_error,
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
        "early_end_count": early_end_count,
        "missing_final_truncation_count": missing_final_truncation_count,
        "oracle": oracle,
        "gates": gates,
        "passed": all(gates.values()),
    }
    return CollectedSplit(split=split, arrays=arrays, audit=audit)


def _collect_worker(split_value: str) -> CollectedSplit:
    split = PhenotypeSplit(split_value)
    print(f"[COLLECT] {split.value} started", flush=True)
    result = _collect_split(V10EnvConfig.from_yaml(CONFIG_PATH), split)
    print(
        f"[COLLECT] {split.value} finished: states={result.audit['state_count']} "
        f"passed={result.audit['passed']}",
        flush=True,
    )
    return result


def _save_dataset(data: CollectedSplit, path: Path, base: V10EnvConfig) -> dict[str, str]:
    if path.exists() or path.with_suffix(".manifest.json").exists():
        raise FileExistsError(f"dataset artifact already exists: {path}")
    np.savez_compressed(path, **data.arrays)
    manifest_path = path.with_suffix(".manifest.json")
    manifest = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "profile": "matched_same_history_seven_action_full_continuation",
        "split": data.split.value,
        "dataset_path": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "audit": data.audit,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return {
        "dataset": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
    }


def _standardize(
    train: CollectedSplit,
    datasets: dict[PhenotypeSplit, CollectedSplit],
) -> tuple[dict[PhenotypeSplit, np.ndarray], np.ndarray, np.ndarray]:
    history = train.arrays["histories"].astype(np.float64)
    mean = np.mean(history.reshape(-1, history.shape[-1]), axis=0)
    std = np.std(history.reshape(-1, history.shape[-1]), axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    standardized = {
        split: ((data.arrays["histories"].astype(np.float64) - mean) / std).astype(np.float32)
        for split, data in datasets.items()
    }
    return standardized, mean.astype(np.float32), std.astype(np.float32)


def _predict_values(
    model: SequentialTwinTaskCritic,
    histories: np.ndarray,
    action_grid: np.ndarray,
    target_rms: float,
) -> np.ndarray:
    state_count = len(histories)
    repeated_history = np.repeat(histories, len(action_grid), axis=0)
    tiled_actions = np.tile(action_grid, (state_count, 1))
    model.eval()
    with torch.no_grad():
        first, second = model(
            torch.as_tensor(repeated_history, dtype=torch.float32),
            torch.as_tensor(tiled_actions, dtype=torch.float32),
        )
    values = torch.minimum(first, second).cpu().numpy().reshape(state_count, 7)
    values -= np.mean(values, axis=1, keepdims=True)
    return values.astype(np.float64) * target_rms


def _critic_metrics(
    data: CollectedSplit,
    predicted: np.ndarray,
    target_rms: float,
) -> dict[str, Any]:
    centered = data.arrays["centered_returns"].astype(np.float64)
    standardized_mse = float(np.mean(((predicted - centered) / target_rms) ** 2))
    permuted = np.roll(predicted, shift=1, axis=1)
    permuted_mse = float(np.mean(((permuted - centered) / target_rms) ** 2))
    selection = action_selection_summary(
        data.arrays["empirical_returns"],
        predicted,
        data.arrays["residual_action_grid"],
        data.arrays["phenotype_names"],
    ).summary
    return {
        "standardized_centered_mse": standardized_mse,
        "one_step_action_permutation_mse": permuted_mse,
        "action_permutation_mse_increase": permuted_mse - standardized_mse,
        "selection": selection,
    }


def _held_out_gates(metrics: dict[str, Any]) -> dict[str, bool]:
    selection = metrics["selection"]
    return {
        "mean_gain_over_best_shared_positive": selection["mean_gain_over_best_shared"] > 0.0,
        "median_gain_over_best_shared_nonnegative": selection["median_gain_over_best_shared"] >= 0.0,
        "mean_within_state_spearman_positive": selection["mean_within_state_spearman"] > 0.0,
        "action_permutation_increases_mse": metrics["action_permutation_mse_increase"] > 0.0,
        "all_selected_boundaries_have_empirical_support": selection["unsupported_boundary_fraction"] == 0.0,
        "all_phenotype_mean_gains_nonnegative": all(
            row["mean_gain_over_best_shared"] >= 0.0
            for row in selection["by_phenotype"].values()
        ),
    }


def _train_critic(
    datasets: dict[PhenotypeSplit, CollectedSplit],
    standardized: dict[PhenotypeSplit, np.ndarray],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    base: V10EnvConfig,
) -> dict[str, Any]:
    if CRITIC_REPORT_PATH.exists() or CRITIC_MODEL_PATH.exists():
        raise FileExistsError("Critic artifact already exists")
    train = datasets[PhenotypeSplit.TRAIN]
    centered = train.arrays["centered_returns"].astype(np.float64)
    target_rms = float(np.sqrt(np.mean(centered**2)))
    if target_rms <= 1e-8:
        raise ValueError("centered return target has zero RMS")

    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = SequentialTwinTaskCritic(standardized[PhenotypeSplit.TRAIN].shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(MODEL_SEED)
    action_grid = train.arrays["normalized_action_grid"].astype(np.float32)

    initial_prediction = _predict_values(
        model,
        standardized[PhenotypeSplit.TRAIN],
        action_grid,
        target_rms,
    )
    initial_loss = float(np.mean(((initial_prediction - centered) / target_rms) ** 2))
    losses: list[float] = []
    maximum_gradient_norm = 0.0
    outputs_finite = True
    gradients_finite = True
    for _ in range(TRAINING_UPDATES):
        indices = rng.integers(0, len(centered), size=STATE_BATCH_SIZE)
        histories = np.repeat(standardized[PhenotypeSplit.TRAIN][indices], 7, axis=0)
        actions = np.tile(action_grid, (STATE_BATCH_SIZE, 1))
        targets = centered[indices] / target_rms
        first, second = model(
            torch.as_tensor(histories, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.float32),
        )
        first = first.reshape(STATE_BATCH_SIZE, 7)
        second = second.reshape(STATE_BATCH_SIZE, 7)
        first_centered = first - torch.mean(first, dim=1, keepdim=True)
        second_centered = second - torch.mean(second, dim=1, keepdim=True)
        target_tensor = torch.as_tensor(targets, dtype=torch.float32)
        loss = 0.5 * (
            F.mse_loss(first_centered, target_tensor)
            + F.mse_loss(second_centered, target_tensor)
        )
        outputs_finite = outputs_finite and bool(torch.isfinite(loss))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        maximum_gradient_norm = max(maximum_gradient_norm, gradient_norm)
        gradients_finite = gradients_finite and np.isfinite(gradient_norm) and all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        if not outputs_finite or not gradients_finite:
            break
        optimizer.step()
        losses.append(float(loss.detach()))

    train_prediction = _predict_values(
        model, standardized[PhenotypeSplit.TRAIN], action_grid, target_rms
    )
    final_train_loss = float(np.mean(((train_prediction - centered) / target_rms) ** 2))
    validation_metrics = _critic_metrics(
        datasets[PhenotypeSplit.VALIDATION],
        _predict_values(model, standardized[PhenotypeSplit.VALIDATION], action_grid, target_rms),
        target_rms,
    )
    validation_gates = _held_out_gates(validation_metrics)
    validation_passed = all(validation_gates.values())

    test_metrics: dict[str, Any] | None = None
    test_gates: dict[str, bool] | None = None
    if validation_passed:
        test_metrics = _critic_metrics(
            datasets[PhenotypeSplit.TEST],
            _predict_values(model, standardized[PhenotypeSplit.TEST], action_grid, target_rms),
            target_rms,
        )
        test_gates = _held_out_gates(test_metrics)

    training_gates = {
        "all_requested_updates_completed": len(losses) == TRAINING_UPDATES,
        "training_loss_decreased": final_train_loss < initial_loss,
        "critic_outputs_finite": outputs_finite,
        "critic_gradients_finite": gradients_finite,
    }
    all_gates_passed = (
        all(training_gates.values())
        and validation_passed
        and test_gates is not None
        and all(test_gates.values())
    )
    checkpoint = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "model_state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "target_rms": target_rms,
        "residual_action_grid": train.arrays["residual_action_grid"],
        "normalized_action_grid": action_grid,
        "validated": all_gates_passed,
    }
    torch.save(checkpoint, CRITIC_MODEL_PATH)
    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "matched_same_history_full_continuation_sequential_twin_critic",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "seed": MODEL_SEED,
        "training": {
            "updates_requested": TRAINING_UPDATES,
            "updates_completed": len(losses),
            "state_group_batch_size": STATE_BATCH_SIZE,
            "actions_per_state": 7,
            "learning_rate": LEARNING_RATE,
            "trainable_parameters": trainable_parameter_count(model),
            "target": "same_state_centered_full_continuation_return",
            "target_rms": target_rms,
            "initial_full_training_mse": initial_loss,
            "final_full_training_mse": final_train_loss,
            "minimum_minibatch_loss": min(losses) if losses else None,
            "maximum_preclip_gradient_norm": maximum_gradient_norm,
        },
        "optimizer_steps": {"critic": len(losses), "actor": 0, "sac": 0},
        "training_gates": training_gates,
        "validation": validation_metrics,
        "validation_gates": validation_gates,
        "test_evaluated": test_metrics is not None,
        "test": test_metrics,
        "test_gates": test_gates,
        "critic_model": str(CRITIC_MODEL_PATH.resolve()),
        "critic_model_sha256": _sha256(CRITIC_MODEL_PATH),
        "all_gates_passed": all_gates_passed,
        "decision": (
            "Critic validated; remain stopped before Actor or SAC"
            if all_gates_passed
            else "stop before Actor or SAC"
        ),
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    CRITIC_REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    for path in [DATA_REPORT_PATH, CRITIC_REPORT_PATH, CRITIC_MODEL_PATH, *DATASET_PATHS.values()]:
        if path.exists():
            raise FileExistsError(f"artifact already exists: {path}")
        if path.suffix == ".npz" and path.with_suffix(".manifest.json").exists():
            raise FileExistsError(f"artifact already exists: {path.with_suffix('.manifest.json')}")

    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    datasets: dict[PhenotypeSplit, CollectedSplit] = {}
    with ProcessPoolExecutor(max_workers=len(PhenotypeSplit)) as executor:
        futures = {
            executor.submit(_collect_worker, split.value): split
            for split in PhenotypeSplit
        }
        for future in as_completed(futures):
            split = futures[future]
            datasets[split] = future.result()
    artifacts = {
        split.value: _save_dataset(data, DATASET_PATHS[split.value], base)
        for split, data in datasets.items()
    }
    all_data_gates_passed = all(data.audit["passed"] for data in datasets.values())
    data_report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "matched_same_history_seven_action_full_continuation_data",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "candidate_run_index": CANDIDATE_RUN_INDEX,
        "candidate_run_seconds": ACTION_RUN_BLOCKS * 0.5,
        "complete_episode_seconds": base.episode_seconds,
        "splits": {split.value: data.audit for split, data in datasets.items()},
        "artifacts": artifacts,
        "optimizer_steps": {"critic": 0, "actor": 0, "sac": 0},
        "all_data_gates_passed": all_data_gates_passed,
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(PHENOTYPE_PATH.resolve()): _sha256(PHENOTYPE_PATH),
            str(SCHEDULE_PATH.resolve()): _sha256(SCHEDULE_PATH),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    DATA_REPORT_PATH.write_text(
        json.dumps(data_report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"data_report": str(DATA_REPORT_PATH), "splits": data_report["splits"], "all_data_gates_passed": all_data_gates_passed}, indent=2))
    if not all_data_gates_passed:
        raise SystemExit(2)

    standardized, feature_mean, feature_std = _standardize(
        datasets[PhenotypeSplit.TRAIN], datasets
    )
    critic_report = _train_critic(
        datasets,
        standardized,
        feature_mean,
        feature_std,
        base,
    )
    print(
        json.dumps(
            {
                "critic_report": str(CRITIC_REPORT_PATH),
                "training_gates": critic_report["training_gates"],
                "validation_gates": critic_report["validation_gates"],
                "test_evaluated": critic_report["test_evaluated"],
                "test_gates": critic_report["test_gates"],
                "all_gates_passed": critic_report["all_gates_passed"],
                "decision": critic_report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if critic_report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
