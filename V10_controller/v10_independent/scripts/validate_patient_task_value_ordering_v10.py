"""Validate task-response action ordering on paired same-state branches."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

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
from v10_candidates.patient_task_value import (
    TASK_VALUE_TARGET_NAMES,
    LatestTaskValueEstimator,
    SequentialTaskValueEstimator,
    trainable_parameter_count,
)
from v10_env.behavior import BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.complete_session import decision_repeat_steps


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"
PHENOTYPE_PATH = ROOT / "src" / "v10_candidates" / "patient_phenotypes.py"
SCHEDULE_PATH = ROOT / "src" / "v10_candidates" / "patient_context_sequence.py"
MODEL_PATH = ROOT / "src" / "v10_candidates" / "patient_task_value.py"
REPORT_PATH = ROOT / "reports" / "E0_PATIENT_TASK_VALUE_ORDERING_VALIDATION.json"
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
PERIODS = (8.0, 11.0)
MODEL_SEED = 5701
TRAINING_UPDATES = 600
BATCH_SIZE = 64
LEARNING_RATE = 1.0e-3
RETURN_INDEX = TASK_VALUE_TARGET_NAMES.index("discounted_run_return")


@dataclass(frozen=True)
class TrainingData:
    histories: np.ndarray
    actions: np.ndarray
    targets: np.ndarray
    splits: np.ndarray
    episode_rows: list[dict[str, Any]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _conditions() -> list[tuple[float, float]]:
    return [(period, phase) for period in PERIODS for phase in PHASES]


def _run_response(
    env: V10AssistEnv,
    action: np.ndarray,
    *,
    repeat_steps: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    block_observations: list[np.ndarray] = []
    errors: list[float] = []
    motion_forces: list[float] = []
    correction_forces: list[float] = []
    robot_forces: list[float] = []
    final_error = np.zeros(2, dtype=np.float64)
    discounted_return = 0.0
    discount = 1.0
    all_finite = True
    robot_force_limited = False
    ended = False
    max_action_error = 0.0
    for block_index in range(ACTION_RUN_BLOCKS):
        for _ in range(repeat_steps):
            observation, reward, terminated, truncated, info = env.step(action)
            discounted_return += discount * float(reward)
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
                ended = True
                break
        block_observation = np.asarray(observation, dtype=np.float64)
        max_action_error = max(
            max_action_error,
            abs(float(block_observation[-1]) - float(action[0])),
        )
        block_observations.append(block_observation)
        if ended:
            break
    target = np.asarray(
        [
            np.mean(errors),
            final_error[0],
            final_error[1],
            np.mean(motion_forces),
            np.mean(correction_forces),
            np.mean(robot_forces),
            discounted_return,
        ],
        dtype=np.float64,
    )
    return (
        np.stack(block_observations[-RESPONSE_BLOCKS:], axis=0),
        target,
        {
            "all_finite": all_finite and bool(np.all(np.isfinite(target))),
            "robot_force_limited": robot_force_limited,
            "ended": ended,
            "max_action_error": max_action_error,
        },
    )


def _collect_training(base: V10EnvConfig) -> TrainingData:
    repeat_steps = decision_repeat_steps(base)
    histories: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    splits: list[str] = []
    episode_rows: list[dict[str, Any]] = []
    for root_index, (period, phase) in enumerate(_conditions()):
        root_seed = 2026080600 + root_index
        schedule = cyclic_residual_schedule(root_index)
        for phenotype in build_joint_capacity_phenotypes():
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
            previous_history: np.ndarray | None = None
            episode_finite = True
            episode_force_limit = False
            episode_ended_early = False
            max_action_error = 0.0
            physical_steps = 0
            try:
                for run_index, residual in enumerate(schedule):
                    action = env.action_contract.residual_to_normalized([residual]).astype(np.float32)
                    history, target, audit = _run_response(
                        env,
                        action,
                        repeat_steps=repeat_steps,
                    )
                    physical_steps += ACTION_RUN_BLOCKS * repeat_steps
                    expected_final_end = run_index == len(schedule) - 1
                    episode_ended_early = episode_ended_early or bool(
                        audit["ended"] and not expected_final_end
                    )
                    episode_finite = episode_finite and bool(audit["all_finite"])
                    episode_force_limit = episode_force_limit or bool(
                        audit["robot_force_limited"]
                    )
                    max_action_error = max(max_action_error, float(audit["max_action_error"]))
                    if previous_history is not None:
                        histories.append(previous_history)
                        actions.append(action.astype(np.float64))
                        targets.append(target)
                        splits.append(phenotype.split.value)
                    previous_history = history
            finally:
                env.close()
            episode_rows.append(
                {
                    "root_index": root_index,
                    "phenotype": phenotype.name,
                    "split": phenotype.split.value,
                    "physical_steps": physical_steps,
                    "all_finite": episode_finite,
                    "robot_force_limited": episode_force_limit,
                    "ended_early": episode_ended_early,
                    "max_action_error": max_action_error,
                }
            )
    return TrainingData(
        histories=np.asarray(histories, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        splits=np.asarray(splits),
        episode_rows=episode_rows,
    )


def _fit(
    model: nn.Module,
    history: torch.Tensor,
    action: torch.Tensor,
    target: torch.Tensor,
    batches: np.ndarray,
) -> dict[str, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses: list[float] = []
    for indices in batches:
        prediction = model(history[indices], action[indices])
        loss = nn.functional.mse_loss(prediction, target[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "minimum_loss": min(losses),
    }


def _predict(
    model: nn.Module,
    history: np.ndarray,
    action: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        normalized = model(
            torch.as_tensor(history, dtype=torch.float32),
            torch.as_tensor(action, dtype=torch.float32),
        ).numpy()
    return normalized * target_std + target_mean


def _rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = np.argsort(np.argsort(left)).astype(np.float64)
    right_rank = np.argsort(np.argsort(right)).astype(np.float64)
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _validate_branches(
    base: V10EnvConfig,
    *,
    latest_model: nn.Module,
    sequential_model: nn.Module,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repeat_steps = decision_repeat_steps(base)
    rows: list[dict[str, Any]] = []
    branch_steps = 0
    maximum_paired_initial_error = 0.0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    early_end_count = 0
    phenotypes = [
        phenotype
        for phenotype in build_joint_capacity_phenotypes()
        if phenotype.split is not PhenotypeSplit.TRAIN
    ]
    for root_index, (period, phase) in enumerate(_conditions()):
        root_seed = 2026080800 + root_index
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
            zero_action = env.action_contract.residual_to_normalized([0.0]).astype(np.float32)
            history, _, warmup_audit = _run_response(
                env,
                zero_action,
                repeat_steps=repeat_steps,
            )
            if warmup_audit["ended"]:
                env.close()
                raise RuntimeError("validation warmup ended early")
            standardized_history = (history - feature_mean) / feature_std
            actual_targets: list[np.ndarray] = []
            latest_predictions: list[np.ndarray] = []
            sequential_predictions: list[np.ndarray] = []
            initial_observations: list[np.ndarray] = []
            for residual in CALIBRATION_RESIDUALS:
                branch = copy.deepcopy(env)
                action = branch.action_contract.residual_to_normalized([residual]).astype(
                    np.float32
                )
                initial_observations.append(history[-1].copy())
                _, target, audit = _run_response(
                    branch,
                    action,
                    repeat_steps=repeat_steps,
                )
                branch_steps += ACTION_RUN_BLOCKS * repeat_steps
                numerical_failure_count += int(not audit["all_finite"])
                robot_force_limit_count += int(audit["robot_force_limited"])
                early_end_count += int(audit["ended"])
                actual_targets.append(target)
                latest_predictions.append(
                    _predict(
                        latest_model,
                        standardized_history[-1][None, :],
                        action[None, :],
                        target_mean,
                        target_std,
                    )[0]
                )
                sequential_predictions.append(
                    _predict(
                        sequential_model,
                        standardized_history[None, :, :],
                        action[None, :],
                        target_mean,
                        target_std,
                    )[0]
                )
                branch.close()
            env.close()
            for candidate in initial_observations[1:]:
                maximum_paired_initial_error = max(
                    maximum_paired_initial_error,
                    float(np.max(np.abs(candidate - initial_observations[0]))),
                )
            actual_array = np.asarray(actual_targets, dtype=np.float64)
            latest_array = np.asarray(latest_predictions, dtype=np.float64)
            sequential_array = np.asarray(sequential_predictions, dtype=np.float64)
            rows.append(
                {
                    "root_index": root_index,
                    "period_seconds": period,
                    "phase_rad": phase,
                    "phenotype": phenotype.name,
                    "split": phenotype.split.value,
                    "actual_targets": actual_array.tolist(),
                    "latest_predictions": latest_array.tolist(),
                    "sequential_predictions": sequential_array.tolist(),
                }
            )
    return rows, {
        "simulator_steps": branch_steps,
        "maximum_paired_initial_observation_error": maximum_paired_initial_error,
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
        "early_end_count": early_end_count,
    }


def _summarize_split(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    selected_rows = [row for row in rows if row["split"] == split]
    actual = np.asarray([row["actual_targets"] for row in selected_rows], dtype=np.float64)
    latest = np.asarray(
        [row["latest_predictions"] for row in selected_rows], dtype=np.float64
    )
    sequential = np.asarray(
        [row["sequential_predictions"] for row in selected_rows], dtype=np.float64
    )
    actual_returns = actual[:, :, RETURN_INDEX]
    shared_index = int(np.argmax(np.mean(actual_returns, axis=0)))
    oracle_indices = np.argmax(actual_returns, axis=1)
    shared_returns = actual_returns[:, shared_index]
    oracle_returns = actual_returns[np.arange(len(selected_rows)), oracle_indices]
    result: dict[str, Any] = {
        "state_count": len(selected_rows),
        "best_shared_delta_k": CALIBRATION_RESIDUALS[shared_index],
        "oracle_mean_gain_over_shared": float(np.mean(oracle_returns - shared_returns)),
        "oracle_positive_gain_fraction": float(np.mean(oracle_returns > shared_returns)),
        "models": {},
    }
    for name, prediction in (("latest", latest), ("sequential", sequential)):
        predicted_returns = prediction[:, :, RETURN_INDEX]
        selected_indices = np.argmax(predicted_returns, axis=1)
        selected_returns = actual_returns[np.arange(len(selected_rows)), selected_indices]
        gains = selected_returns - shared_returns
        rank_correlations = [
            _rank_correlation(predicted_returns[index], actual_returns[index])
            for index in range(len(selected_rows))
        ]
        boundary = np.isin(selected_indices, [0, len(CALIBRATION_RESIDUALS) - 1])
        unsupported = boundary & (
            selected_returns < np.max(actual_returns, axis=1) - 1.0e-9
        )
        normalized_error = (prediction - actual) / np.std(
            actual.reshape(-1, actual.shape[-1]), axis=0, ddof=0
        ).clip(min=1.0e-8)
        result["models"][name] = {
            "mean_action_rank_correlation": float(np.mean(rank_correlations)),
            "median_action_rank_correlation": float(np.median(rank_correlations)),
            "mean_measured_gain_over_shared": float(np.mean(gains)),
            "median_measured_gain_over_shared": float(np.median(gains)),
            "positive_gain_fraction": float(np.mean(gains > 0.0)),
            "oracle_action_support_fraction": float(
                np.mean(np.isclose(selected_returns, oracle_returns, atol=1.0e-9))
            ),
            "selected_boundary_fraction": float(np.mean(boundary)),
            "unsupported_boundary_fraction": float(np.mean(unsupported)),
            "response_standardized_rmse": float(
                np.sqrt(np.mean(np.square(normalized_error)))
            ),
        }
    return result


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    data = _collect_training(base)
    train_mask = data.splits == PhenotypeSplit.TRAIN.value
    train_history = data.histories[train_mask]
    feature_mean = train_history.reshape(-1, train_history.shape[-1]).mean(axis=0)
    feature_std = train_history.reshape(-1, train_history.shape[-1]).std(axis=0)
    feature_std = np.where(feature_std > 1.0e-6, feature_std, 1.0).astype(np.float32)
    standardized_history = (data.histories - feature_mean) / feature_std
    target_mean = data.targets[train_mask].mean(axis=0)
    target_std = data.targets[train_mask].std(axis=0)
    target_std = np.where(target_std > 1.0e-8, target_std, 1.0).astype(np.float32)
    normalized_target = (data.targets[train_mask] - target_mean) / target_std
    rng = np.random.default_rng(MODEL_SEED)
    batches = rng.integers(
        0,
        int(np.sum(train_mask)),
        size=(TRAINING_UPDATES, BATCH_SIZE),
    )
    train_action = torch.as_tensor(data.actions[train_mask], dtype=torch.float32)
    train_target = torch.as_tensor(normalized_target, dtype=torch.float32)
    torch.manual_seed(MODEL_SEED)
    latest_model = LatestTaskValueEstimator(data.histories.shape[-1])
    latest_training = _fit(
        latest_model,
        torch.as_tensor(standardized_history[train_mask, -1, :], dtype=torch.float32),
        train_action,
        train_target,
        batches,
    )
    torch.manual_seed(MODEL_SEED)
    sequential_model = SequentialTaskValueEstimator(data.histories.shape[-1])
    sequential_training = _fit(
        sequential_model,
        torch.as_tensor(standardized_history[train_mask], dtype=torch.float32),
        train_action,
        train_target,
        batches,
    )
    rows, branch_audit = _validate_branches(
        base,
        latest_model=latest_model,
        sequential_model=sequential_model,
        feature_mean=feature_mean,
        feature_std=feature_std,
        target_mean=target_mean,
        target_std=target_std,
    )
    summaries = {
        split.value: _summarize_split(rows, split.value)
        for split in (PhenotypeSplit.VALIDATION, PhenotypeSplit.TEST)
    }
    collection_gates = {
        "training_episodes_complete": all(
            row["physical_steps"] == base.max_steps and not row["ended_early"]
            for row in data.episode_rows
        ),
        "training_all_finite": all(row["all_finite"] for row in data.episode_rows),
        "training_no_robot_force_limit": not any(
            row["robot_force_limited"] for row in data.episode_rows
        ),
        "training_actions_reached": max(
            row["max_action_error"] for row in data.episode_rows
        )
        <= 1.0e-6,
        "paired_initial_observations_exact": branch_audit[
            "maximum_paired_initial_observation_error"
        ]
        == 0.0,
        "validation_all_finite": branch_audit["numerical_failure_count"] == 0,
        "validation_no_robot_force_limit": branch_audit["robot_force_limit_count"] == 0,
        "validation_no_early_end": branch_audit["early_end_count"] == 0,
    }
    action_value_gates = {}
    for split, summary in summaries.items():
        latest = summary["models"]["latest"]
        sequential = summary["models"]["sequential"]
        action_value_gates[split] = {
            "sequential_mean_gain_positive": sequential[
                "mean_measured_gain_over_shared"
            ]
            > 0.0,
            "sequential_median_gain_positive": sequential[
                "median_measured_gain_over_shared"
            ]
            > 0.0,
            "sequential_rank_better_than_latest": sequential[
                "mean_action_rank_correlation"
            ]
            > latest["mean_action_rank_correlation"],
            "sequential_response_rmse_better_than_latest": sequential[
                "response_standardized_rmse"
            ]
            < latest["response_standardized_rmse"],
            "no_unsupported_sequential_boundary": sequential[
                "unsupported_boundary_fraction"
            ]
            == 0.0,
        }
    validated = all(collection_gates.values()) and all(
        value for split in action_value_gates.values() for value in split.values()
    )
    report = {
        "scope": "paired same-state task-response action-ordering validation",
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "target_names": TASK_VALUE_TARGET_NAMES,
        "optimizer_steps": {
            "latest_estimator": TRAINING_UPDATES,
            "sequential_estimator": TRAINING_UPDATES,
            "critic": 0,
            "actor": 0,
            "sac": 0,
        },
        "training_episode_count": len(data.episode_rows),
        "training_sample_count": int(data.histories.shape[0]),
        "training_simulator_steps": int(
            sum(row["physical_steps"] for row in data.episode_rows)
        ),
        "paired_validation_state_count": len(rows),
        "paired_validation_branch_count": len(rows) * len(CALIBRATION_RESIDUALS),
        "paired_validation_simulator_steps": branch_audit["simulator_steps"],
        "training": {
            "seed": MODEL_SEED,
            "updates": TRAINING_UPDATES,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "trainable_parameters": {
                "latest": trainable_parameter_count(latest_model),
                "sequential": trainable_parameter_count(sequential_model),
            },
            "latest": latest_training,
            "sequential": sequential_training,
        },
        "branch_audit": branch_audit,
        "collection_gates": collection_gates,
        "summaries": summaries,
        "action_value_gates": action_value_gates,
        "validated": validated,
        "rows": rows,
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(PHENOTYPE_PATH.resolve()): _sha256(PHENOTYPE_PATH),
            str(SCHEDULE_PATH.resolve()): _sha256(SCHEDULE_PATH),
            str(MODEL_PATH.resolve()): _sha256(MODEL_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "collection_gates": collection_gates,
                "summaries": summaries,
                "action_value_gates": action_value_gates,
                "validated": validated,
                "report": str(REPORT_PATH),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
