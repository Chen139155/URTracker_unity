"""Action-conditioned future task-response smoke diagnostic."""

from __future__ import annotations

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
    RESPONSE_BLOCKS,
    cyclic_residual_schedule,
)
from v10_candidates.patient_phenotypes import (
    PhenotypeSplit,
    build_joint_capacity_phenotypes,
)
from v10_candidates.patient_task_response import (
    TASK_RESPONSE_NAMES,
    LatestTaskResponseEstimator,
    SequentialTaskResponseEstimator,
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
MODEL_PATH = ROOT / "src" / "v10_candidates" / "patient_task_response.py"
REPORT_PATH = ROOT / "reports" / "E0_PATIENT_TASK_RESPONSE_SMOKE.json"
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
PERIODS = (8.0, 11.0)
MODEL_SEED = 5701
TRAINING_UPDATES = 600
BATCH_SIZE = 64
LEARNING_RATE = 1.0e-3


@dataclass(frozen=True)
class CollectedData:
    histories: np.ndarray
    proposed_actions: np.ndarray
    targets: np.ndarray
    splits: np.ndarray
    phenotype_names: np.ndarray
    root_indices: np.ndarray
    episode_rows: list[dict[str, Any]]
    matching: dict[str, Any]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _root_conditions() -> list[tuple[float, float]]:
    return [(period, phase) for period in PERIODS for phase in PHASES]


def _collect(base: V10EnvConfig) -> CollectedData:
    if not np.isclose(base.episode_seconds, 25.0):
        raise ValueError("task-response smoke requires complete 25 second episodes")
    repeat_steps = decision_repeat_steps(base)
    histories: list[np.ndarray] = []
    proposed_actions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    splits: list[str] = []
    phenotype_names: list[str] = []
    root_indices: list[int] = []
    episode_rows: list[dict[str, Any]] = []
    match_records: dict[int, list[dict[str, Any]]] = {}

    for root_index, (period, phase) in enumerate(_root_conditions()):
        root_seed = 2026080600 + root_index
        residual_schedule = cyclic_residual_schedule(root_index)
        match_records[root_index] = []
        for phenotype in build_joint_capacity_phenotypes():
            config = phenotype.apply(base)
            env = V10AssistEnv(config, seed=root_seed)
            observation, _ = env.reset(
                seed=root_seed,
                options={
                    "ability": 1.0,
                    "behavior_profile": BehaviorProfile.STABLE_HIGH.value,
                    "trajectory_period_seconds": period,
                    "initial_phase_rad": phase,
                },
            )
            initial_observation = np.asarray(observation, dtype=np.float64)
            gaze_source = int(env.gaze.source_sequence_index)
            gaze_start = int(env.gaze.source_start_index)
            previous_history: np.ndarray | None = None
            physical_steps = 0
            all_finite = True
            robot_force_limited = False
            early_end = False
            max_reached_action_error = 0.0
            try:
                for run_index, residual in enumerate(residual_schedule):
                    action = env.action_contract.residual_to_normalized([residual]).astype(
                        np.float32
                    )
                    block_observations: list[np.ndarray] = []
                    response_errors: list[float] = []
                    response_motion_forces: list[float] = []
                    response_correction_forces: list[float] = []
                    final_error_xy = np.zeros(2, dtype=np.float64)
                    for block_index in range(ACTION_RUN_BLOCKS):
                        for _ in range(repeat_steps):
                            observation, reward, terminated, truncated, info = env.step(action)
                            physical_steps += 1
                            all_finite = all_finite and bool(
                                np.all(np.isfinite(observation))
                                and np.isfinite(float(reward))
                            )
                            robot_force_limited = robot_force_limited or bool(
                                info["robot_force_limited"]
                            )
                            if block_index >= ACTION_RUN_BLOCKS - RESPONSE_BLOCKS:
                                raw = info["raw_observation"]
                                response_errors.append(float(raw["e_current_m"]))
                                response_motion_forces.append(float(raw["f_motion_n"]))
                                response_correction_forces.append(
                                    float(raw["f_correction_n"])
                                )
                                final_error_xy = np.asarray(
                                    info["target_position_m"]
                                    - info["endpoint_position_m"],
                                    dtype=np.float64,
                                )
                            if terminated or truncated:
                                expected_final = (
                                    run_index == len(residual_schedule) - 1
                                    and block_index == ACTION_RUN_BLOCKS - 1
                                    and physical_steps == config.max_steps
                                    and truncated
                                    and not terminated
                                )
                                early_end = early_end or not expected_final
                                if not expected_final:
                                    raise RuntimeError("episode ended before the complete session")
                        block_observation = np.asarray(observation, dtype=np.float64)
                        max_reached_action_error = max(
                            max_reached_action_error,
                            abs(float(block_observation[-1]) - float(action[0])),
                        )
                        block_observations.append(block_observation)

                    current_history = np.stack(
                        block_observations[-RESPONSE_BLOCKS:], axis=0
                    )
                    response_target = np.asarray(
                        [
                            np.mean(response_errors),
                            final_error_xy[0],
                            final_error_xy[1],
                            np.mean(response_motion_forces),
                            np.mean(response_correction_forces),
                        ],
                        dtype=np.float64,
                    )
                    if previous_history is not None:
                        histories.append(previous_history)
                        proposed_actions.append(action.astype(np.float64))
                        targets.append(response_target)
                        splits.append(phenotype.split.value)
                        phenotype_names.append(phenotype.name)
                        root_indices.append(root_index)
                    previous_history = current_history
            finally:
                env.close()

            episode_rows.append(
                {
                    "root_index": root_index,
                    "root_seed": root_seed,
                    "period_seconds": period,
                    "phase_rad": phase,
                    "phenotype": phenotype.name,
                    "split": phenotype.split.value,
                    "capacity_fractions_audit_only": phenotype.capacity_fractions.tolist(),
                    "gaze_source_sequence_index": gaze_source,
                    "gaze_source_start_index": gaze_start,
                    "action_schedule_residual": list(residual_schedule),
                    "physical_steps": physical_steps,
                    "sample_count": len(residual_schedule) - 1,
                    "max_reached_action_error": max_reached_action_error,
                    "all_finite": all_finite,
                    "robot_force_limited": robot_force_limited,
                    "early_end": early_end,
                }
            )
            match_records[root_index].append(
                {
                    "initial_observation": initial_observation,
                    "gaze_source": gaze_source,
                    "gaze_start": gaze_start,
                    "action_schedule": residual_schedule,
                }
            )

    max_initial_difference = 0.0
    gaze_mismatch_count = 0
    action_mismatch_count = 0
    for records in match_records.values():
        reference = records[0]
        for record in records[1:]:
            max_initial_difference = max(
                max_initial_difference,
                float(
                    np.max(
                        np.abs(
                            record["initial_observation"]
                            - reference["initial_observation"]
                        )
                    )
                ),
            )
            gaze_mismatch_count += int(
                record["gaze_source"] != reference["gaze_source"]
                or record["gaze_start"] != reference["gaze_start"]
            )
            action_mismatch_count += int(
                record["action_schedule"] != reference["action_schedule"]
            )

    return CollectedData(
        histories=np.asarray(histories, dtype=np.float32),
        proposed_actions=np.asarray(proposed_actions, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        splits=np.asarray(splits),
        phenotype_names=np.asarray(phenotype_names),
        root_indices=np.asarray(root_indices, dtype=np.int64),
        episode_rows=episode_rows,
        matching={
            "max_initial_observation_difference": max_initial_difference,
            "gaze_source_or_start_mismatch_count": gaze_mismatch_count,
            "action_schedule_mismatch_count": action_mismatch_count,
        },
    )


def _fit(
    model: nn.Module,
    history: torch.Tensor,
    action: torch.Tensor,
    targets: torch.Tensor,
    batch_indices: np.ndarray,
) -> dict[str, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses: list[float] = []
    max_gradient_norm = 0.0
    for indices in batch_indices:
        prediction = model(history[indices], action[indices])
        loss = nn.functional.mse_loss(prediction, targets[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        max_gradient_norm = max(max_gradient_norm, gradient_norm)
        if not np.isfinite(float(loss.detach())) or not np.isfinite(gradient_norm):
            raise RuntimeError("non-finite task-response estimator state")
        optimizer.step()
        losses.append(float(loss.detach()))
    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "minimum_loss": min(losses),
        "maximum_preclip_gradient_norm": max_gradient_norm,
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
        prediction = model(
            torch.as_tensor(history, dtype=torch.float32),
            torch.as_tensor(action, dtype=torch.float32),
        ).numpy()
    return prediction * target_std + target_mean


def _metrics(targets: np.ndarray, predictions: np.ndarray, target_std: np.ndarray) -> dict[str, Any]:
    difference = np.asarray(predictions, dtype=np.float64) - np.asarray(
        targets, dtype=np.float64
    )
    standardized = difference / target_std
    return {
        "standardized_overall": {
            "rmse": float(np.sqrt(np.mean(np.square(standardized)))),
            "mae": float(np.mean(np.abs(standardized))),
        },
        "targets": {
            name: {
                "rmse": float(np.sqrt(np.mean(np.square(difference[:, index])))),
                "mae": float(np.mean(np.abs(difference[:, index]))),
            }
            for index, name in enumerate(TASK_RESPONSE_NAMES)
        },
    }


def _model_metrics(
    data: CollectedData,
    predictions: dict[str, np.ndarray],
    target_std: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in PhenotypeSplit:
        mask = data.splits == split.value
        result[split.value] = {
            name: _metrics(data.targets[mask], values[mask], target_std)
            for name, values in predictions.items()
        }
    return result


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)

    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    data = _collect(base)
    train_mask = data.splits == PhenotypeSplit.TRAIN.value
    train_history = data.histories[train_mask]
    feature_mean = train_history.reshape(-1, train_history.shape[-1]).mean(axis=0)
    feature_std = train_history.reshape(-1, train_history.shape[-1]).std(axis=0)
    feature_std = np.where(feature_std > 1.0e-6, feature_std, 1.0).astype(np.float32)
    standardized_history = (data.histories - feature_mean) / feature_std

    target_mean = data.targets[train_mask].mean(axis=0)
    target_std = data.targets[train_mask].std(axis=0)
    target_std = np.where(target_std > 1.0e-8, target_std, 1.0).astype(np.float32)
    normalized_targets = (data.targets[train_mask] - target_mean) / target_std
    rng = np.random.default_rng(MODEL_SEED)
    batch_indices = rng.integers(
        0,
        int(np.sum(train_mask)),
        size=(TRAINING_UPDATES, BATCH_SIZE),
    )
    train_actions = torch.as_tensor(
        data.proposed_actions[train_mask], dtype=torch.float32
    )
    train_targets = torch.as_tensor(normalized_targets, dtype=torch.float32)

    torch.manual_seed(MODEL_SEED)
    latest_model = LatestTaskResponseEstimator(data.histories.shape[-1])
    latest_training = _fit(
        latest_model,
        torch.as_tensor(standardized_history[train_mask, -1, :], dtype=torch.float32),
        train_actions,
        train_targets,
        batch_indices,
    )
    torch.manual_seed(MODEL_SEED)
    sequential_model = SequentialTaskResponseEstimator(data.histories.shape[-1])
    sequential_training = _fit(
        sequential_model,
        torch.as_tensor(standardized_history[train_mask], dtype=torch.float32),
        train_actions,
        train_targets,
        batch_indices,
    )

    predictions = {
        "constant_training_mean": np.broadcast_to(target_mean, data.targets.shape),
        "latest_state_action": _predict(
            latest_model,
            standardized_history[:, -1, :],
            data.proposed_actions,
            target_mean,
            target_std,
        ),
        "ordered_history_action": _predict(
            sequential_model,
            standardized_history,
            data.proposed_actions,
            target_mean,
            target_std,
        ),
    }
    metrics = _model_metrics(data, predictions, target_std)

    permutation_results: dict[str, Any] = {}
    for split in (PhenotypeSplit.VALIDATION, PhenotypeSplit.TEST):
        mask = data.splits == split.value
        split_rng = np.random.default_rng(MODEL_SEED + (1 if split is PhenotypeSplit.VALIDATION else 2))
        permuted_action = data.proposed_actions[mask][split_rng.permutation(np.sum(mask))]
        original = predictions["ordered_history_action"][mask]
        permuted = _predict(
            sequential_model,
            standardized_history[mask],
            permuted_action,
            target_mean,
            target_std,
        )
        original_mse = float(
            np.mean(np.square((original - data.targets[mask]) / target_std))
        )
        permuted_mse = float(
            np.mean(np.square((permuted - data.targets[mask]) / target_std))
        )
        permutation_results[split.value] = {
            "original_standardized_mse": original_mse,
            "permuted_action_standardized_mse": permuted_mse,
            "mse_increase": permuted_mse - original_mse,
        }

    comparison: dict[str, Any] = {}
    for split in (PhenotypeSplit.VALIDATION.value, PhenotypeSplit.TEST.value):
        latest = metrics[split]["latest_state_action"]
        sequence = metrics[split]["ordered_history_action"]
        constant = metrics[split]["constant_training_mean"]
        comparison[split] = {
            "sequence_beats_latest_overall_rmse": sequence["standardized_overall"]["rmse"]
            < latest["standardized_overall"]["rmse"],
            "sequence_beats_latest_overall_mae": sequence["standardized_overall"]["mae"]
            < latest["standardized_overall"]["mae"],
            "sequence_beats_constant_overall_rmse": sequence["standardized_overall"]["rmse"]
            < constant["standardized_overall"]["rmse"],
            "sequence_beats_constant_overall_mae": sequence["standardized_overall"]["mae"]
            < constant["standardized_overall"]["mae"],
            "sequence_target_rmse_win_count_over_latest": sum(
                sequence["targets"][name]["rmse"] < latest["targets"][name]["rmse"]
                for name in TASK_RESPONSE_NAMES
            ),
            "sequence_action_permutation_increases_mse": permutation_results[split][
                "mse_increase"
            ]
            > 0.0,
        }

    collection_gates = {
        "all_episodes_complete": all(
            row["physical_steps"] == base.max_steps and not row["early_end"]
            for row in data.episode_rows
        ),
        "all_finite": all(row["all_finite"] for row in data.episode_rows),
        "no_robot_force_limit": not any(
            row["robot_force_limited"] for row in data.episode_rows
        ),
        "actions_reached": max(
            row["max_reached_action_error"] for row in data.episode_rows
        )
        <= 1.0e-6,
        "matched_initial_observations": data.matching[
            "max_initial_observation_difference"
        ]
        == 0.0,
        "matched_gaze_sources": data.matching[
            "gaze_source_or_start_mismatch_count"
        ]
        == 0,
        "matched_action_schedules": data.matching[
            "action_schedule_mismatch_count"
        ]
        == 0,
    }
    response_signal_supported = all(collection_gates.values()) and all(
        comparison[split][name]
        for split in comparison
        for name in (
            "sequence_beats_latest_overall_rmse",
            "sequence_beats_latest_overall_mae",
            "sequence_beats_constant_overall_rmse",
            "sequence_beats_constant_overall_mae",
            "sequence_action_permutation_increases_mse",
        )
    )

    report = {
        "scope": "small action-conditioned task-response diagnostic",
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "target_names": TASK_RESPONSE_NAMES,
        "optimizer_steps": {
            "latest_estimator": TRAINING_UPDATES,
            "sequential_estimator": TRAINING_UPDATES,
            "critic": 0,
            "actor": 0,
            "sac": 0,
        },
        "simulator_steps": int(sum(row["physical_steps"] for row in data.episode_rows)),
        "collection": {
            "episode_seconds": base.episode_seconds,
            "episode_count": len(data.episode_rows),
            "root_count": len(_root_conditions()),
            "sample_count": int(data.histories.shape[0]),
            "samples_per_episode": 9,
            "history_shape": list(data.histories.shape[1:]),
            "split_sample_counts": {
                split.value: int(np.sum(data.splits == split.value))
                for split in PhenotypeSplit
            },
            "matching": data.matching,
            "gates": collection_gates,
            "episodes": data.episode_rows,
        },
        "training": {
            "seed": MODEL_SEED,
            "updates_per_model": TRAINING_UPDATES,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "feature_normalization": "training phenotypes only",
            "target_normalization": "training phenotypes only",
            "trainable_parameters": {
                "latest_estimator": trainable_parameter_count(latest_model),
                "sequential_estimator": trainable_parameter_count(sequential_model),
            },
            "latest_estimator": latest_training,
            "sequential_estimator": sequential_training,
        },
        "metrics": metrics,
        "action_permutation": permutation_results,
        "comparison": comparison,
        "response_signal_supported": response_signal_supported,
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
                "episode_count": report["collection"]["episode_count"],
                "sample_count": report["collection"]["sample_count"],
                "collection_gates": collection_gates,
                "comparison": comparison,
                "metrics": {
                    split: metrics[split]
                    for split in (PhenotypeSplit.VALIDATION.value, PhenotypeSplit.TEST.value)
                },
                "action_permutation": permutation_results,
                "response_signal_supported": response_signal_supported,
                "report": str(REPORT_PATH),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
