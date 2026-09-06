"""Compare single-frame and ordered-history patient-capacity estimators."""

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
    FeedForwardCapacityEstimator,
    RESPONSE_BLOCKS,
    SequentialCapacityEstimator,
    cyclic_residual_schedule,
    regression_metrics,
    trainable_parameter_count,
)
from v10_candidates.patient_phenotypes import (
    PhenotypeSplit,
    build_joint_capacity_phenotypes,
)
from v10_env.behavior import BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.complete_session import decision_repeat_steps


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"
CONTRACT_PATH = ROOT / "docs" / "V10_PATIENT_CONTEXT_SEQUENCE_AUDIT_CONTRACT.md"
PHENOTYPE_PATH = ROOT / "src" / "v10_candidates" / "patient_phenotypes.py"
SEQUENCE_MODULE_PATH = (
    ROOT / "src" / "v10_candidates" / "patient_context_sequence.py"
)
REPORT_PATH = ROOT / "reports" / "E0_PATIENT_CONTEXT_SEQUENCE_AUDIT.json"
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
PERIODS = (8.0, 11.0)
ROOT_REPLICATES = 2
MODEL_SEED = 4701
TRAINING_UPDATES = 1000
BATCH_SIZE = 64
LEARNING_RATE = 1.0e-3


@dataclass(frozen=True)
class CollectedData:
    sequences: np.ndarray
    targets: np.ndarray
    splits: np.ndarray
    phenotype_names: np.ndarray
    root_indices: np.ndarray
    run_indices: np.ndarray
    episode_rows: list[dict[str, Any]]
    matching: dict[str, Any]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _root_conditions() -> list[tuple[float, float, int]]:
    return [
        (period, phase, replicate)
        for replicate in range(ROOT_REPLICATES)
        for period in PERIODS
        for phase in PHASES
    ]


def _collect(base: V10EnvConfig) -> CollectedData:
    if not np.isclose(base.episode_seconds, 25.0):
        raise ValueError("sequence audit requires complete 25 second episodes")
    repeat_steps = decision_repeat_steps(base)
    phenotypes = build_joint_capacity_phenotypes()
    sequences: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    splits: list[str] = []
    phenotype_names: list[str] = []
    root_indices: list[int] = []
    run_indices: list[int] = []
    episode_rows: list[dict[str, Any]] = []
    root_match_records: dict[int, list[dict[str, Any]]] = {}

    for root_index, (period, phase, replicate) in enumerate(_root_conditions()):
        root_seed = 2026080500 + root_index
        residual_schedule = cyclic_residual_schedule(root_index)
        root_match_records[root_index] = []
        for phenotype in phenotypes:
            config = phenotype.apply(base)
            env = V10AssistEnv(config, seed=root_seed)
            observation, info = env.reset(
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
            physical_steps = 0
            numerical_failure = False
            robot_force_limited = False
            early_end = False
            reached_action_errors: list[float] = []
            try:
                for run_index, residual in enumerate(residual_schedule):
                    action = env.action_contract.residual_to_normalized([residual]).astype(
                        np.float32
                    )
                    block_observations: list[np.ndarray] = []
                    for block_index in range(ACTION_RUN_BLOCKS):
                        for _ in range(repeat_steps):
                            observation, reward, terminated, truncated, info = env.step(action)
                            physical_steps += 1
                            numerical_failure = numerical_failure or not bool(
                                np.all(np.isfinite(observation))
                                and np.isfinite(float(reward))
                            )
                            robot_force_limited = robot_force_limited or bool(
                                info["robot_force_limited"]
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
                        reached_action_errors.append(
                            abs(float(block_observation[-1]) - float(action[0]))
                        )
                        block_observations.append(block_observation)
                    sequence = np.stack(block_observations[-RESPONSE_BLOCKS:], axis=0)
                    sequences.append(sequence)
                    targets.append(phenotype.capacity_fractions)
                    splits.append(phenotype.split.value)
                    phenotype_names.append(phenotype.name)
                    root_indices.append(root_index)
                    run_indices.append(run_index)
            finally:
                env.close()

            episode_rows.append(
                {
                    "root_index": root_index,
                    "root_seed": root_seed,
                    "replicate": replicate,
                    "period_seconds": period,
                    "phase_rad": phase,
                    "phenotype": phenotype.name,
                    "split": phenotype.split.value,
                    "capacity_fractions": phenotype.capacity_fractions.tolist(),
                    "gaze_source_sequence_index": gaze_source,
                    "gaze_source_start_index": gaze_start,
                    "physical_steps": physical_steps,
                    "sample_count": len(residual_schedule),
                    "action_schedule_residual": list(residual_schedule),
                    "max_reached_action_error": float(max(reached_action_errors)),
                    "all_finite": not numerical_failure,
                    "robot_force_limited": robot_force_limited,
                    "early_end": early_end,
                }
            )
            root_match_records[root_index].append(
                {
                    "phenotype": phenotype.name,
                    "initial_observation": initial_observation,
                    "gaze_source": gaze_source,
                    "gaze_start": gaze_start,
                    "action_schedule": residual_schedule,
                }
            )

    initial_mismatch = 0.0
    gaze_mismatch_count = 0
    action_mismatch_count = 0
    for records in root_match_records.values():
        reference = records[0]
        for record in records[1:]:
            initial_mismatch = max(
                initial_mismatch,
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
        sequences=np.asarray(sequences, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        splits=np.asarray(splits),
        phenotype_names=np.asarray(phenotype_names),
        root_indices=np.asarray(root_indices, dtype=np.int64),
        run_indices=np.asarray(run_indices, dtype=np.int64),
        episode_rows=episode_rows,
        matching={
            "max_initial_observation_difference": initial_mismatch,
            "gaze_source_or_start_mismatch_count": gaze_mismatch_count,
            "action_schedule_mismatch_count": action_mismatch_count,
        },
    )


def _fit_model(
    model: nn.Module,
    inputs: np.ndarray,
    normalized_targets: np.ndarray,
    batch_indices: np.ndarray,
) -> dict[str, Any]:
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(normalized_targets, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses: list[float] = []
    for indices in batch_indices:
        prediction = model(x[indices])
        loss = nn.functional.mse_loss(prediction, y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not np.isfinite(float(loss.detach())) or not np.isfinite(gradient_norm):
            raise RuntimeError("non-finite auxiliary-estimator training state")
        optimizer.step()
        losses.append(float(loss.detach()))
    return {
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "minimum_loss": min(losses),
        "final_preclip_gradient_norm": gradient_norm,
    }


def _predict(
    model: nn.Module,
    inputs: np.ndarray,
    target_mean: np.ndarray,
    target_std: np.ndarray,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        normalized = model(torch.as_tensor(inputs, dtype=torch.float32)).numpy()
    return normalized * target_std + target_mean


def _all_metrics(
    data: CollectedData,
    predictions: dict[str, np.ndarray],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for split in PhenotypeSplit:
        mask = data.splits == split.value
        metrics[split.value] = {
            name: regression_metrics(data.targets[mask], values[mask])
            for name, values in predictions.items()
        }
        metrics[split.value]["per_phenotype"] = {}
        for phenotype in sorted(set(data.phenotype_names[mask].tolist())):
            phenotype_mask = mask & (data.phenotype_names == phenotype)
            metrics[split.value]["per_phenotype"][phenotype] = {
                name: regression_metrics(
                    data.targets[phenotype_mask], values[phenotype_mask]
                )
                for name, values in predictions.items()
            }
    return metrics


def _strict_metric_win(
    candidate: dict[str, Any],
    comparator: dict[str, Any],
) -> bool:
    groups = [candidate["overall"]]
    groups.extend(candidate["joints"].values())
    comparator_groups = [comparator["overall"]]
    comparator_groups.extend(comparator["joints"].values())
    return all(
        left[metric] < right[metric]
        for left, right in zip(groups, comparator_groups)
        for metric in ("rmse", "mae")
    )


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)

    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    data = _collect(base)
    train_mask = data.splits == PhenotypeSplit.TRAIN.value
    train_sequences = data.sequences[train_mask]
    feature_mean = train_sequences.reshape(-1, train_sequences.shape[-1]).mean(axis=0)
    feature_std = train_sequences.reshape(-1, train_sequences.shape[-1]).std(axis=0)
    feature_std = np.where(feature_std > 1.0e-6, feature_std, 1.0).astype(np.float32)
    standardized_sequences = (data.sequences - feature_mean) / feature_std
    latest_observations = standardized_sequences[:, -1, :]

    target_mean = data.targets[train_mask].mean(axis=0)
    target_std = data.targets[train_mask].std(axis=0)
    normalized_targets = (data.targets[train_mask] - target_mean) / target_std
    train_indices = np.flatnonzero(train_mask)
    rng = np.random.default_rng(MODEL_SEED)
    local_batches = rng.integers(
        0,
        train_indices.size,
        size=(TRAINING_UPDATES, BATCH_SIZE),
    )

    torch.manual_seed(MODEL_SEED)
    feedforward = FeedForwardCapacityEstimator(data.sequences.shape[-1])
    feedforward_training = _fit_model(
        feedforward,
        latest_observations[train_mask],
        normalized_targets,
        local_batches,
    )
    torch.manual_seed(MODEL_SEED)
    sequential = SequentialCapacityEstimator(data.sequences.shape[-1])
    sequential_training = _fit_model(
        sequential,
        standardized_sequences[train_mask],
        normalized_targets,
        local_batches,
    )

    predictions = {
        "constant_training_mean": np.broadcast_to(target_mean, data.targets.shape),
        "feedforward_latest": _predict(
            feedforward, latest_observations, target_mean, target_std
        ),
        "sequential_four_block": _predict(
            sequential, standardized_sequences, target_mean, target_std
        ),
    }
    metrics = _all_metrics(data, predictions)
    comparison_gates: dict[str, bool] = {}
    for split in (PhenotypeSplit.VALIDATION.value, PhenotypeSplit.TEST.value):
        candidate = metrics[split]["sequential_four_block"]
        comparison_gates[f"{split}_beats_feedforward_all_metrics"] = _strict_metric_win(
            candidate, metrics[split]["feedforward_latest"]
        )
        comparison_gates[f"{split}_beats_constant_all_metrics"] = _strict_metric_win(
            candidate, metrics[split]["constant_training_mean"]
        )

    collection_gates = {
        "all_episodes_complete": all(
            row["physical_steps"] == base.max_steps and not row["early_end"]
            for row in data.episode_rows
        ),
        "all_finite": all(row["all_finite"] for row in data.episode_rows),
        "no_robot_force_limit": not any(
            row["robot_force_limited"] for row in data.episode_rows
        ),
        "actions_reached_before_response": max(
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
    promote_temporal_context = all(collection_gates.values()) and all(
        comparison_gates.values()
    )
    report = {
        "scope": "isolated feedforward-versus-sequential patient-context audit",
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "contract": str(CONTRACT_PATH.resolve()),
        "optimizer_steps": {
            "feedforward": TRAINING_UPDATES,
            "sequential": TRAINING_UPDATES,
            "critic": 0,
            "actor": 0,
            "sac": 0,
        },
        "simulator_steps": int(sum(row["physical_steps"] for row in data.episode_rows)),
        "collection": {
            "complete_episode_seconds": base.episode_seconds,
            "episode_count": len(data.episode_rows),
            "matched_root_count": len(_root_conditions()),
            "samples_per_episode": 10,
            "sample_count": int(data.sequences.shape[0]),
            "sequence_shape": list(data.sequences.shape[1:]),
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
            "optimizer": "Adam",
            "loss": "training-normalized capacity MSE",
            "gradient_clip_norm": 1.0,
            "feature_normalization_source": "training phenotypes only",
            "target_normalization_source": "training phenotypes only",
            "trainable_parameters": {
                "feedforward": trainable_parameter_count(feedforward),
                "sequential": trainable_parameter_count(sequential),
            },
            "feedforward": feedforward_training,
            "sequential": sequential_training,
        },
        "metrics": metrics,
        "comparison_gates": comparison_gates,
        "promote_temporal_context": promote_temporal_context,
        "next_step": (
            "consider a separately approved learner-facing context contract"
            if promote_temporal_context
            else "stop before Critic, Actor, replay, or SAC; two-second context did not pass"
        ),
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(CONTRACT_PATH.resolve()): _sha256(CONTRACT_PATH),
            str(PHENOTYPE_PATH.resolve()): _sha256(PHENOTYPE_PATH),
            str(SEQUENCE_MODULE_PATH.resolve()): _sha256(SEQUENCE_MODULE_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    summary = {
        "episode_count": report["collection"]["episode_count"],
        "sample_count": report["collection"]["sample_count"],
        "collection_gates": collection_gates,
        "comparison_gates": comparison_gates,
        "validation": metrics["validation"],
        "test": metrics["test"],
        "promote_temporal_context": promote_temporal_context,
        "report": str(REPORT_PATH),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
