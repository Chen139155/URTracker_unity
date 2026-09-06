"""Collect same-history branches and validate reward/cost Critics."""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_dk120_nine_case_closed_loop_smoke_v10 as smoke  # noqa: E402
import collect_dk120_formal_72_episode_dataset_v10 as formal  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.paired_dual_critic import (  # noqa: E402
    fit_paired_recurrent_twin_critic,
    predict_twin_values,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
FORMAL_DATASET = formal.DATASET
FORMAL_REPORT = formal.REPORT
BRANCH_DATASET = ROOT / "reports" / "E1_DK120_FORMAL_PAIRED_BRANCH_DATASET.npz"
COLLECTION_REPORT = ROOT / "reports" / "E1_DK120_FORMAL_PAIRED_BRANCH_COLLECTION.json"
TRAINING_REPORT = ROOT / "reports" / "E1_DK120_FORMAL_PAIRED_DUAL_CRITIC.json"
MODEL = ROOT / "reports" / "E1_DK120_FORMAL_PAIRED_DUAL_CRITIC.model.pt"
CHECKPOINT_DECISION = 30
UPDATES = 1500
LEARNING_RATE = 3e-4
REWARD_SEED = 2026080742
COST_SEED = 2026080743
SPLIT_GROUP_COUNTS = {"train": 6, "validation": 1, "test": 1}
GAZE_PARTITIONS = {
    "train": frozenset(range(48)),
    "validation": frozenset(range(48, 56)),
    "test": frozenset(range(56, 64)),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def _split_by_group(group_id: int) -> str:
    offset = int(group_id) - 3001
    if 0 <= offset < 6:
        return "train"
    if offset == 6:
        return "validation"
    if offset == 7:
        return "test"
    raise ValueError(f"unexpected scenario group {group_id}")


def _normalized_schedule(
    contract: ActionContract,
    residual_grid: np.ndarray,
    *,
    episode_index: int,
    decision_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    residuals = smoke._balanced_schedule(
        residual_grid,
        episode_index=episode_index,
        decision_count=decision_count,
    )
    normalized = np.stack(
        [
            contract.residual_to_normalized([value]).astype(np.float32)
            for value in residuals
        ]
    )
    return residuals, normalized


def _aligned_previous_actions(commands: np.ndarray) -> np.ndarray:
    result = np.zeros((len(commands) + 1, commands.shape[1]), dtype=np.float32)
    result[1:] = np.asarray(commands, dtype=np.float32)
    return result


def _run_branch(
    checkpoint_env: Any,
    candidate_action: np.ndarray,
    continuation_actions: np.ndarray,
    *,
    config: V10EnvConfig,
    allowed_sources: frozenset[int],
) -> dict[str, Any]:
    branch = copy.deepcopy(checkpoint_env)
    actions = np.concatenate(
        [np.asarray(candidate_action, dtype=np.float32)[None, :], continuation_actions],
        axis=0,
    )
    macro_gamma = config.reward_discount_gamma ** decision_repeat_steps(config)
    macro_discount = 1.0
    total_return = 0.0
    tracking_cost = 0.0
    time_above_20 = 0.0
    time_above_50 = 0.0
    robot_impulse = 0.0
    robot_force_limit_count = 0
    numerical_failure_count = 0
    physical_step_count = 0
    source_violation_count = 0
    source_values: set[int] = set()
    errors: list[float] = []
    terminated = False
    truncated = False
    try:
        for action in actions:
            micro_discount = 1.0
            macro_reward = 0.0
            for _ in range(decision_repeat_steps(config)):
                _, reward, terminated, truncated, info = branch.env.step(action)
                macro_reward += micro_discount * float(reward)
                micro_discount *= config.reward_discount_gamma
                error = float(info["raw_observation"]["e_current_m"])
                force = float(
                    np.linalg.norm(
                        np.asarray(info["robot_command_force_n"], dtype=np.float64)
                    )
                )
                source = int(info["gaze_source_sequence_index"])
                source_values.add(source)
                source_violation_count += int(source not in allowed_sources)
                errors.append(error)
                tracking_cost += max(error - 0.020, 0.0) * config.outer_dt
                time_above_20 += float(error > 0.020) * config.outer_dt
                time_above_50 += float(error > 0.050) * config.outer_dt
                robot_impulse += force * config.outer_dt
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                numerical_failure_count += int(bool(terminated))
                physical_step_count += 1
                if terminated or truncated:
                    break
            total_return += macro_discount * macro_reward
            macro_discount *= macro_gamma
            if terminated or truncated:
                break
    finally:
        branch.close()
    expected_steps = len(actions) * decision_repeat_steps(config)
    values = np.asarray(errors, dtype=np.float64)
    return {
        "discounted_return": float(total_return),
        "tracking_cost_m_s": float(tracking_cost),
        "time_above_20mm_seconds": float(time_above_20),
        "time_above_50mm_seconds": float(time_above_50),
        "robot_force_impulse_n_s": float(robot_impulse),
        "mean_tracking_error_m": float(np.mean(values)),
        "maximum_tracking_error_m": float(np.max(values)),
        "physical_step_count": int(physical_step_count),
        "complete": bool(
            truncated
            and not terminated
            and physical_step_count == expected_steps
        ),
        "all_finite": bool(
            np.all(np.isfinite(values))
            and np.isfinite(total_return)
            and np.isfinite(tracking_cost)
            and np.isfinite(robot_impulse)
        ),
        "numerical_failure_count": int(numerical_failure_count),
        "robot_force_limit_count": int(robot_force_limit_count),
        "source_violation_count": int(source_violation_count),
        "source_indices": sorted(source_values),
    }


def _collect(
    config: V10EnvConfig,
    formal_arrays: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    scenarios = pilot._training_scenarios()
    residual_grid = np.asarray(
        ActionContract(config.action_profile).calibration_residual_grid,
        dtype=np.float64,
    )
    decision_count = decisions_per_episode(config)
    history_observations: list[np.ndarray] = []
    history_previous_actions: list[np.ndarray] = []
    candidates: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    outcomes: list[list[dict[str, Any]]] = []
    formal_prefix_failures = 0
    for scenario in scenarios:
        split = _split_by_group(scenario.group_id)
        allowed_sources = GAZE_PARTITIONS[split]
        env = make_action_conditioned_complete_session_env(
            config,
            scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
            scenarios=(scenario,),
            allowed_gaze_trials=set(allowed_sources),
        )
        try:
            observation, reset_info = env.reset(seed=pilot.TRAIN_SCHEDULER_SEED)
            observations = [np.asarray(observation, dtype=np.float32)]
            _, normalized_schedule = _normalized_schedule(
                env.action_contract,
                residual_grid,
                episode_index=scenario.scenario_id,
                decision_count=decision_count,
            )
            commands: list[np.ndarray] = []
            for decision in range(CHECKPOINT_DECISION):
                action = normalized_schedule[decision]
                observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    raise RuntimeError(
                        f"scenario {scenario.scenario_id} prefix ended early"
                    )
                commands.append(action.copy())
                observations.append(np.asarray(observation, dtype=np.float32))
            observation_array = np.stack(observations)
            command_array = np.stack(commands)
            previous_array = _aligned_previous_actions(command_array)
            if split == "train":
                expected_observations = formal_arrays["observations"][
                    scenario.scenario_id, : CHECKPOINT_DECISION + 1
                ].astype(np.float32)
                expected_commands = formal_arrays["commanded_normalized_actions"][
                    scenario.scenario_id, :CHECKPOINT_DECISION
                ].astype(np.float32)
                formal_prefix_failures += int(
                    not np.array_equal(observation_array, expected_observations)
                    or not np.array_equal(command_array, expected_commands)
                )
            candidate_actions = np.stack(
                [
                    env.action_contract.residual_to_normalized([value]).astype(
                        np.float32
                    )
                    for value in residual_grid
                ]
            )
            continuation = normalized_schedule[CHECKPOINT_DECISION + 1 :]
            branch_rows = [
                _run_branch(
                    env,
                    candidate,
                    continuation,
                    config=config,
                    allowed_sources=allowed_sources,
                )
                for candidate in candidate_actions
            ]
            history_observations.append(observation_array)
            history_previous_actions.append(previous_array)
            candidates.append(candidate_actions)
            outcomes.append(branch_rows)
            metadata.append(
                {
                    "scenario_id": int(scenario.scenario_id),
                    "scenario_group_id": int(scenario.group_id),
                    "split": split,
                    "ability": float(scenario.ability),
                    "response_branch": str(scenario.response_branch),
                    "initial_phase_rad": float(scenario.initial_phase_rad),
                    "trajectory_period_seconds": float(
                        scenario.trajectory_period_seconds
                    ),
                    "episode_seed": int(reset_info["training_episode_seed"]),
                    "gaze_source_sequence_index": int(
                        reset_info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        reset_info["training_gaze_source_start_index"]
                    ),
                }
            )
        finally:
            env.close()
    arrays: dict[str, np.ndarray] = {
        "history_observations": np.stack(history_observations),
        "history_previous_actions": np.stack(history_previous_actions),
        "history_lengths": np.full(
            len(history_observations), CHECKPOINT_DECISION + 1, dtype=np.int64
        ),
        "candidate_normalized_actions": np.stack(candidates),
        "candidate_residuals": np.broadcast_to(
            residual_grid[None, :], (len(metadata), len(residual_grid))
        ).copy(),
        "scenario_ids": np.asarray(
            [row["scenario_id"] for row in metadata], dtype=np.int64
        ),
        "scenario_group_ids": np.asarray(
            [row["scenario_group_id"] for row in metadata], dtype=np.int64
        ),
        "splits": np.asarray([row["split"] for row in metadata]),
        "abilities": np.asarray(
            [row["ability"] for row in metadata], dtype=np.float64
        ),
        "response_branches": np.asarray(
            [row["response_branch"] for row in metadata]
        ),
        "checkpoint_decisions": np.full(
            len(metadata), CHECKPOINT_DECISION, dtype=np.int64
        ),
    }
    metric_names = (
        "discounted_return",
        "tracking_cost_m_s",
        "time_above_20mm_seconds",
        "time_above_50mm_seconds",
        "robot_force_impulse_n_s",
        "mean_tracking_error_m",
        "maximum_tracking_error_m",
    )
    for name in metric_names:
        arrays[name] = np.asarray(
            [[row[name] for row in branches] for branches in outcomes],
            dtype=np.float64,
        )
    flat = [row for branches in outcomes for row in branches]
    integrity = {
        "history_count": len(metadata),
        "branch_count": len(flat),
        "complete_branch_count": int(sum(row["complete"] for row in flat)),
        "finite_branch_count": int(sum(row["all_finite"] for row in flat)),
        "numerical_failure_count": int(
            sum(row["numerical_failure_count"] for row in flat)
        ),
        "robot_force_limit_count": int(
            sum(row["robot_force_limit_count"] for row in flat)
        ),
        "source_violation_count": int(
            sum(row["source_violation_count"] for row in flat)
        ),
        "formal_training_prefix_failure_count": int(formal_prefix_failures),
        "split_history_counts": {
            split: int(np.sum(arrays["splits"] == split))
            for split in GAZE_PARTITIONS
        },
    }
    return arrays, metadata, integrity


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and np.isclose(
            values[order[stop]], values[order[start]], rtol=0.0, atol=1e-12
        ):
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = _rankdata(left)
    right_rank = _rankdata(right)
    if np.std(left_rank) <= 1e-12 or np.std(right_rank) <= 1e-12:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _selection_summary(
    scores: np.ndarray,
    objective: np.ndarray,
    residuals: np.ndarray,
) -> dict[str, Any]:
    selected = np.argmax(scores, axis=1)
    rows = np.arange(len(scores))
    shared = int(np.argmax(np.mean(objective, axis=0)))
    selected_values = objective[rows, selected]
    shared_values = objective[:, shared]
    random_values = np.mean(objective, axis=1)
    best_values = np.max(objective, axis=1)
    correlations = [
        _spearman(scores[index], objective[index]) for index in range(len(scores))
    ]
    return {
        "mean_action_order_correlation": float(np.mean(correlations)),
        "selected_gain_over_uniform_random": float(
            np.mean(selected_values - random_values)
        ),
        "selected_gain_over_best_shared": float(
            np.mean(selected_values - shared_values)
        ),
        "selected_mean_regret": float(np.mean(best_values - selected_values)),
        "exact_best_fraction": float(
            np.mean(selected == np.argmax(objective, axis=1))
        ),
        "best_shared_residual": float(residuals[shared]),
        "selected_residual_counts": {
            str(float(value)): int(np.sum(selected == index))
            for index, value in enumerate(residuals)
        },
    }


def _fit_and_evaluate(
    arrays: dict[str, np.ndarray],
    outcomes: np.ndarray,
    *,
    higher_is_better: bool,
    seed: int,
    cost_pessimism: bool,
) -> tuple[dict[str, Any], Any]:
    training = np.flatnonzero(arrays["splits"] == "train")
    target_mean = float(np.mean(outcomes[training]))
    target_std = float(np.std(outcomes[training]))
    if target_std <= 1e-12:
        raise RuntimeError("Critic target has no training variation")
    targets = ((outcomes - target_mean) / target_std).astype(np.float32)
    fit = fit_paired_recurrent_twin_critic(
        arrays["history_observations"],
        arrays["history_previous_actions"],
        arrays["history_lengths"],
        arrays["candidate_normalized_actions"],
        targets,
        train_indices=training,
        seed=seed,
        updates=UPDATES,
        learning_rate=LEARNING_RATE,
    )
    summaries: dict[str, Any] = {}
    for split in ("validation", "test"):
        indices = np.flatnonzero(arrays["splits"] == split)
        first, second, minimum = predict_twin_values(
            fit.model,
            arrays["history_observations"],
            arrays["history_previous_actions"],
            arrays["history_lengths"],
            arrays["candidate_normalized_actions"],
            indices=indices,
        )
        if cost_pessimism:
            prediction = np.maximum(first, second) * target_std + target_mean
            scores = -prediction
        else:
            prediction = minimum * target_std + target_mean
            scores = prediction
        measured = outcomes[indices]
        objective = measured if higher_is_better else -measured
        summaries[split] = _selection_summary(
            scores,
            objective,
            arrays["candidate_residuals"][indices[0]],
        )
        summaries[split]["first_twin_action_order_correlation"] = float(
            np.mean(
                [
                    _spearman(
                        first[row] if higher_is_better else -first[row],
                        objective[row],
                    )
                    for row in range(len(indices))
                ]
            )
        )
        summaries[split]["second_twin_action_order_correlation"] = float(
            np.mean(
                [
                    _spearman(
                        second[row] if higher_is_better else -second[row],
                        objective[row],
                    )
                    for row in range(len(indices))
                ]
            )
        )
    summary = {
        "target_mean": target_mean,
        "target_std": target_std,
        "fit": {
            "initial_loss": fit.initial_loss,
            "final_loss": fit.final_loss,
            "maximum_parameter_change": fit.maximum_parameter_change,
            "all_finite": fit.all_finite,
        },
        **summaries,
    }
    return summary, fit.model


def _critic_gates(summary: dict[str, Any]) -> dict[str, bool]:
    fit = summary["fit"]
    gates = {
        "fit_finite_changed_and_loss_decreased": bool(
            fit["all_finite"]
            and fit["maximum_parameter_change"] > 0.0
            and fit["final_loss"] < fit["initial_loss"]
        )
    }
    for split in ("validation", "test"):
        row = summary[split]
        gates[f"{split}_both_twins_rank_actions_positive"] = bool(
            row["first_twin_action_order_correlation"] > 0.0
            and row["second_twin_action_order_correlation"] > 0.0
        )
        gates[f"{split}_selection_beats_uniform_random"] = bool(
            row["selected_gain_over_uniform_random"] > 0.0
        )
        gates[f"{split}_selection_beats_best_shared"] = bool(
            row["selected_gain_over_best_shared"] > 0.0
        )
    return gates


def run() -> dict[str, Any]:
    if TRAINING_REPORT.exists() or MODEL.exists():
        raise FileExistsError("current-contract dual-Critic artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    formal_report = json.loads(FORMAL_REPORT.read_text(encoding="utf-8"))
    if (
        not formal_report.get("all_gates_passed")
        or _sha256(FORMAL_DATASET) != formal_report.get("dataset_sha256")
    ):
        raise RuntimeError("formal 72-episode dataset is not eligible")
    config = V10EnvConfig.from_yaml(CONFIG)
    if BRANCH_DATASET.exists() != COLLECTION_REPORT.exists():
        raise RuntimeError("branch dataset/report pair is incomplete")
    if not BRANCH_DATASET.exists():
        formal_arrays = _load_npz(FORMAL_DATASET)
        arrays, metadata, integrity = _collect(config, formal_arrays)
        residuals = arrays["candidate_residuals"][0]
        collection_integrity_gates = {
            "current_configuration_and_contract_exact": (
                CONFIGURATION_REVISION == "V10-R20260807-03"
                and OBSERVATION_CONTRACT_VERSION
                == "1.0-immediate-task-frame-observable"
                and ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated"
                and config.action_profile == "k_coupled_d_fixed_m_dk_m080_p120"
            ),
            "exact_72_histories_and_576_branches": (
                integrity["history_count"] == 72
                and integrity["branch_count"] == 576
                and integrity["complete_branch_count"] == 576
                and integrity["finite_branch_count"] == 576
            ),
            "exact_split_history_counts": integrity["split_history_counts"]
            == {"train": 54, "validation": 9, "test": 9},
            "formal_training_prefixes_reproduced": integrity[
                "formal_training_prefix_failure_count"
            ]
            == 0,
            "gaze_sources_stay_in_split": integrity["source_violation_count"] == 0,
            "zero_numerical_failures": integrity["numerical_failure_count"] == 0,
            "zero_robot_force_limits": integrity["robot_force_limit_count"] == 0,
            "all_eight_actions_present": bool(
                np.array_equal(
                    residuals,
                    np.asarray(
                        ActionContract(config.action_profile).calibration_residual_grid,
                        dtype=np.float64,
                    ),
                )
            ),
            "zero_network_updates": True,
        }
        action_signal = {
            "histories_with_reward_action_variation": int(
                np.sum(np.ptp(arrays["discounted_return"], axis=1) > 1e-12)
            ),
            "histories_with_tracking_cost_action_variation": int(
                np.sum(np.ptp(arrays["tracking_cost_m_s"], axis=1) > 1e-12)
            ),
            "total_histories": int(arrays["discounted_return"].shape[0]),
            "reward_global_action_variation": bool(
                np.ptp(arrays["discounted_return"]) > 1e-12
            ),
            "tracking_cost_global_action_variation": bool(
                np.ptp(arrays["tracking_cost_m_s"]) > 1e-12
            ),
        }
        if not all(collection_integrity_gates.values()):
            failed = [
                name
                for name, value in collection_integrity_gates.items()
                if not value
            ]
            raise RuntimeError(f"paired branch collection gates failed: {failed}")
        np.savez_compressed(BRANCH_DATASET, **arrays)
        collection = {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "action_contract": ACTION_CONTRACT_VERSION,
            "created_at": datetime.now().astimezone().isoformat(),
            "scope": "72 same-history eight-action full-continuation branches",
            "checkpoint_decision": CHECKPOINT_DECISION,
            "checkpoint_time_seconds": CHECKPOINT_DECISION * 0.5,
            "network_updates": 0,
            "metadata": metadata,
            "integrity": integrity,
            "gates": collection_integrity_gates,
            "action_signal_diagnostic": action_signal,
            "all_gates_passed": True,
            "dataset": str(BRANCH_DATASET.resolve()),
            "dataset_sha256": _sha256(BRANCH_DATASET),
            "source_hashes": {
                str(path.resolve()): _sha256(path)
                for path in (
                    CONFIG,
                    FORMAL_DATASET,
                    FORMAL_REPORT,
                    Path(__file__),
                    ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                )
            },
        }
        COLLECTION_REPORT.write_text(
            json.dumps(collection, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
    else:
        collection = json.loads(COLLECTION_REPORT.read_text(encoding="utf-8"))
        if (
            not collection.get("all_gates_passed")
            or _sha256(BRANCH_DATASET) != collection.get("dataset_sha256")
        ):
            raise RuntimeError("existing paired branch collection is not eligible")
    arrays = _load_npz(BRANCH_DATASET)
    reward_summary, reward_model = _fit_and_evaluate(
        arrays,
        arrays["discounted_return"],
        higher_is_better=True,
        seed=REWARD_SEED,
        cost_pessimism=False,
    )
    cost_summary, cost_model = _fit_and_evaluate(
        arrays,
        arrays["tracking_cost_m_s"],
        higher_is_better=False,
        seed=COST_SEED,
        cost_pessimism=True,
    )
    reward_gates = _critic_gates(reward_summary)
    cost_gates = _critic_gates(cost_summary)
    all_gates = bool(all(reward_gates.values()) and all(cost_gates.values()))
    if all_gates:
        torch.save(
            {
                "reward_critic": reward_model.state_dict(),
                "tracking_cost_critic": cost_model.state_dict(),
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "source_dataset_sha256": _sha256(BRANCH_DATASET),
            },
            MODEL,
        )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "absolute remaining-return and tracking-cost recurrent twin Critics",
        "branch_collection_report": str(COLLECTION_REPORT.resolve()),
        "branch_dataset": str(BRANCH_DATASET.resolve()),
        "branch_dataset_sha256": _sha256(BRANCH_DATASET),
        "actor_updates": 0,
        "sac_updates": 0,
        "training_contract": {
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "train_groups": [3001, 3002, 3003, 3004, 3005, 3006],
            "validation_group": 3007,
            "test_group": 3008,
            "targets": ["discounted_return", "tracking_cost_m_s"],
            "target_centering": "global training mean/std; absolute value retained",
        },
        "reward_critic": reward_summary,
        "tracking_cost_critic": cost_summary,
        "reward_gates": reward_gates,
        "tracking_cost_gates": cost_gates,
        "all_gates_passed": all_gates,
        "failed_gates": [
            f"reward:{name}" for name, value in reward_gates.items() if not value
        ]
        + [
            f"tracking_cost:{name}"
            for name, value in cost_gates.items()
            if not value
        ],
        "model_retained": MODEL.exists(),
        "sac_integration_authorized": all_gates,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONFIG,
                BRANCH_DATASET,
                COLLECTION_REPORT,
                ROOT / "src" / "v10_candidates" / "paired_dual_critic.py",
                Path(__file__),
            )
        },
    }
    TRAINING_REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    result = run()
    print(
        json.dumps(
            {
                "all_gates_passed": result["all_gates_passed"],
                "failed_gates": result["failed_gates"],
                "collection_report": str(COLLECTION_REPORT),
                "training_report": str(TRAINING_REPORT),
                "model_retained": result["model_retained"],
                "sac_integration_authorized": result["sac_integration_authorized"],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if result["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
