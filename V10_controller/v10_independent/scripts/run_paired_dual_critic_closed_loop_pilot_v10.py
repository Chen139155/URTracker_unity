"""Collect paired branch costs and train the approved reward/cost Critics."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_balanced_two_epoch_policy_history_v10 as history_audit  # noqa: E402
import diagnose_action_conditioned_recurrent_learner_v10 as learner_diag  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
import train_robust_balanced_recurrent_sac_pilot_v10 as robust  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.paired_dual_critic import (  # noqa: E402
    centered_action_targets,
    fit_paired_recurrent_twin_critic,
    predict_twin_values,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decision_repeat_steps  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_PAIRED_DUAL_CRITIC_CLOSED_LOOP_PILOT_CONTRACT.md"
PRIOR_REPORT = ROOT / "reports" / "E1_ROBUST_BALANCED_RECURRENT_SAC_PILOT.json"
EPOCH1_DATASET = ROOT / "reports" / "E1_ROBUST_BALANCED_RECURRENT_SAC_PILOT_EPOCH1.npz"
BRANCH_DATASET = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_BRANCH_DATASET.npz"
COLLECTION_REPORT = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_BRANCH_COLLECTION.json"
TRAINING_REPORT = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_TRAINING.json"
MODEL = ROOT / "reports" / "E1_PAIRED_DUAL_CRITIC_TRAINING.model.pt"
CONFIG = ROOT / "configs" / "v10_default.yaml"
CHECKPOINT_DECISIONS = (10, 30)
FOLDS = ((0, 4, 8), (1, 5, 6), (2, 3, 7))
UPDATES = 1500
LEARNING_RATE = 3e-4
REWARD_SEED = 2026080711
COST_SEED = 2026080712


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def _recover_robust_policy(
    config: V10EnvConfig,
    prior: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    learner, phase0_replay, phase0, phase0_arrays = robust._load_phase0(config)
    with torch.no_grad():
        learner.log_alpha.fill_(math.log(robust.INITIAL_ALPHA))
    reward_mean = float(phase0["frozen_raw_reward_mean"])
    reward_std = float(phase0["frozen_raw_reward_std"])
    first = robust._update_phase(
        learner,
        phase0_replay,
        reward_mean=reward_mean,
        reward_std=reward_std,
    )
    epoch1 = _load_npz(EPOCH1_DATASET)
    action_replay = history_audit._replay_epoch1_actor_random_stream(
        learner, epoch1
    )
    if not action_replay["all_actions_bitwise_exact"]:
        raise RuntimeError("robust policy recovery failed at epoch-one action replay")
    combined = robust._new_replay(learner, config, episode_count=144)
    for index in range(72):
        robust._add_episode(combined, phase0_arrays, index, prefix="phase0")
        robust._add_episode(combined, epoch1, index, prefix="epoch1")
    second = robust._update_phase(
        learner,
        combined,
        reward_mean=reward_mean,
        reward_std=reward_std,
    )
    old = prior["training"]
    scalar_checks = {
        "phase0_final_critic_loss": (
            first["last_100_mean_critic_loss"]
            == old["phase0_update"]["last_100_mean_critic_loss"]
        ),
        "phase0_final_actor_loss": (
            first["last_100_mean_actor_loss"]
            == old["phase0_update"]["last_100_mean_actor_loss"]
        ),
        "combined_final_critic_loss": (
            second["last_100_mean_critic_loss"]
            == old["combined_update"]["last_100_mean_critic_loss"]
        ),
        "combined_final_actor_loss": (
            second["last_100_mean_actor_loss"]
            == old["combined_update"]["last_100_mean_actor_loss"]
        ),
        "alpha_final": (
            float(learner.alpha.detach().cpu().item()) == float(old["alpha_final"])
        ),
        "phase0_sampling": first["sampling"] == old["phase0_update"]["sampling"],
        "combined_sampling": second["sampling"] == old["combined_update"]["sampling"],
    }
    return learner, {
        "epoch1_action_replay": action_replay,
        "exact_checks": scalar_checks,
        "all_exact": all(scalar_checks.values()),
        "joint_update_count": int(learner.update_count),
    }


def _run_branch(
    learner: Any,
    checkpoint_env: Any,
    actor_hidden: torch.Tensor | None,
    candidate_action: np.ndarray,
    *,
    remaining_decisions: int,
    config: V10EnvConfig,
) -> dict[str, Any]:
    branch = copy.deepcopy(checkpoint_env)
    hidden = None if actor_hidden is None else actor_hidden.detach().clone()
    previous_action = np.asarray(candidate_action, dtype=np.float32).copy()
    action = previous_action.copy()
    macro_discount = 1.0
    total_return = 0.0
    decision_count = 0
    physical_count = 0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    errors: list[float] = []
    force_norms: list[float] = []
    terminated = False
    truncated = False
    observation: np.ndarray | None = None
    try:
        while decision_count < remaining_decisions and not (terminated or truncated):
            micro_discount = 1.0
            macro_reward = 0.0
            for _ in range(decision_repeat_steps(config)):
                observation, reward, terminated, truncated, info = branch.env.step(action)
                macro_reward += micro_discount * float(reward)
                micro_discount *= config.reward_discount_gamma
                error = float(info["raw_observation"]["e_current_m"])
                force = float(
                    np.linalg.norm(
                        np.asarray(info["robot_command_force_n"], dtype=np.float64)
                    )
                )
                errors.append(error)
                force_norms.append(force)
                physical_count += 1
                numerical_failure_count += int(bool(terminated))
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                if terminated or truncated:
                    break
            total_return += macro_discount * macro_reward
            macro_discount *= learner.macro_gamma
            decision_count += 1
            if terminated or truncated:
                break
            assert observation is not None
            action, hidden = learner.deterministic_action(
                observation, previous_action, hidden
            )
            previous_action = action.copy()
    finally:
        branch.close()
    errors_array = np.asarray(errors, dtype=np.float64)
    forces_array = np.asarray(force_norms, dtype=np.float64)
    return {
        "discounted_return": float(total_return),
        "mean_tracking_error_m": float(np.mean(errors_array)),
        "time_above_20mm_seconds": float(np.sum(errors_array > 0.02) * config.outer_dt),
        "time_above_50mm_seconds": float(np.sum(errors_array > 0.05) * config.outer_dt),
        "integrated_excess_above_20mm_m_s": float(
            np.sum(np.maximum(errors_array - 0.02, 0.0)) * config.outer_dt
        ),
        "integrated_excess_above_50mm_m_s": float(
            np.sum(np.maximum(errors_array - 0.05, 0.0)) * config.outer_dt
        ),
        "robot_force_impulse_n_s": float(np.sum(forces_array) * config.outer_dt),
        "decision_count": decision_count,
        "physical_step_count": physical_count,
        "complete": bool(
            truncated
            and not terminated
            and decision_count == remaining_decisions
            and physical_count == remaining_decisions * decision_repeat_steps(config)
        ),
        "all_finite": bool(
            np.isfinite(total_return)
            and np.all(np.isfinite(errors_array))
            and np.all(np.isfinite(forces_array))
        ),
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
    }


def _collect(
    learner: Any,
    config: V10EnvConfig,
    prior: dict[str, Any],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    residuals = np.asarray(pilot.FIXED_RESIDUAL_GRID, dtype=np.float64)
    max_history = max(CHECKPOINT_DECISIONS) + 1
    histories: list[np.ndarray] = []
    previous_histories: list[np.ndarray] = []
    lengths: list[int] = []
    candidates: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    outcome_rows: list[list[dict[str, Any]]] = []
    prior_rows = {
        (int(row["scenario_id"]), int(row["checkpoint_decision"])): row
        for row in prior["critic_rows"]
    }
    recovery_checks: list[dict[str, Any]] = []
    for scenario in learner_diag._diagnostic_scenarios():
        for checkpoint in CHECKPOINT_DECISIONS:
            env = make_action_conditioned_complete_session_env(
                config,
                scheduler_seed=learner_diag.DIAGNOSTIC_SCHEDULER_SEED,
                scenarios=(scenario,),
                allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
            )
            try:
                observation, reset_info = env.reset(
                    seed=learner_diag.DIAGNOSTIC_SCHEDULER_SEED
                )
                observations = [np.asarray(observation, dtype=np.float32)]
                commands = []
                hidden = None
                previous = np.zeros(learner.action_dim, dtype=np.float32)
                for _ in range(checkpoint):
                    action, hidden = learner.deterministic_action(
                        observation, previous, hidden
                    )
                    observation, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        raise RuntimeError("paired-Critic prefix ended early")
                    commands.append(action.copy())
                    observations.append(np.asarray(observation, dtype=np.float32))
                    previous = action
                observation_array = np.stack(observations)
                command_array = np.stack(commands)
                previous_array = learner_diag._aligned_previous_actions(
                    observation_array, command_array
                )
                _, actor_hidden = learner_diag._actor_history_actions(
                    learner, observation_array, previous_array
                )
                normalized = np.stack(
                    [
                        env.action_contract.residual_to_normalized([value]).astype(
                            np.float32
                        )
                        for value in residuals
                    ]
                )
                prior_row = prior_rows[(int(scenario.scenario_id), checkpoint)]
                critic_values = learner.critic_action_values(
                    observation_array, previous_array, normalized
                )
                recovery_checks.append(
                    {
                        "scenario_id": int(scenario.scenario_id),
                        "checkpoint_decision": checkpoint,
                        "prefix_actions_exact": bool(
                            np.array_equal(
                                command_array[:, 0],
                                np.asarray(
                                    prior_row["policy_prefix_normalized_actions"],
                                    dtype=np.float32,
                                ),
                            )
                        ),
                        "critic_values_exact": bool(
                            np.array_equal(
                                critic_values,
                                np.asarray(prior_row["critic_values"], dtype=np.float64),
                            )
                        ),
                    }
                )
                padded_observations = np.zeros(
                    (max_history, learner.observation_dim), dtype=np.float32
                )
                padded_previous = np.zeros(
                    (max_history, learner.action_dim), dtype=np.float32
                )
                padded_observations[: len(observation_array)] = observation_array
                padded_previous[: len(previous_array)] = previous_array
                histories.append(padded_observations)
                previous_histories.append(padded_previous)
                lengths.append(len(observation_array))
                candidates.append(normalized)
                metadata.append(
                    {
                        "scenario_id": int(scenario.scenario_id),
                        "ability": float(scenario.ability),
                        "response_branch": str(scenario.response_branch),
                        "checkpoint_decision": checkpoint,
                        "checkpoint_time_seconds": 0.5 * checkpoint,
                        "episode_seed": int(reset_info["training_episode_seed"]),
                        "gaze_source_sequence_index": int(
                            reset_info["training_gaze_source_sequence_index"]
                        ),
                        "gaze_source_start_index": int(
                            reset_info["training_gaze_source_start_index"]
                        ),
                    }
                )
                branch_rows = []
                for candidate in normalized:
                    branch_rows.append(
                        _run_branch(
                            learner,
                            env,
                            actor_hidden,
                            candidate,
                            remaining_decisions=50 - checkpoint,
                            config=config,
                        )
                    )
                outcome_rows.append(branch_rows)
            finally:
                env.close()
    metric_names = (
        "discounted_return",
        "mean_tracking_error_m",
        "time_above_20mm_seconds",
        "time_above_50mm_seconds",
        "integrated_excess_above_20mm_m_s",
        "integrated_excess_above_50mm_m_s",
        "robot_force_impulse_n_s",
    )
    arrays: dict[str, np.ndarray] = {
        "history_observations": np.stack(histories),
        "history_previous_actions": np.stack(previous_histories),
        "history_lengths": np.asarray(lengths, dtype=np.int64),
        "candidate_normalized_actions": np.stack(candidates),
        "candidate_residuals": np.broadcast_to(
            residuals[None, :], (len(histories), len(residuals))
        ).copy(),
        "scenario_ids": np.asarray([row["scenario_id"] for row in metadata], dtype=np.int64),
        "checkpoint_decisions": np.asarray(
            [row["checkpoint_decision"] for row in metadata], dtype=np.int64
        ),
    }
    for name in metric_names:
        arrays[name] = np.asarray(
            [[row[name] for row in branches] for branches in outcome_rows],
            dtype=np.float64,
        )
    flat = [row for branches in outcome_rows for row in branches]
    integrity = {
        "history_count": len(histories),
        "candidate_count_per_history": len(residuals),
        "branch_count": len(flat),
        "complete_branch_count": sum(int(row["complete"]) for row in flat),
        "finite_branch_count": sum(int(row["all_finite"]) for row in flat),
        "numerical_failure_count": sum(row["numerical_failure_count"] for row in flat),
        "robot_force_limit_count": sum(row["robot_force_limit_count"] for row in flat),
        "recovered_prefix_and_critic_exact": all(
            row["prefix_actions_exact"] and row["critic_values_exact"]
            for row in recovery_checks
        ),
        "recovery_checks": recovery_checks,
    }
    return arrays, metadata, integrity


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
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


def _selection_summary(scores: np.ndarray, objective: np.ndarray) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float64)
    objective = np.asarray(objective, dtype=np.float64)
    selected = np.argmax(scores, axis=1)
    row_indices = np.arange(len(scores))
    shared_index = int(np.argmax(np.mean(objective, axis=0)))
    selected_values = objective[row_indices, selected]
    shared_values = objective[:, shared_index]
    random_values = np.mean(objective, axis=1)
    best_values = np.max(objective, axis=1)
    correlations = [
        _spearman(scores[index], objective[index]) for index in range(len(scores))
    ]
    return {
        "mean_action_order_correlation": float(np.mean(correlations)),
        "selected_action_indices": selected.tolist(),
        "selected_action_counts": {
            str(index): int(np.sum(selected == index))
            for index in range(scores.shape[1])
        },
        "best_shared_action_index": shared_index,
        "selected_mean_objective": float(np.mean(selected_values)),
        "best_shared_mean_objective": float(np.mean(shared_values)),
        "uniform_random_mean_objective": float(np.mean(random_values)),
        "measured_individualized_mean_objective": float(np.mean(best_values)),
        "selected_gain_over_shared": float(np.mean(selected_values - shared_values)),
        "selected_gain_over_uniform_random": float(
            np.mean(selected_values - random_values)
        ),
        "selected_mean_regret": float(np.mean(best_values - selected_values)),
        "exact_best_fraction": float(np.mean(selected == np.argmax(objective, axis=1))),
    }


def _fit_out_of_fold(
    arrays: dict[str, np.ndarray],
    outcomes: np.ndarray,
    *,
    higher_is_better: bool,
    seed: int,
) -> tuple[dict[str, Any], Any]:
    scenario_ids = arrays["scenario_ids"]
    objective = outcomes if higher_is_better else -outcomes
    out_first = np.full_like(outcomes, np.nan, dtype=np.float64)
    out_second = np.full_like(outcomes, np.nan, dtype=np.float64)
    out_conservative = np.full_like(outcomes, np.nan, dtype=np.float64)
    fold_rows = []
    all_indices = np.arange(len(scenario_ids))
    for fold_index, patient_ids in enumerate(FOLDS):
        validation = np.flatnonzero(np.isin(scenario_ids, patient_ids))
        training = np.setdiff1d(all_indices, validation)
        train_targets, scale = centered_action_targets(
            outcomes[training], higher_is_better=higher_is_better
        )
        full_targets, _ = centered_action_targets(
            outcomes, higher_is_better=higher_is_better, scale=scale
        )
        fit = fit_paired_recurrent_twin_critic(
            arrays["history_observations"],
            arrays["history_previous_actions"],
            arrays["history_lengths"],
            arrays["candidate_normalized_actions"],
            full_targets,
            train_indices=training,
            seed=seed + fold_index,
            updates=UPDATES,
            learning_rate=LEARNING_RATE,
        )
        first, second, conservative = predict_twin_values(
            fit.model,
            arrays["history_observations"],
            arrays["history_previous_actions"],
            arrays["history_lengths"],
            arrays["candidate_normalized_actions"],
            indices=validation,
        )
        out_first[validation] = first
        out_second[validation] = second
        out_conservative[validation] = conservative
        fold_rows.append(
            {
                "fold": fold_index,
                "validation_patient_scenario_ids": list(patient_ids),
                "training_history_count": len(training),
                "validation_history_count": len(validation),
                "target_scale": scale,
                "fit": {
                    "initial_loss": fit.initial_loss,
                    "final_loss": fit.final_loss,
                    "maximum_parameter_change": fit.maximum_parameter_change,
                    "all_finite": fit.all_finite,
                },
            }
        )
    if not all(np.all(np.isfinite(values)) for values in (out_first, out_second, out_conservative)):
        raise RuntimeError("out-of-fold Critic predictions are incomplete")
    summary = {
        "folds": fold_rows,
        "first_twin": _selection_summary(out_first, objective),
        "second_twin": _selection_summary(out_second, objective),
        "conservative_twin": _selection_summary(out_conservative, objective),
    }
    final_targets, final_scale = centered_action_targets(
        outcomes, higher_is_better=higher_is_better
    )
    final_fit = fit_paired_recurrent_twin_critic(
        arrays["history_observations"],
        arrays["history_previous_actions"],
        arrays["history_lengths"],
        arrays["candidate_normalized_actions"],
        final_targets,
        train_indices=all_indices,
        seed=seed + len(FOLDS),
        updates=UPDATES,
        learning_rate=LEARNING_RATE,
    )
    summary["final_all_history_fit"] = {
        "target_scale": final_scale,
        "initial_loss": final_fit.initial_loss,
        "final_loss": final_fit.final_loss,
        "maximum_parameter_change": final_fit.maximum_parameter_change,
        "all_finite": final_fit.all_finite,
    }
    return summary, final_fit.model


def _critic_gates(summary: dict[str, Any]) -> dict[str, bool]:
    conservative = summary["conservative_twin"]
    fits = [row["fit"] for row in summary["folds"]]
    return {
        "all_folds_finite_changed_and_loss_decreased": all(
            row["all_finite"]
            and row["maximum_parameter_change"] > 0.0
            and row["final_loss"] < row["initial_loss"]
            for row in fits
        ),
        "both_twins_have_positive_action_order": (
            summary["first_twin"]["mean_action_order_correlation"] > 0.0
            and summary["second_twin"]["mean_action_order_correlation"] > 0.0
        ),
        "conservative_action_order_positive": (
            conservative["mean_action_order_correlation"] > 0.0
        ),
        "selection_beats_uniform_random": (
            conservative["selected_gain_over_uniform_random"] > 0.0
        ),
        "selection_not_worse_than_best_shared": (
            conservative["selected_gain_over_shared"] >= 0.0
        ),
    }


def run(config_path: Path = CONFIG) -> dict[str, Any]:
    if TRAINING_REPORT.exists() or MODEL.exists():
        raise FileExistsError("paired dual-Critic training artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    prior = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
    config = V10EnvConfig.from_yaml(config_path)
    if BRANCH_DATASET.exists() != COLLECTION_REPORT.exists():
        raise RuntimeError("paired branch dataset/report pair is incomplete")
    if not BRANCH_DATASET.exists():
        learner, recovery = _recover_robust_policy(config, prior)
        if not recovery["all_exact"]:
            raise RuntimeError("robust policy scalar recovery did not reproduce exactly")
        arrays, metadata, integrity = _collect(learner, config, prior)
        collection_gates = {
            "configuration_identity": (
                CONFIGURATION_REVISION == "V10-R20260806-02"
                and OBSERVATION_CONTRACT_VERSION
                == "1.0-immediate-task-frame-observable"
                and ACTION_CONTRACT_VERSION == "0.4-range-calibrated"
            ),
            "recovery_exact": recovery["all_exact"]
            and integrity["recovered_prefix_and_critic_exact"],
            "all_18_histories_collected": integrity["history_count"] == 18,
            "all_126_branches_complete": integrity["complete_branch_count"] == 126,
            "all_126_branches_finite": integrity["finite_branch_count"] == 126,
            "zero_numerical_failures": integrity["numerical_failure_count"] == 0,
            "zero_robot_force_limits": integrity["robot_force_limit_count"] == 0,
            "reward_action_variation_present": bool(
                np.all(np.ptp(arrays["discounted_return"], axis=1) > 0.0)
            ),
            "tracking_cost_action_variation_present": bool(
                np.all(
                    np.ptp(
                        arrays["integrated_excess_above_20mm_m_s"], axis=1
                    )
                    > 0.0
                )
            ),
        }
        np.savez_compressed(BRANCH_DATASET, **arrays)
        collection = {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "action_contract": ACTION_CONTRACT_VERSION,
            "created_at": datetime.now().astimezone().isoformat(),
            "scope": "same-history seven-action reward and tracking-cost collection",
            "contract": str(CONTRACT.resolve()),
            "network_updates_for_recovery_only": recovery["joint_update_count"],
            "new_training_episode_count": 0,
            "recovery": recovery,
            "history_metadata": metadata,
            "integrity": integrity,
            "gates": collection_gates,
            "all_gates_passed": all(collection_gates.values()),
            "dataset": str(BRANCH_DATASET.resolve()),
            "dataset_sha256": _sha256(BRANCH_DATASET),
            "source_hashes": {
                str(path.resolve()): _sha256(path)
                for path in (config_path, CONTRACT, PRIOR_REPORT, EPOCH1_DATASET)
            },
        }
        COLLECTION_REPORT.write_text(json.dumps(collection, indent=2), encoding="utf-8")
    else:
        collection = json.loads(COLLECTION_REPORT.read_text(encoding="utf-8"))
        if _sha256(BRANCH_DATASET) != collection["dataset_sha256"]:
            raise RuntimeError("paired branch dataset hash changed")
    if not collection["all_gates_passed"]:
        return {
            "stage": "collection",
            "all_gates_passed": False,
            "failed_gates": [
                name for name, value in collection["gates"].items() if not value
            ],
            "collection_report": str(COLLECTION_REPORT),
        }

    arrays = _load_npz(BRANCH_DATASET)
    reward_summary, reward_model = _fit_out_of_fold(
        arrays,
        arrays["discounted_return"],
        higher_is_better=True,
        seed=REWARD_SEED,
    )
    cost_summary, cost_model = _fit_out_of_fold(
        arrays,
        arrays["integrated_excess_above_20mm_m_s"],
        higher_is_better=False,
        seed=COST_SEED,
    )
    reward_gates = _critic_gates(reward_summary)
    cost_gates = _critic_gates(cost_summary)
    all_gates = all(reward_gates.values()) and all(cost_gates.values())
    if all_gates:
        torch.save(
            {
                "reward_critic": reward_model.state_dict(),
                "tracking_cost_critic": cost_model.state_dict(),
                "tracking_cost_target": "integrated_excess_above_20mm_m_s",
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "action_contract": ACTION_CONTRACT_VERSION,
                "source_dataset_sha256": _sha256(BRANCH_DATASET),
            },
            MODEL,
        )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": time.perf_counter() - started,
        "scope": "paired recurrent reward and tracking-cost Critic pilot",
        "contract": str(CONTRACT.resolve()),
        "collection_report": str(COLLECTION_REPORT.resolve()),
        "branch_dataset": str(BRANCH_DATASET.resolve()),
        "branch_dataset_sha256": _sha256(BRANCH_DATASET),
        "heldout_inputs_used": False,
        "actor_updates": 0,
        "sac_updates": 0,
        "training_contract": {
            "folds": [list(fold) for fold in FOLDS],
            "updates_per_fit": UPDATES,
            "learning_rate": LEARNING_RATE,
            "tracking_cost_target": "integrated_excess_above_20mm_m_s",
            "within_history_centering": True,
        },
        "reward_critic": reward_summary,
        "tracking_cost_critic": cost_summary,
        "reward_gates": reward_gates,
        "tracking_cost_gates": cost_gates,
        "all_gates_passed": all_gates,
        "failed_gates": [
            f"reward:{name}" for name, value in reward_gates.items() if not value
        ]
        + [f"tracking_cost:{name}" for name, value in cost_gates.items() if not value],
        "model_retained": MODEL.exists(),
        "sac_integration_authorized": all_gates,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                COLLECTION_REPORT,
                ROOT / "src" / "v10_candidates" / "paired_dual_critic.py",
                Path(__file__),
            )
        },
    }
    TRAINING_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    result = run(CONFIG)
    print(
        json.dumps(
            {
                "stage": result.get("stage", "Critic training"),
                "all_gates_passed": result["all_gates_passed"],
                "failed_gates": result.get("failed_gates", []),
                "collection_report": str(COLLECTION_REPORT),
                "training_report": str(TRAINING_REPORT),
                "model_retained": result.get("model_retained", False),
                "sac_integration_authorized": result.get(
                    "sac_integration_authorized", False
                ),
            },
            indent=2,
        )
    )
    return 0 if result["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
