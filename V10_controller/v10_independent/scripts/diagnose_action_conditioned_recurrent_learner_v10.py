"""Diagnose the failed action-conditioned recurrent SAC on training data."""

from __future__ import annotations

import argparse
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

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    action_conditioned_training_scenarios,
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402


CONTRACT = (
    ROOT
    / "docs"
    / "V10_ACTION_CONDITIONED_RECURRENT_LEARNER_DIAGNOSTIC_CONTRACT.md"
)
PILOT_REPORT = (
    ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.json"
)
REPORT = (
    ROOT
    / "reports"
    / "E1_ACTION_CONDITIONED_RECURRENT_LEARNER_DIAGNOSTIC.json"
)
TRACE_UPDATES = (1, 250, 500, 1000, 2000, 3250)
CHECKPOINT_DECISIONS = (10, 30)
DIAGNOSTIC_SCHEDULER_SEED = 2026080626


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _actor_gradient_norm(learner: Stage1SACLearner) -> float:
    squared = 0.0
    for parameter in learner.actor.parameters():
        if parameter.grad is not None:
            squared += float(torch.sum(parameter.grad.detach().square()).cpu())
    return float(np.sqrt(squared))


def _aligned_previous_actions(
    observations: np.ndarray, commanded_actions: np.ndarray
) -> np.ndarray:
    action_dim = int(commanded_actions.shape[1])
    return np.concatenate(
        (
            np.zeros((1, action_dim), dtype=np.float32),
            commanded_actions[: len(observations) - 1].astype(np.float32),
        ),
        axis=0,
    )


def _actor_history_actions(
    learner: Stage1SACLearner,
    observations: np.ndarray,
    previous_actions: np.ndarray,
) -> tuple[np.ndarray, torch.Tensor | None]:
    hidden = None
    actions = []
    for observation, previous_action in zip(
        observations, previous_actions, strict=True
    ):
        action, hidden = learner.deterministic_action(
            observation, previous_action, hidden
        )
        actions.append(action.copy())
    return np.stack(actions), hidden


def _trace_actor(
    learner: Stage1SACLearner,
    observations: np.ndarray,
    previous_actions: np.ndarray,
) -> dict[str, Any]:
    actions, _ = _actor_history_actions(
        learner, observations, previous_actions
    )
    values = actions[:, 0].astype(np.float64)
    return {
        "mean_normalized_action": float(np.mean(values)),
        "std_normalized_action": float(np.std(values)),
        "minimum_normalized_action": float(np.min(values)),
        "maximum_normalized_action": float(np.max(values)),
        "last_normalized_action": float(values[-1]),
        "actions": values.tolist(),
    }


def _reproduce_training(
    config: V10EnvConfig,
) -> tuple[Stage1SACLearner, dict[str, Any]]:
    scenarios = pilot._training_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    learner = Stage1SACLearner(
        "recurrent",
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=pilot.TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
    )
    replay = EpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=pilot.BURN_IN_STEPS,
        unroll_steps=pilot.UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=pilot.TRAIN_SEED,
    )
    rows = []
    updates = []
    trace = []
    probe_observations = None
    probe_previous_actions = None
    try:
        for episode_index in range(pilot.TRAIN_EPISODES):
            arrays, row = pilot._collect_training_episode(
                env, learner, episode_index=episode_index
            )
            if probe_observations is None:
                probe_observations = arrays["observations"][:12].copy()
                probe_previous_actions = _aligned_previous_actions(
                    probe_observations, arrays["commanded_actions"]
                )
            replay.add_episode(
                session_id=f"train-{episode_index}",
                scenario_group_id=f"group-{row['scenario_group_id']}",
                **arrays,
            )
            rows.append(row)
            if replay.episode_count >= pilot.WARMUP_EPISODES:
                for _ in range(pilot.UPDATES_PER_EPISODE):
                    result = learner.update(replay.sample(pilot.BATCH_SIZE))
                    updates.append(result)
                    if not result.all_finite:
                        raise RuntimeError("diagnostic reproduction became non-finite")
                    if learner.update_count in TRACE_UPDATES:
                        assert probe_observations is not None
                        assert probe_previous_actions is not None
                        trace.append(
                            {
                                "update": learner.update_count,
                                "actor_gradient_norm": _actor_gradient_norm(learner),
                                "critic_loss": result.critic_loss,
                                "actor_loss": result.actor_loss,
                                "alpha": result.alpha,
                                "probe_actor": _trace_actor(
                                    learner,
                                    probe_observations,
                                    probe_previous_actions,
                                ),
                            }
                        )
    finally:
        env.close()
    previous = json.loads(PILOT_REPORT.read_text(encoding="utf-8"))["training"]
    previous_rows = previous["episodes"]
    provenance_fields = (
        "scenario_id",
        "scenario_group_id",
        "schedule_epoch",
        "declared_scenario_seed",
        "episode_seed",
        "gaze_source_sequence_index",
        "gaze_source_start_index",
        "ability",
        "response_branch",
        "initial_phase_rad",
        "trajectory_period_seconds",
    )
    numeric_fields = (
        "episode_return",
        "mean_commanded_action",
        "mean_executed_residual",
        "mean_tracking_error_m",
        "mean_robot_force_n",
    )
    provenance_exact = all(
        current[field] == old[field]
        for current, old in zip(rows, previous_rows, strict=True)
        for field in provenance_fields
    )
    maximum_row_difference = float(
        max(
            abs(float(current[field]) - float(old[field]))
            for current, old in zip(rows, previous_rows, strict=True)
            for field in numeric_fields
        )
    )
    last_100_critic = float(
        np.mean([result.critic_loss for result in updates[-100:]])
    )
    last_100_actor = float(
        np.mean([result.actor_loss for result in updates[-100:]])
    )
    return learner, {
        "episode_count": len(rows),
        "joint_update_count": learner.update_count,
        "trace_updates": list(TRACE_UPDATES),
        "optimization_trace": trace,
        "pilot_training_section_only": True,
        "provenance_exact": provenance_exact,
        "maximum_training_row_absolute_difference": maximum_row_difference,
        "last_100_mean_critic_loss": last_100_critic,
        "pilot_last_100_mean_critic_loss": float(
            previous["last_100_mean_critic_loss"]
        ),
        "last_100_mean_actor_loss": last_100_actor,
        "pilot_last_100_mean_actor_loss": float(
            previous["last_100_mean_actor_loss"]
        ),
        "all_updates_finite": bool(all(result.all_finite for result in updates)),
        "all_training_rows_finite": bool(all(row["finite"] for row in rows)),
        "numerical_failure_count": int(
            sum(bool(row["numerical_failure"]) for row in rows)
        ),
        "robot_force_limit_count": int(
            sum(int(row["robot_force_limit_count"]) for row in rows)
        ),
    }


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
    left_ranks = _rankdata(left)
    right_ranks = _rankdata(right)
    if np.std(left_ranks) <= 1e-12 or np.std(right_ranks) <= 1e-12:
        return 0.0
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def _run_policy_branch(
    learner: Stage1SACLearner,
    checkpoint_env: Any,
    actor_hidden: torch.Tensor | None,
    candidate_action: np.ndarray,
    *,
    remaining_decisions: int,
) -> tuple[float, dict[str, Any]]:
    branch = copy.deepcopy(checkpoint_env)
    hidden = None if actor_hidden is None else actor_hidden.detach().clone()
    previous_action = candidate_action.copy()
    total_return = 0.0
    discount = 1.0
    decision_count = 0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    all_finite = True
    try:
        observation, reward, terminated, truncated, info = branch.step(
            candidate_action
        )
        total_return += float(reward)
        decision_count += 1
        numerical_failure_count += int(bool(terminated))
        robot_force_limit_count += int(bool(info["robot_force_limited"]))
        all_finite &= bool(np.isfinite(reward))
        while not (terminated or truncated):
            action, hidden = learner.deterministic_action(
                observation, previous_action, hidden
            )
            observation, reward, terminated, truncated, info = branch.step(action)
            discount *= learner.macro_gamma
            total_return += discount * float(reward)
            previous_action = action
            decision_count += 1
            numerical_failure_count += int(bool(terminated))
            robot_force_limit_count += int(bool(info["robot_force_limited"]))
            all_finite &= bool(
                np.isfinite(reward)
                and np.all(np.isfinite(observation))
                and np.all(np.isfinite(action))
            )
    finally:
        branch.close()
    return total_return, {
        "decision_count": decision_count,
        "complete": decision_count == remaining_decisions,
        "all_finite": all_finite and bool(np.isfinite(total_return)),
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
    }


def _diagnostic_scenarios():
    return action_conditioned_training_scenarios(
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
        seed_namespace=pilot.TRAIN_SCENARIO_NAMESPACE,
    )


def _collect_action_value_rows(
    learner: Stage1SACLearner,
    config: V10EnvConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_residuals = np.asarray(pilot.FIXED_RESIDUAL_GRID, dtype=np.float64)
    rows = []
    totals = {
        "branch_count": 0,
        "complete_branch_count": 0,
        "finite_branch_count": 0,
        "numerical_failure_count": 0,
        "robot_force_limit_count": 0,
    }
    for scenario in _diagnostic_scenarios():
        for checkpoint_decision in CHECKPOINT_DECISIONS:
            env = make_action_conditioned_complete_session_env(
                config,
                scheduler_seed=DIAGNOSTIC_SCHEDULER_SEED,
                scenarios=(scenario,),
                allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
            )
            try:
                observation, reset_info = env.reset(seed=DIAGNOSTIC_SCHEDULER_SEED)
                observations = [np.asarray(observation, dtype=np.float32)]
                commands = []
                zero_action = env.action_contract.residual_to_normalized(
                    [0.0]
                ).astype(np.float32)
                info = reset_info
                for _ in range(checkpoint_decision):
                    observation, _, terminated, truncated, info = env.step(
                        zero_action
                    )
                    if terminated or truncated:
                        raise RuntimeError("diagnostic prehistory ended early")
                    commands.append(zero_action.copy())
                    observations.append(np.asarray(observation, dtype=np.float32))
                observation_array = np.stack(observations)
                command_array = np.stack(commands)
                previous_actions = _aligned_previous_actions(
                    observation_array, command_array
                )
                actor_actions, actor_hidden = _actor_history_actions(
                    learner, observation_array, previous_actions
                )
                normalized_candidates = np.stack(
                    [
                        env.action_contract.residual_to_normalized([value]).astype(
                            np.float32
                        )
                        for value in candidate_residuals
                    ]
                )
                critic_values = learner.critic_action_values(
                    observation_array, previous_actions, normalized_candidates
                )
                measured_returns = []
                branch_integrity = []
                for candidate in normalized_candidates:
                    measured, integrity = _run_policy_branch(
                        learner,
                        env,
                        actor_hidden,
                        candidate,
                        remaining_decisions=50 - checkpoint_decision,
                    )
                    measured_returns.append(measured)
                    branch_integrity.append(integrity)
                    totals["branch_count"] += 1
                    totals["complete_branch_count"] += int(integrity["complete"])
                    totals["finite_branch_count"] += int(integrity["all_finite"])
                    totals["numerical_failure_count"] += int(
                        integrity["numerical_failure_count"]
                    )
                    totals["robot_force_limit_count"] += int(
                        integrity["robot_force_limit_count"]
                    )
                measured_array = np.asarray(measured_returns, dtype=np.float64)
                critic_index = int(np.argmax(critic_values))
                empirical_index = int(np.argmax(measured_array))
                actor_normalized = float(actor_actions[-1, 0])
                actor_residual = float(
                    env.action_contract.normalized_to_residual(
                        [actor_normalized]
                    )[0]
                )
                actor_nearest_index = int(
                    np.argmin(np.abs(candidate_residuals - actor_residual))
                )
                rows.append(
                    {
                        "scenario_id": int(scenario.scenario_id),
                        "scenario_group_id": int(scenario.group_id),
                        "declared_scenario_seed": int(scenario.seed),
                        "episode_seed": int(
                            reset_info["training_episode_seed"]
                        ),
                        "gaze_source_sequence_index": int(
                            reset_info["training_gaze_source_sequence_index"]
                        ),
                        "gaze_source_start_index": int(
                            reset_info["training_gaze_source_start_index"]
                        ),
                        "ability": float(scenario.ability),
                        "response_branch": str(scenario.response_branch),
                        "checkpoint_decision": checkpoint_decision,
                        "checkpoint_time_seconds": 0.5 * checkpoint_decision,
                        "candidate_residuals": candidate_residuals.tolist(),
                        "critic_values": critic_values.tolist(),
                        "measured_closed_loop_returns": measured_array.tolist(),
                        "critic_action_span": float(np.ptp(critic_values)),
                        "measured_return_span": float(np.ptp(measured_array)),
                        "within_state_rank_correlation": _spearman(
                            critic_values, measured_array
                        ),
                        "critic_selected_index": critic_index,
                        "critic_selected_residual": float(
                            candidate_residuals[critic_index]
                        ),
                        "critic_selected_measured_return": float(
                            measured_array[critic_index]
                        ),
                        "empirical_best_index": empirical_index,
                        "empirical_best_residual": float(
                            candidate_residuals[empirical_index]
                        ),
                        "empirical_best_return": float(
                            measured_array[empirical_index]
                        ),
                        "actor_normalized_action": actor_normalized,
                        "actor_residual": actor_residual,
                        "actor_nearest_grid_residual": float(
                            candidate_residuals[actor_nearest_index]
                        ),
                        "actor_nearest_grid_measured_return": float(
                            measured_array[actor_nearest_index]
                        ),
                        "branch_integrity": branch_integrity,
                    }
                )
            finally:
                env.close()
    return rows, totals


def _summarize_action_values(rows: list[dict[str, Any]]) -> dict[str, Any]:
    residuals = np.asarray(rows[0]["candidate_residuals"], dtype=np.float64)
    measured = np.asarray(
        [row["measured_closed_loop_returns"] for row in rows], dtype=np.float64
    )
    critic_indices = np.asarray(
        [row["critic_selected_index"] for row in rows], dtype=np.int64
    )
    actor_indices = np.asarray(
        [
            int(
                np.argmin(
                    np.abs(residuals - float(row["actor_nearest_grid_residual"]))
                )
            )
            for row in rows
        ],
        dtype=np.int64,
    )
    shared_index = int(np.argmax(np.mean(measured, axis=0)))
    row_indices = np.arange(len(rows))
    shared_returns = measured[:, shared_index]
    critic_returns = measured[row_indices, critic_indices]
    actor_returns = measured[row_indices, actor_indices]
    empirical_returns = np.max(measured, axis=1)
    critic_counts = {
        f"{value:+.2f}": int(np.sum(critic_indices == index))
        for index, value in enumerate(residuals)
    }
    empirical_indices = np.argmax(measured, axis=1)
    empirical_counts = {
        f"{value:+.2f}": int(np.sum(empirical_indices == index))
        for index, value in enumerate(residuals)
    }
    return {
        "history_count": len(rows),
        "best_shared_residual": float(residuals[shared_index]),
        "best_shared_mean_return": float(np.mean(shared_returns)),
        "mean_rank_correlation": float(
            np.mean([row["within_state_rank_correlation"] for row in rows])
        ),
        "median_rank_correlation": float(
            np.median([row["within_state_rank_correlation"] for row in rows])
        ),
        "mean_critic_action_span": float(
            np.mean([row["critic_action_span"] for row in rows])
        ),
        "mean_measured_return_span": float(
            np.mean([row["measured_return_span"] for row in rows])
        ),
        "critic_selected_mean_gain_over_shared": float(
            np.mean(critic_returns - shared_returns)
        ),
        "critic_selected_median_gain_over_shared": float(
            np.median(critic_returns - shared_returns)
        ),
        "critic_selected_positive_gain_fraction": float(
            np.mean(critic_returns > shared_returns)
        ),
        "actor_nearest_mean_gain_over_shared": float(
            np.mean(actor_returns - shared_returns)
        ),
        "actor_nearest_median_gain_over_shared": float(
            np.median(actor_returns - shared_returns)
        ),
        "empirical_individualized_mean_gain_over_shared": float(
            np.mean(empirical_returns - shared_returns)
        ),
        "critic_selected_residual_counts": critic_counts,
        "empirical_best_residual_counts": empirical_counts,
        "mean_actor_residual": float(
            np.mean([row["actor_residual"] for row in rows])
        ),
        "actor_residual_span": float(
            np.ptp([row["actor_residual"] for row in rows])
        ),
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"diagnostic report already exists: {REPORT}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, reproduction = _reproduce_training(config)
    rows, branch_integrity = _collect_action_value_rows(learner, config)
    summary = _summarize_action_values(rows)
    integrity_gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "training_reproduction_exact": (
            reproduction["episode_count"] == 72
            and reproduction["joint_update_count"] == 3250
            and reproduction["provenance_exact"]
            and reproduction["maximum_training_row_absolute_difference"] == 0.0
            and reproduction["last_100_mean_critic_loss"]
            == reproduction["pilot_last_100_mean_critic_loss"]
            and reproduction["last_100_mean_actor_loss"]
            == reproduction["pilot_last_100_mean_actor_loss"]
        ),
        "optimization_trace_complete_and_finite": (
            [row["update"] for row in reproduction["optimization_trace"]]
            == list(TRACE_UPDATES)
            and all(
                np.all(
                    np.isfinite(
                        [
                            row["actor_gradient_norm"],
                            row["critic_loss"],
                            row["actor_loss"],
                            row["alpha"],
                            *row["probe_actor"]["actions"],
                        ]
                    )
                )
                for row in reproduction["optimization_trace"]
            )
        ),
        "all_18_histories_and_126_branches_present": (
            len(rows) == 18 and branch_integrity["branch_count"] == 126
        ),
        "all_branches_complete_and_finite": (
            branch_integrity["complete_branch_count"] == 126
            and branch_integrity["finite_branch_count"] == 126
        ),
        "zero_numerical_failures": (
            reproduction["numerical_failure_count"] == 0
            and branch_integrity["numerical_failure_count"] == 0
        ),
        "zero_robot_force_limits": (
            reproduction["robot_force_limit_count"] == 0
            and branch_integrity["robot_force_limit_count"] == 0
        ),
        "all_action_value_metrics_finite": all(
            np.all(
                np.isfinite(
                    [
                        *row["critic_values"],
                        *row["measured_closed_loop_returns"],
                        row["within_state_rank_correlation"],
                        row["actor_residual"],
                    ]
                )
            )
            for row in rows
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "training-side recurrent learner action-value diagnosis",
        "contract": str(CONTRACT.resolve()),
        "retained_model": False,
        "validation_or_test_evaluation_steps": 0,
        "reproduction": reproduction,
        "action_value_summary": summary,
        "action_value_histories": rows,
        "branch_integrity": branch_integrity,
        "integrity_gates": integrity_gates,
        "all_integrity_gates_passed": bool(all(integrity_gates.values())),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                PILOT_REPORT,
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                ROOT / "scripts" / "train_action_conditioned_small_recurrent_sac_v10.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_integrity_gates_passed": report[
                    "all_integrity_gates_passed"
                ],
                "mean_rank_correlation": summary["mean_rank_correlation"],
                "critic_selected_mean_gain_over_shared": summary[
                    "critic_selected_mean_gain_over_shared"
                ],
                "actor_nearest_mean_gain_over_shared": summary[
                    "actor_nearest_mean_gain_over_shared"
                ],
                "empirical_individualized_mean_gain_over_shared": summary[
                    "empirical_individualized_mean_gain_over_shared"
                ],
                "mean_critic_action_span": summary["mean_critic_action_span"],
                "mean_measured_return_span": summary[
                    "mean_measured_return_span"
                ],
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    args = parser.parse_args()
    report = run(args.config.resolve())
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
