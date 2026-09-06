"""Audit Stage 1 SAC Critics with policy-consistent same-state branches."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_constrained_complete_session_replay_v10 import _smoke_scenarios  # noqa: E402
from run_stage1a_feedforward_recurrent_sac_smoke_v10 import (  # noqa: E402
    BATCH_SIZE,
    DATASET,
    ONLINE_EPISODES,
    ONLINE_SCHEDULER_SEED,
    ONLINE_UPDATE_INTERVAL,
    PREFILL_UPDATES,
    SMOKE_SEED,
    _online_scenarios,
    sha256,
)
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.stage1_sac import (  # noqa: E402
    Stage1SACLearner,
    replay_from_arrays,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import make_complete_session_env  # noqa: E402
from v10_policy.replay_testbench import load_replay_testbench  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_STAGE1B_CRITIC_EFFECT_AUDIT_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_STAGE1B_CRITIC_EFFECT_AUDIT.json"
EVALUATION_GROUP = 31
EVALUATION_SEED_NAMESPACE = 20260817
EVALUATION_SCHEDULER_SEED = 2026081701
CHECKPOINT_DECISIONS = (16, 32)
EMPIRICAL_TIE_TOLERANCE = 1e-8


def _train_smoke_learner(
    architecture: str,
    config: V10EnvConfig,
    arrays: dict[str, np.ndarray],
) -> tuple[Stage1SACLearner, dict[str, Any]]:
    replay = replay_from_arrays(
        arrays,
        observation_dim=19,
        action_dim=1,
        seed=SMOKE_SEED,
    )
    learner = Stage1SACLearner(
        architecture,
        19,
        1,
        seed=SMOKE_SEED,
        macro_gamma=config.reward_discount_gamma**25,
    )
    all_updates_finite = True
    for _ in range(PREFILL_UPDATES):
        all_updates_finite &= learner.update(replay.sample(BATCH_SIZE)).all_finite

    env = make_complete_session_env(
        config,
        scheduler_seed=ONLINE_SCHEDULER_SEED,
        scenarios=_online_scenarios(),
        allowed_gaze_trials=set(range(48)),
    )
    online_decisions = 0
    online_updates = 0
    scenario_ids: list[int] = []
    gaze_sources: list[int] = []
    numerical_failures = 0
    robot_force_limits = 0
    try:
        for episode_index in range(ONLINE_EPISODES):
            observation, info = env.reset(
                seed=ONLINE_SCHEDULER_SEED if episode_index == 0 else None
            )
            previous_action = np.zeros(1, dtype=np.float32)
            hidden = None
            observations = [np.asarray(observation, dtype=np.float32)]
            commanded_actions: list[np.ndarray] = []
            executed_actions: list[np.ndarray] = []
            rewards: list[float] = []
            reward_components: list[list[float]] = []
            terminated_flags: list[bool] = []
            truncated_flags: list[bool] = []
            scenario_ids.append(int(info["training_scenario_id"]))
            gaze_sources.append(int(info["training_gaze_source_sequence_index"]))
            for _ in range(50):
                action, hidden = learner.stochastic_action(
                    observation, previous_action, hidden
                )
                next_observation, reward, terminated, truncated, info = env.step(action)
                observations.append(np.asarray(next_observation, dtype=np.float32))
                commanded_actions.append(action.copy())
                executed_actions.append(
                    np.asarray(info["normalized_policy_action"], dtype=np.float32)
                )
                rewards.append(float(reward))
                reward_components.append(
                    [
                        float(info["r_tracking"]),
                        float(info["r_robot_contribution"]),
                        float(info["r_action_smoothness"]),
                    ]
                )
                terminated_flags.append(bool(terminated))
                truncated_flags.append(bool(truncated))
                numerical_failures += int(bool(terminated))
                robot_force_limits += int(bool(info["robot_force_limited"]))
                online_decisions += 1
                observation = next_observation
                previous_action = action
                if terminated or truncated:
                    break
            if len(commanded_actions) != 50:
                raise RuntimeError("Stage 1B fit produced an incomplete online episode")
            replay.add_episode(
                session_id=f"{architecture}-stage1b-online-{episode_index}",
                scenario_group_id=f"online-{scenario_ids[-1]}",
                observations=np.asarray(observations, dtype=np.float32),
                commanded_actions=np.asarray(commanded_actions, dtype=np.float32),
                executed_actions=np.asarray(executed_actions, dtype=np.float32),
                rewards=np.asarray(rewards, dtype=np.float64),
                reward_components=np.asarray(reward_components, dtype=np.float64),
                terminated=np.asarray(terminated_flags, dtype=bool),
                truncated=np.asarray(truncated_flags, dtype=bool),
            )
            requested = online_decisions // ONLINE_UPDATE_INTERVAL
            while online_updates < requested:
                result = learner.update(replay.sample(BATCH_SIZE))
                all_updates_finite &= result.all_finite
                online_updates += 1
    finally:
        env.close()

    return learner, {
        "prefill_updates": PREFILL_UPDATES,
        "online_updates": online_updates,
        "total_updates": learner.update_count,
        "online_episodes": len(scenario_ids),
        "online_decisions": online_decisions,
        "scenario_ids": scenario_ids,
        "gaze_sources": gaze_sources,
        "all_updates_finite": bool(all_updates_finite),
        "numerical_failure_count": numerical_failures,
        "robot_force_limit_count": robot_force_limits,
    }


def _actor_hidden_after_history(
    learner: Stage1SACLearner,
    observations: np.ndarray,
    previous_actions: np.ndarray,
) -> torch.Tensor | None:
    hidden = None
    for observation, previous_action in zip(
        observations, previous_actions, strict=True
    ):
        _, hidden = learner.deterministic_action(
            observation, previous_action, hidden
        )
    return hidden


def _run_policy_branch(
    learner: Stage1SACLearner,
    checkpoint_env: Any,
    observation: np.ndarray,
    actor_hidden: torch.Tensor | None,
    candidate_action: np.ndarray,
    *,
    remaining_decisions: int,
) -> tuple[float, dict[str, int]]:
    branch = copy.deepcopy(checkpoint_env)
    total_return = 0.0
    discount = 1.0
    previous_action = candidate_action.copy()
    hidden = None if actor_hidden is None else actor_hidden.detach().clone()
    numerical_failures = 0
    robot_force_limits = 0
    decision_count = 0
    try:
        next_observation, reward, terminated, truncated, info = branch.step(
            candidate_action
        )
        total_return += float(reward)
        decision_count += 1
        numerical_failures += int(bool(terminated))
        robot_force_limits += int(bool(info["robot_force_limited"]))
        observation = next_observation
        while not (terminated or truncated):
            action, hidden = learner.deterministic_action(
                observation, previous_action, hidden
            )
            observation, reward, terminated, truncated, info = branch.step(action)
            discount *= learner.macro_gamma
            total_return += discount * float(reward)
            previous_action = action
            decision_count += 1
            numerical_failures += int(bool(terminated))
            robot_force_limits += int(bool(info["robot_force_limited"]))
    finally:
        branch.close()
    return total_return, {
        "decision_count": decision_count,
        "early_end": int(decision_count != remaining_decisions),
        "numerical_failures": numerical_failures,
        "robot_force_limits": robot_force_limits,
    }


def _evaluate_checkpoint(
    learner: Stage1SACLearner,
    checkpoint_env: Any,
    observations: np.ndarray,
    previous_actions: np.ndarray,
    candidates: np.ndarray,
    *,
    checkpoint_decision: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    critic_values = learner.critic_action_values(
        observations, previous_actions, candidates
    )
    reversed_values = None
    if learner.architecture == "recurrent":
        reversed_observations = np.concatenate(
            (observations[-2::-1], observations[-1:]), axis=0
        )
        reversed_previous = np.concatenate(
            (previous_actions[-2::-1], previous_actions[-1:]), axis=0
        )
        reversed_values = learner.critic_action_values(
            reversed_observations, reversed_previous, candidates
        )
    actor_hidden = _actor_hidden_after_history(
        learner, observations, previous_actions
    )
    measured_returns: list[float] = []
    totals = {
        "branch_count": 0,
        "early_end_count": 0,
        "numerical_failure_count": 0,
        "robot_force_limit_count": 0,
    }
    remaining_decisions = 50 - checkpoint_decision
    for candidate in candidates:
        measured, branch = _run_policy_branch(
            learner,
            checkpoint_env,
            observations[-1],
            actor_hidden,
            candidate,
            remaining_decisions=remaining_decisions,
        )
        measured_returns.append(measured)
        totals["branch_count"] += 1
        totals["early_end_count"] += branch["early_end"]
        totals["numerical_failure_count"] += branch["numerical_failures"]
        totals["robot_force_limit_count"] += branch["robot_force_limits"]
    row = {
        "critic_values": critic_values.tolist(),
        "measured_returns": measured_returns,
        "reversed_history_critic_values": (
            None if reversed_values is None else reversed_values.tolist()
        ),
    }
    return row, totals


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


def _standardized_mse(
    critic_values: np.ndarray, measured_returns: np.ndarray
) -> tuple[float, float, int]:
    valid = (
        np.std(critic_values, axis=1) > 1e-12
    ) & (np.std(measured_returns, axis=1) > 1e-12)
    if not np.any(valid):
        return float("inf"), float("inf"), 0
    q = critic_values[valid]
    y = measured_returns[valid]
    q = (q - np.mean(q, axis=1, keepdims=True)) / np.std(
        q, axis=1, keepdims=True
    )
    y = (y - np.mean(y, axis=1, keepdims=True)) / np.std(
        y, axis=1, keepdims=True
    )
    aligned = float(np.mean((q - y) ** 2))
    permuted = float(np.mean((np.roll(q, 1, axis=1) - y) ** 2))
    return aligned, permuted, int(np.sum(valid))


def _summarize_architecture(
    rows: list[dict[str, Any]], residual_grid: np.ndarray
) -> dict[str, Any]:
    critic_values = np.asarray(
        [row["critic_values"] for row in rows], dtype=np.float64
    )
    measured = np.asarray(
        [row["measured_returns"] for row in rows], dtype=np.float64
    )
    correlations = np.asarray(
        [_spearman(q, y) for q, y in zip(critic_values, measured, strict=True)]
    )
    selected = np.argmax(critic_values, axis=1)
    shared = int(np.argmax(np.mean(measured, axis=0)))
    oracle = np.max(measured, axis=1)
    selected_returns = measured[np.arange(len(rows)), selected]
    gains = selected_returns - measured[:, shared]
    regrets = oracle - selected_returns
    empirical_optimal = np.isclose(
        measured,
        oracle[:, None],
        rtol=0.0,
        atol=EMPIRICAL_TIE_TOLERANCE,
    )
    boundary = np.isin(selected, (0, len(residual_grid) - 1))
    unsupported = boundary & ~empirical_optimal[np.arange(len(rows)), selected]
    boundary_required = np.all(
        ~empirical_optimal[:, 1:-1], axis=1
    ) & np.any(empirical_optimal[:, (0, -1)], axis=1)
    aligned_mse, permuted_mse, mse_state_count = _standardized_mse(
        critic_values, measured
    )
    reversed_correlations = None
    if rows[0]["reversed_history_critic_values"] is not None:
        reversed_values = np.asarray(
            [row["reversed_history_critic_values"] for row in rows],
            dtype=np.float64,
        )
        reversed_correlations = np.asarray(
            [_spearman(q, y) for q, y in zip(reversed_values, measured, strict=True)]
        )
    metrics = {
        "state_count": len(rows),
        "mean_within_state_spearman": float(np.mean(correlations)),
        "median_within_state_spearman": float(np.median(correlations)),
        "positive_spearman_fraction": float(np.mean(correlations > 0.0)),
        "best_shared_action_index": shared,
        "best_shared_delta_k": float(residual_grid[shared]),
        "mean_selected_gain_over_best_shared": float(np.mean(gains)),
        "median_selected_gain_over_best_shared": float(np.median(gains)),
        "mean_oracle_regret": float(np.mean(regrets)),
        "median_oracle_regret": float(np.median(regrets)),
        "selected_boundary_fraction": float(np.mean(boundary)),
        "unsupported_boundary_fraction": float(np.mean(unsupported)),
        "empirical_boundary_required_fraction": float(np.mean(boundary_required)),
        "aligned_standardized_mse": aligned_mse,
        "action_permuted_standardized_mse": permuted_mse,
        "standardized_mse_state_count": mse_state_count,
        "reversed_history_mean_spearman": (
            None
            if reversed_correlations is None
            else float(np.mean(reversed_correlations))
        ),
    }
    gates = {
        "positive_mean_action_rank_correlation": (
            metrics["mean_within_state_spearman"] > 0.0
        ),
        "positive_mean_selected_gain": (
            metrics["mean_selected_gain_over_best_shared"] > 0.0
        ),
        "nonnegative_median_selected_gain": (
            metrics["median_selected_gain_over_best_shared"] >= 0.0
        ),
        "action_permutation_degrades_fit": permuted_mse > aligned_mse,
        "unsupported_boundary_not_above_empirical_requirement": (
            metrics["unsupported_boundary_fraction"]
            <= metrics["empirical_boundary_required_fraction"]
        ),
    }
    return {
        "metrics": metrics,
        "gates": gates,
        "action_useful": all(gates.values()),
        "critic_values": critic_values.tolist(),
        "measured_returns": measured.tolist(),
        "selected_action_indices": selected.tolist(),
        "selected_gains": gains.tolist(),
        "within_state_spearman": correlations.tolist(),
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"Stage 1B report already exists: {REPORT}")
    dataset = load_replay_testbench(DATASET)
    config = V10EnvConfig.from_yaml(config_path)
    feedforward, feedforward_fit = _train_smoke_learner(
        "feedforward", config, dataset.arrays
    )
    recurrent, recurrent_fit = _train_smoke_learner(
        "recurrent", config, dataset.arrays
    )

    action_contract = ActionContract(profile=config.action_profile)
    residual_grid = np.asarray(
        action_contract.calibration_residual_grid, dtype=np.float64
    )
    candidates = np.asarray(
        [
            action_contract.residual_to_normalized([residual])
            for residual in residual_grid
        ],
        dtype=np.float32,
    )
    learners = {"feedforward": feedforward, "recurrent": recurrent}
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in learners}
    branch_totals = {
        name: {
            "branch_count": 0,
            "early_end_count": 0,
            "numerical_failure_count": 0,
            "robot_force_limit_count": 0,
        }
        for name in learners
    }
    evaluation_scenarios = _smoke_scenarios(
        EVALUATION_GROUP, EVALUATION_SEED_NAMESPACE
    )
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SCHEDULER_SEED,
        scenarios=evaluation_scenarios,
        allowed_gaze_trials=set(range(48)),
    )
    evaluation_metadata: list[dict[str, Any]] = []
    zero_action = np.zeros(1, dtype=np.float32)
    try:
        for episode_index in range(len(evaluation_scenarios)):
            observation, info = env.reset(
                seed=EVALUATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            observations = [np.asarray(observation, dtype=np.float32)]
            previous_actions = [zero_action.copy()]
            scenario_id = int(info["training_scenario_id"])
            gaze_source = int(info["training_gaze_source_sequence_index"])
            for decision_index in range(max(CHECKPOINT_DECISIONS) + 1):
                if decision_index in CHECKPOINT_DECISIONS:
                    metadata = {
                        "scenario_id": scenario_id,
                        "gaze_source": gaze_source,
                        "checkpoint_decision": decision_index,
                        "checkpoint_time_seconds": 0.5 * decision_index,
                        "history_length": len(observations),
                    }
                    evaluation_metadata.append(metadata)
                    observation_history = np.asarray(observations, dtype=np.float32)
                    previous_history = np.asarray(previous_actions, dtype=np.float32)
                    for name, learner in learners.items():
                        row, totals = _evaluate_checkpoint(
                            learner,
                            env,
                            observation_history,
                            previous_history,
                            candidates,
                            checkpoint_decision=decision_index,
                        )
                        rows[name].append({**metadata, **row})
                        for field, value in totals.items():
                            branch_totals[name][field] += value
                if decision_index == max(CHECKPOINT_DECISIONS):
                    break
                observation, _, terminated, truncated, _ = env.step(zero_action)
                if terminated or truncated:
                    raise RuntimeError("common zero-action history ended before checkpoint")
                observations.append(np.asarray(observation, dtype=np.float32))
                previous_actions.append(zero_action.copy())
    finally:
        env.close()

    feedforward_summary = _summarize_architecture(
        rows["feedforward"], residual_grid
    )
    recurrent_summary = _summarize_architecture(rows["recurrent"], residual_grid)
    recurrent_history_gate = (
        recurrent_summary["metrics"]["mean_within_state_spearman"]
        > recurrent_summary["metrics"]["reversed_history_mean_spearman"]
    )
    common_gates = {
        "both_fits_complete_950_updates": (
            feedforward_fit["total_updates"]
            == recurrent_fit["total_updates"]
            == 950
        ),
        "matched_fit_scenario_order": (
            feedforward_fit["scenario_ids"] == recurrent_fit["scenario_ids"]
        ),
        "matched_fit_gaze_sources": (
            feedforward_fit["gaze_sources"] == recurrent_fit["gaze_sources"]
        ),
        "all_fit_updates_finite": (
            feedforward_fit["all_updates_finite"]
            and recurrent_fit["all_updates_finite"]
        ),
        "thirty_six_common_evaluation_states": len(evaluation_metadata) == 36,
        "two_hundred_fifty_two_branches_per_architecture": all(
            totals["branch_count"] == 252 for totals in branch_totals.values()
        ),
        "no_early_end": all(
            totals["early_end_count"] == 0 for totals in branch_totals.values()
        ),
        "no_numerical_failure": all(
            totals["numerical_failure_count"] == 0
            for totals in branch_totals.values()
        ),
        "no_robot_force_limit": all(
            totals["robot_force_limit_count"] == 0
            for totals in branch_totals.values()
        ),
        "training_gaze_pool_only": all(
            row["gaze_source"] < 48 for row in evaluation_metadata
        ),
        "feedforward_critic_action_useful": feedforward_summary["action_useful"],
        "recurrent_critic_action_useful": recurrent_summary["action_useful"],
        "recurrent_history_order_improves_rank": recurrent_history_gate,
        "recurrent_gain_not_below_feedforward": (
            recurrent_summary["metrics"]["mean_selected_gain_over_best_shared"]
            >= feedforward_summary["metrics"]["mean_selected_gain_over_best_shared"]
        ),
        "no_formal_validation_or_test_access": True,
        "no_retained_checkpoint": True,
    }
    all_gates_passed = all(common_gates.values())
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "excluded Stage 1B policy-consistent Critic effect audit",
        "contract": str(CONTRACT.resolve()),
        "device": "cpu",
        "model_seed": SMOKE_SEED,
        "evaluation_group": EVALUATION_GROUP,
        "evaluation_seed_namespace": EVALUATION_SEED_NAMESPACE,
        "evaluation_scheduler_seed": EVALUATION_SCHEDULER_SEED,
        "checkpoint_decisions": list(CHECKPOINT_DECISIONS),
        "residual_action_grid": residual_grid.tolist(),
        "normalized_action_grid": candidates[:, 0].astype(np.float64).tolist(),
        "formal_prefill_started": False,
        "formal_training_started": False,
        "validation_accessed": False,
        "test_accessed": False,
        "feedforward_fit": feedforward_fit,
        "recurrent_fit": recurrent_fit,
        "evaluation_metadata": evaluation_metadata,
        "feedforward": {
            **feedforward_summary,
            "branch_audit": branch_totals["feedforward"],
        },
        "recurrent": {
            **recurrent_summary,
            "branch_audit": branch_totals["recurrent"],
            "history_order_gate": recurrent_history_gate,
        },
        "common_gates": common_gates,
        "all_gates_passed": all_gates_passed,
        "decision": (
            "eligible for separately approved formal prefill collection"
            if all_gates_passed
            else "stop before formal prefill and diagnose Critic effect"
        ),
        "retained_checkpoint": False,
        "source_hashes": {
            str(path.resolve()): sha256(path)
            for path in (
                config_path,
                CONTRACT,
                DATASET,
                DATASET.with_suffix(".manifest.json"),
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                ROOT / "scripts" / "run_stage1a_feedforward_recurrent_sac_smoke_v10.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    args = parser.parse_args()
    report = run(args.config.resolve())
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
