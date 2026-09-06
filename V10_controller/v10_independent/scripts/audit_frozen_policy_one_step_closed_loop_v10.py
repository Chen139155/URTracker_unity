"""Audit one-decision alternatives under the frozen closed-loop policy."""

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

import train_single_low_ability_value_normalized_sac_v10 as source_run  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
MODEL = source_run.MODEL
REPORT = (
    ROOT
    / "reports"
    / "E1_DK120_SINGLE_LOW_ABILITY_ONE_STEP_CLOSED_LOOP_AUDIT.json"
)
RESIDUAL_GRID = np.asarray(
    [-0.80, -0.60, -0.40, -0.20, 0.00, 0.50, 1.00, 1.20],
    dtype=np.float64,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_learner(config: V10EnvConfig) -> tuple[Stage1SACLearner, dict[str, Any]]:
    payload = torch.load(MODEL, map_location="cpu", weights_only=True)
    expected = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
    }
    mismatches = {
        name: {"expected": value, "received": payload.get(name)}
        for name, value in expected.items()
        if payload.get(name) != value
    }
    if mismatches:
        raise RuntimeError(f"saved model contract mismatch: {mismatches}")

    state = payload["learner"]
    learner = Stage1SACLearner(
        state["architecture"],
        observation_dim=13,
        action_dim=1,
        seed=source_run.TRAIN_SEED,
        macro_gamma=config.reward_discount_gamma_per_decision,
        critic_head_activation=state["critic_head_activation"],
        critic_value_mean=float(state["critic_value_mean"]),
        critic_value_scale=float(state["critic_value_scale"]),
    )
    learner.actor.load_state_dict(state["actor"])
    learner.critics.load_state_dict(state["critics"])
    learner.target_critics.load_state_dict(state["target_critics"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    learner.actor.eval()
    learner.critics.eval()
    learner.target_critics.eval()
    return learner, payload


def _run_branch(
    learner: Stage1SACLearner,
    checkpoint_env: Any,
    actor_hidden: torch.Tensor | None,
    first_action: np.ndarray,
    *,
    remaining_decisions: int,
    config: V10EnvConfig,
) -> dict[str, Any]:
    branch = copy.deepcopy(checkpoint_env)
    hidden = None if actor_hidden is None else actor_hidden.detach().clone()
    action = np.asarray(first_action, dtype=np.float32).copy()
    previous_action = action.copy()
    macro_discount = 1.0
    discounted_return = 0.0
    decision_count = 0
    physical_step_count = 0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    normalized_action_trace: list[float] = []
    executed_residual_trace: list[float] = []
    errors: list[float] = []
    robot_forces: list[float] = []
    terminated = False
    truncated = False
    observation: np.ndarray | None = None
    try:
        while decision_count < remaining_decisions and not (terminated or truncated):
            normalized_action_trace.append(float(action[0]))
            micro_discount = 1.0
            macro_reward = 0.0
            final_info: dict[str, Any] | None = None
            for _ in range(decision_repeat_steps(config)):
                observation, reward, terminated, truncated, info = branch.env.step(action)
                final_info = info
                macro_reward += micro_discount * float(reward)
                micro_discount *= branch.micro_discount_gamma
                error = float(info["raw_observation"]["e_current_m"])
                robot_force = float(
                    np.linalg.norm(
                        np.asarray(info["robot_command_force_n"], dtype=np.float64)
                    )
                )
                errors.append(error)
                robot_forces.append(robot_force)
                physical_step_count += 1
                numerical_failure_count += int(bool(terminated))
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                if terminated or truncated:
                    break
            if final_info is None:
                raise RuntimeError("branch executed no physical step")
            executed_residual_trace.append(float(final_info["policy_action"][0]))
            discounted_return += macro_discount * macro_reward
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

    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(robot_forces, dtype=np.float64)
    residual_actions = [
        float(checkpoint_env.action_contract.normalized_to_residual([value])[0])
        for value in normalized_action_trace
    ]
    return {
        "discounted_return": float(discounted_return),
        "mean_tracking_error_m": float(np.mean(error_values)),
        "maximum_tracking_error_m": float(np.max(error_values)),
        "time_above_20mm_seconds": float(
            np.sum(error_values > 0.020) * config.outer_dt
        ),
        "integrated_excess_above_20mm_m_s": float(
            np.sum(np.maximum(error_values - 0.020, 0.0)) * config.outer_dt
        ),
        "mean_robot_force_n": float(np.mean(force_values)),
        "robot_force_impulse_n_s": float(np.sum(force_values) * config.outer_dt),
        "normalized_action_trace": normalized_action_trace,
        "residual_action_trace": residual_actions,
        "executed_residual_trace": executed_residual_trace,
        "followup_policy_normalized_actions": normalized_action_trace[1:],
        "followup_policy_residual_actions": residual_actions[1:],
        "decision_count": int(decision_count),
        "physical_step_count": int(physical_step_count),
        "complete": bool(
            truncated
            and not terminated
            and decision_count == remaining_decisions
            and physical_step_count
            == remaining_decisions * decision_repeat_steps(config)
        ),
        "all_finite": bool(
            np.isfinite(discounted_return)
            and np.all(np.isfinite(error_values))
            and np.all(np.isfinite(force_values))
            and np.all(np.isfinite(normalized_action_trace))
            and np.all(np.isfinite(executed_residual_trace))
        ),
        "numerical_failure_count": int(numerical_failure_count),
        "robot_force_limit_count": int(robot_force_limit_count),
    }


def _tail_returns(rewards: list[float], gamma: float) -> np.ndarray:
    result = np.empty(len(rewards), dtype=np.float64)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + gamma * running
        result[index] = running
    return result


def _value_correlation(predicted: np.ndarray, measured: np.ndarray) -> float | None:
    if np.std(predicted) == 0.0 or np.std(measured) == 0.0:
        return None
    return float(np.corrcoef(predicted, measured)[0, 1])


def _episode_integrity(
    episode: dict[str, Any],
    *,
    expected_decisions: int,
) -> dict[str, bool]:
    histories = episode["histories"]
    branch_rows = [branch for row in histories for branch in row["candidate_branches"]]
    return {
        "exact_decision_checkpoint_count": len(histories) == expected_decisions,
        "exact_eight_candidate_actions_per_history": all(
            len(row["candidate_branches"]) == len(RESIDUAL_GRID) for row in histories
        ),
        "candidate_grid_exact": all(
            np.array_equal(
                np.asarray(
                    [branch["candidate_residual"] for branch in row["candidate_branches"]]
                ),
                RESIDUAL_GRID,
            )
            for row in histories
        ),
        "candidate_applied_for_exactly_first_decision": all(
            np.isclose(
                branch["result"]["residual_action_trace"][0],
                branch["candidate_residual"],
                rtol=0.0,
                atol=1e-6,
            )
            for branch in branch_rows
        ),
        "all_candidate_branches_complete": all(
            branch["result"]["complete"] for branch in branch_rows
        ),
        "all_candidate_branches_finite": all(
            branch["result"]["all_finite"] for branch in branch_rows
        ),
        "zero_candidate_branch_numerical_failures": all(
            branch["result"]["numerical_failure_count"] == 0 for branch in branch_rows
        ),
        "zero_candidate_branch_robot_force_limits": all(
            branch["result"]["robot_force_limit_count"] == 0 for branch in branch_rows
        ),
        "all_exact_policy_branches_complete_and_finite": all(
            row["exact_policy_branch"]["complete"]
            and row["exact_policy_branch"]["all_finite"]
            for row in histories
        ),
        "exact_policy_branch_matches_frozen_policy_tail": all(
            row["exact_policy_tail_absolute_difference"] <= 1e-8
            for row in histories
        ),
        "full_frozen_policy_episode_complete": bool(episode["complete"]),
        "full_frozen_policy_episode_finite": bool(episode["finite"]),
        "zero_full_episode_robot_force_limits": (
            episode["robot_force_limit_count"] == 0
        ),
    }


def _collect_episode(
    config: V10EnvConfig,
    learner: Stage1SACLearner,
    *,
    scenario: Any,
    episode_index: int,
) -> dict[str, Any]:
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=source_run.VALIDATION_SEED,
        scenarios=(scenario,),
        allowed_gaze_trials=source_run.VALIDATION_GAZE_SOURCES,
    )
    histories: list[dict[str, Any]] = []
    actual_rewards: list[float] = []
    actual_actions: list[float] = []
    history_observations: list[np.ndarray] = []
    history_previous_actions: list[np.ndarray] = []
    previous_action = np.zeros(learner.action_dim, dtype=np.float32)
    hidden = None
    robot_force_limit_count = 0
    terminated = False
    truncated = False
    try:
        observation, reset_info = env.reset(seed=source_run.VALIDATION_SEED)
        info = reset_info
        normalized_grid = np.stack(
            [
                env.action_contract.residual_to_normalized([residual]).astype(
                    np.float32
                )
                for residual in RESIDUAL_GRID
            ]
        )
        total_decisions = decisions_per_episode(config)
        for decision_index in range(total_decisions):
            history_observations.append(np.asarray(observation, dtype=np.float32))
            history_previous_actions.append(previous_action.copy())
            policy_action, next_hidden = learner.deterministic_action(
                observation, previous_action, hidden
            )
            critic_values = learner.critic_action_values(
                np.stack(history_observations),
                np.stack(history_previous_actions),
                normalized_grid,
            )
            critic_policy_value = float(
                learner.critic_action_values(
                    np.stack(history_observations),
                    np.stack(history_previous_actions),
                    policy_action.reshape(1, -1),
                )[0]
            )
            remaining = total_decisions - decision_index
            candidate_branches = []
            for residual, normalized, critic_value in zip(
                RESIDUAL_GRID, normalized_grid, critic_values, strict=True
            ):
                result = _run_branch(
                    learner,
                    env,
                    next_hidden,
                    normalized,
                    remaining_decisions=remaining,
                    config=config,
                )
                candidate_branches.append(
                    {
                        "candidate_residual": float(residual),
                        "candidate_normalized_action": float(normalized[0]),
                        "critic_predicted_return": float(critic_value),
                        "result": result,
                    }
                )
            exact_policy_branch = _run_branch(
                learner,
                env,
                next_hidden,
                policy_action,
                remaining_decisions=remaining,
                config=config,
            )
            measured = np.asarray(
                [branch["result"]["discounted_return"] for branch in candidate_branches]
            )
            measured_best_index = int(np.argmax(measured))
            critic_best_index = int(np.argmax(critic_values))
            policy_residual = float(
                env.action_contract.normalized_to_residual(policy_action)[0]
            )
            nearest_policy_index = int(np.argmin(np.abs(RESIDUAL_GRID - policy_residual)))
            raw = info["raw_observation"]
            current_residual = float(env.unwrapped.previous_action[0])
            current_k = float(env.unwrapped.base_parameters.k[0] * (1.0 + current_residual))
            histories.append(
                {
                    "decision_index": int(decision_index),
                    "time_seconds": float(decision_index * 0.5),
                    "current_state": {
                        "tracking_error_m": float(raw["e_current_m"]),
                        "tracking_error_rate_mps": float(raw["e_rate_mps"]),
                        "error_xy_m": [float(raw["error_x_m"]), float(raw["error_y_m"])],
                        "target_position_m": [
                            float(raw["target_x_m"]),
                            float(raw["target_y_m"]),
                        ],
                        "target_velocity_mps": [
                            float(raw["target_vx_mps"]),
                            float(raw["target_vy_mps"]),
                        ],
                        "gaze_relative_error": float(raw["e_c_relative"]),
                        "current_applied_residual": current_residual,
                        "current_applied_k_n_per_m": current_k,
                    },
                    "frozen_policy_action": {
                        "normalized": float(policy_action[0]),
                        "residual": policy_residual,
                        "nearest_grid_residual": float(RESIDUAL_GRID[nearest_policy_index]),
                        "critic_predicted_return": critic_policy_value,
                    },
                    "candidate_branches": candidate_branches,
                    "exact_policy_branch": exact_policy_branch,
                    "measured_grid_best_residual": float(
                        RESIDUAL_GRID[measured_best_index]
                    ),
                    "measured_grid_best_return": float(measured[measured_best_index]),
                    "critic_predicted_best_residual": float(
                        RESIDUAL_GRID[critic_best_index]
                    ),
                    "nearest_grid_policy_matches_measured_best": bool(
                        nearest_policy_index == measured_best_index
                    ),
                    "critic_best_matches_measured_best": bool(
                        critic_best_index == measured_best_index
                    ),
                    "exact_policy_regret_to_measured_grid_best": float(
                        measured[measured_best_index]
                        - exact_policy_branch["discounted_return"]
                    ),
                    "candidate_value_correlation": _value_correlation(
                        critic_values, measured
                    ),
                }
            )

            next_observation, reward, terminated, truncated, info = env.step(
                policy_action
            )
            actual_rewards.append(float(reward))
            actual_actions.append(float(policy_action[0]))
            robot_force_limit_count += int(bool(info["robot_force_limited"]))
            observation = next_observation
            previous_action = policy_action.copy()
            hidden = next_hidden
            if terminated or truncated:
                break
    finally:
        env.close()

    tail_returns = _tail_returns(actual_rewards, learner.macro_gamma)
    for row, actual_tail in zip(histories, tail_returns, strict=True):
        difference = abs(row["exact_policy_branch"]["discounted_return"] - actual_tail)
        row["actual_frozen_policy_tail_return"] = float(actual_tail)
        row["exact_policy_tail_absolute_difference"] = float(difference)

    return {
        "episode_index": int(episode_index),
        "scenario": {
            "scenario_id": int(scenario.scenario_id),
            "group_id": int(scenario.group_id),
            "ability": float(scenario.ability),
            "response_branch": str(scenario.response_branch),
            "initial_phase_rad": float(scenario.initial_phase_rad),
            "trajectory_period_seconds": float(scenario.trajectory_period_seconds),
            "initial_tracking_error_m": float(scenario.initial_tracking_error_m),
            "episode_seed": int(reset_info["training_episode_seed"]),
            "gaze_source_sequence_index": int(
                reset_info["training_gaze_source_sequence_index"]
            ),
            "gaze_source_start_index": int(
                reset_info["training_gaze_source_start_index"]
            ),
        },
        "histories": histories,
        "frozen_policy_normalized_actions": actual_actions,
        "frozen_policy_discounted_return": float(tail_returns[0]),
        "decision_count": len(actual_actions),
        "complete": bool(
            truncated
            and not terminated
            and len(actual_actions) == decisions_per_episode(config)
        ),
        "finite": bool(
            np.all(np.isfinite(actual_rewards))
            and np.all(np.isfinite(actual_actions))
        ),
        "robot_force_limit_count": int(robot_force_limit_count),
    }


def _aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    histories = [row for episode in episodes for row in episode["histories"]]
    regrets = np.asarray(
        [row["exact_policy_regret_to_measured_grid_best"] for row in histories],
        dtype=np.float64,
    )
    correlations = np.asarray(
        [
            row["candidate_value_correlation"]
            for row in histories
            if row["candidate_value_correlation"] is not None
        ],
        dtype=np.float64,
    )

    def counts(values: list[float]) -> dict[str, int]:
        return {
            f"{residual:+.2f}": int(np.sum(np.isclose(values, residual)))
            for residual in RESIDUAL_GRID
        }

    return {
        "episode_count": len(episodes),
        "history_count": len(histories),
        "mean_exact_policy_regret": float(np.mean(regrets)),
        "median_exact_policy_regret": float(np.median(regrets)),
        "maximum_exact_policy_regret": float(np.max(regrets)),
        "nearest_grid_policy_selection_accuracy": float(
            np.mean(
                [
                    row["nearest_grid_policy_matches_measured_best"]
                    for row in histories
                ]
            )
        ),
        "critic_grid_selection_accuracy": float(
            np.mean([row["critic_best_matches_measured_best"] for row in histories])
        ),
        "mean_candidate_value_correlation": (
            float(np.mean(correlations)) if len(correlations) else None
        ),
        "nearest_grid_policy_action_counts": counts(
            [row["frozen_policy_action"]["nearest_grid_residual"] for row in histories]
        ),
        "measured_best_action_counts": counts(
            [row["measured_grid_best_residual"] for row in histories]
        ),
        "critic_predicted_best_action_counts": counts(
            [row["critic_predicted_best_residual"] for row in histories]
        ),
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError("one-step closed-loop audit report already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    learner, model_payload = _load_learner(config)
    initial_update_count = learner.update_count
    episodes = []
    first_episode_integrity: dict[str, bool] | None = None
    for episode_index, scenario in enumerate(source_run._validation_scenarios()):
        episode = _collect_episode(
            config,
            learner,
            scenario=scenario,
            episode_index=episode_index,
        )
        integrity = _episode_integrity(
            episode,
            expected_decisions=decisions_per_episode(config),
        )
        episode["integrity_checks"] = integrity
        episodes.append(episode)
        if episode_index == 0:
            first_episode_integrity = integrity
            if not all(integrity.values()):
                break

    assert first_episode_integrity is not None
    aggregate = _aggregate(episodes)
    report_contract = {
        "patient_specific_branch_outcomes_reported": all(
            len(episode["histories"]) > 0 for episode in episodes
        ),
        "per_history_regret_reported": all(
            "exact_policy_regret_to_measured_grid_best" in row
            for episode in episodes
            for row in episode["histories"]
        ),
        "per_history_selection_accuracy_reported": all(
            "nearest_grid_policy_matches_measured_best" in row
            for episode in episodes
            for row in episode["histories"]
        ),
    }
    assert_patient_specific_primary_gates(report_contract)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": (
            "frozen-policy one-decision candidate action followed by "
            "closed-loop policy continuation"
        ),
        "training_or_parameter_updates": 0,
        "model_update_count_before": int(initial_update_count),
        "model_update_count_after": int(learner.update_count),
        "candidate_residual_grid": RESIDUAL_GRID.tolist(),
        "decision_interval_seconds": 0.5,
        "episode_duration_seconds": float(config.episode_seconds),
        "first_episode_integrity_passed": bool(all(first_episode_integrity.values())),
        "second_episode_run_only_after_first_integrity_passed": True,
        "quality_pass_threshold_defined": False,
        "patient_specific_report_contract": report_contract,
        "aggregate": aggregate,
        "episodes": episodes,
        "model_metadata": {
            "eligible_for_continuation_at_training_time": bool(
                model_payload["eligible_for_continuation"]
            ),
            "critic_head_activation": learner.critic_head_activation,
            "critic_value_mean": learner.critic_value_mean,
            "critic_value_scale": learner.critic_value_scale,
        },
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (CONFIG, MODEL, Path(__file__))
        },
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "runtime_seconds": report["runtime_seconds"],
                "episodes_run": len(episodes),
                "first_episode_integrity_passed": report[
                    "first_episode_integrity_passed"
                ],
                "history_count": aggregate["history_count"],
                "mean_exact_policy_regret": aggregate[
                    "mean_exact_policy_regret"
                ],
                "nearest_grid_policy_selection_accuracy": aggregate[
                    "nearest_grid_policy_selection_accuracy"
                ],
                "critic_grid_selection_accuracy": aggregate[
                    "critic_grid_selection_accuracy"
                ],
                "mean_candidate_value_correlation": aggregate[
                    "mean_candidate_value_correlation"
                ],
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
