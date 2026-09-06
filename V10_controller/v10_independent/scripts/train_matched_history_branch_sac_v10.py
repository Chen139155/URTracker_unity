"""Small SAC pilot with matched-history action branches.

The environment, reward, observation contract, actor/critic architecture and
update count match the continuing-segment pilot. The only collection change is
that two training histories are each forked into all eight registered actions,
and every fork is stored as a complete ordinary replay episode.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import copy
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

import audit_continuing_fixed_future_horizon_v10 as horizon_audit  # noqa: E402
import audit_frozen_policy_one_step_closed_loop_v10 as branch_audit  # noqa: E402
import train_single_low_ability_continuing_segment_sac_v10 as current_run  # noqa: E402
import train_single_low_ability_finite_episode_sac_v10 as finite  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner, SACUpdateResult  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
SOURCE_REPORT = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.json"
BASELINE_EVALUATION = ROOT / "reports" / "E1_DK120_CONTINUING_FIXED_FUTURE_HORIZON_AUDIT.json"
REPORT = ROOT / "reports" / "E1_DK120_MATCHED_HISTORY_BRANCH_SAC.json"
MODEL = ROOT / "reports" / "E1_DK120_MATCHED_HISTORY_BRANCH_SAC.model.pt"
REPLAY = ROOT / "reports" / "E1_DK120_MATCHED_HISTORY_BRANCH_SAC.replay.npz"
RESUME = ROOT / "reports" / "E1_DK120_MATCHED_HISTORY_BRANCH_SAC.resume.pt"

SCENARIO_CHECKPOINTS = ((0, 30), (5, 70))
STREAM_DECISIONS = current_run.STREAM_DECISIONS
BATCH_SIZE = current_run.BATCH_SIZE
UPDATES = 1200
TRAIN_SEED = current_run.TRAIN_SEED
TRAIN_SCHEDULER_SEED = current_run.TRAIN_SCHEDULER_SEED
RESIDUAL_GRID = branch_audit.RESIDUAL_GRID.copy()


def _save_hash(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_state_sha256(state: dict[str, Any]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for section in ("actor", "critics", "target_critics"):
        for name, value in sorted(state[section].items()):
            digest.update(section.encode("ascii"))
            digest.update(name.encode("utf-8"))
            digest.update(value.detach().cpu().numpy().tobytes())
    digest.update(state["log_alpha"].detach().cpu().numpy().tobytes())
    digest.update(str(int(state["update_count"])).encode("ascii"))
    return digest.hexdigest()


def _new_learner(
    config: V10EnvConfig,
    observation_dim: int,
    action_dim: int,
    *,
    value_mean: float,
    value_scale: float,
) -> Stage1SACLearner:
    return Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=TRAIN_SEED,
        macro_gamma=config.reward_discount_gamma_per_decision,
        critic_head_activation="silu",
        critic_value_mean=value_mean,
        critic_value_scale=value_scale,
    )


def _new_env(
    config: V10EnvConfig,
    scenario: Any,
    *,
    scheduler_seed: int,
):
    session = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=(scenario,),
        allowed_gaze_trials=current_run.TRAIN_GAZE_SOURCES,
    )
    session.env = current_run.MaskArtificialTimeLimit(
        session.env,
        total_outer_steps=STREAM_DECISIONS
        * config.max_steps
        // current_run.CHUNK_DECISIONS,
    )
    return session


def _step_arrays(
    info: dict[str, Any],
    reward: float,
    terminated: bool,
    truncated: bool,
    observation: np.ndarray,
    action: np.ndarray,
    *,
    executed: np.ndarray,
    baseline: Any,
) -> dict[str, Any]:
    return {
        "observation": np.asarray(observation, dtype=np.float32),
        "commanded": action.copy(),
        "executed": executed.copy(),
        "reward": float(reward),
        "components": [float(info[name]) for name in baseline.REWARD_COMPONENTS],
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }


def _collect_matched_history_branches(
    config: V10EnvConfig,
    learner: Stage1SACLearner,
    scenarios: tuple[Any, ...],
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, Any]]]:
    episodes: list[dict[str, np.ndarray]] = []
    provenance: list[dict[str, Any]] = []
    action_contract = ActionContract(config.action_profile)
    normalized_grid = np.stack(
        [action_contract.residual_to_normalized([value]).astype(np.float32) for value in RESIDUAL_GRID]
    )

    for scenario, checkpoint in zip(scenarios, (30, 70), strict=True):
        base = _new_env(
            config,
            scenario,
            scheduler_seed=TRAIN_SCHEDULER_SEED + int(scenario.scenario_id),
        )
        try:
            observation, reset_info = base.reset(
                seed=TRAIN_SCHEDULER_SEED + int(scenario.scenario_id)
            )
            observations = [np.asarray(observation, dtype=np.float32)]
            previous_actions = [np.zeros(learner.action_dim, dtype=np.float32)]
            commanded: list[np.ndarray] = []
            executed: list[np.ndarray] = []
            rewards: list[float] = []
            components: list[list[float]] = []
            terminated_values: list[bool] = []
            truncated_values: list[bool] = []
            previous_action = np.zeros(learner.action_dim, dtype=np.float32)
            hidden = None
            base_force_limits = 0
            base_numerical_failures = 0
            checkpoint_env: Any | None = None
            checkpoint_prefix: dict[str, Any] | None = None
            for decision in range(STREAM_DECISIONS):
                action, next_hidden = learner.deterministic_action(
                    observation, previous_action, hidden
                )
                if decision == checkpoint:
                    checkpoint_env = copy.deepcopy(base)
                    checkpoint_prefix = {
                        "observations": [item.copy() for item in observations],
                        "previous_actions": [item.copy() for item in previous_actions],
                        "commanded": [item.copy() for item in commanded],
                        "executed": [item.copy() for item in executed],
                        "rewards": list(rewards),
                        "components": [list(item) for item in components],
                        "terminated": list(terminated_values),
                        "truncated": list(truncated_values),
                        "observation": np.asarray(observation, dtype=np.float32).copy(),
                        "previous_action": previous_action.copy(),
                        "hidden": None if hidden is None else hidden.detach().clone(),
                        "next_hidden": next_hidden.detach().clone(),
                        "force_limits": int(base_force_limits),
                        "numerical_failures": int(base_numerical_failures),
                    }
                next_observation, reward, terminated, truncated, info = base.step(action)
                executed_action = np.asarray(info["normalized_policy_action"], dtype=np.float32)
                observations.append(np.asarray(next_observation, dtype=np.float32))
                previous_actions.append(action.copy())
                commanded.append(action.copy())
                executed.append(executed_action.copy())
                rewards.append(float(reward))
                components.append(
                    [float(info[name]) for name in finite.baseline.REWARD_COMPONENTS]
                )
                terminated_values.append(bool(terminated))
                truncated_values.append(bool(truncated))
                base_force_limits += int(bool(info["robot_force_limited"]))
                base_numerical_failures += int(bool(terminated))
                observation = next_observation
                previous_action = action.copy()
                hidden = next_hidden
                if terminated or truncated:
                    break
            if checkpoint_env is None or checkpoint_prefix is None:
                raise RuntimeError("matched-history checkpoint was not reached")

            for action_index, candidate in enumerate(normalized_grid):
                branch = copy.deepcopy(checkpoint_env)
                branch_prefix = checkpoint_prefix
                branch_observations = list(branch_prefix["observations"])
                branch_previous_actions = list(branch_prefix["previous_actions"])
                branch_commanded = list(branch_prefix["commanded"])
                branch_executed = list(branch_prefix["executed"])
                branch_rewards = list(branch_prefix["rewards"])
                branch_components = list(branch_prefix["components"])
                branch_terminated = list(branch_prefix["terminated"])
                branch_truncated = list(branch_prefix["truncated"])
                branch_observation = branch_prefix["observation"].copy()
                branch_previous = branch_prefix["previous_action"].copy()
                branch_hidden = branch_prefix["next_hidden"].detach().clone()
                branch_force_limits = int(branch_prefix["force_limits"])
                branch_numerical_failures = int(branch_prefix["numerical_failures"])
                action = candidate.copy()
                for decision in range(checkpoint, STREAM_DECISIONS):
                    next_observation, reward, terminated, truncated, info = branch.step(action)
                    executed_action = np.asarray(info["normalized_policy_action"], dtype=np.float32)
                    branch_observations.append(np.asarray(next_observation, dtype=np.float32))
                    branch_previous_actions.append(action.copy())
                    branch_commanded.append(action.copy())
                    branch_executed.append(executed_action.copy())
                    branch_rewards.append(float(reward))
                    branch_components.append(
                        [float(info[name]) for name in finite.baseline.REWARD_COMPONENTS]
                    )
                    branch_terminated.append(bool(terminated))
                    branch_truncated.append(bool(truncated))
                    branch_force_limits += int(bool(info["robot_force_limited"]))
                    branch_numerical_failures += int(bool(terminated))
                    branch_observation = next_observation
                    branch_previous = action.copy()
                    if terminated or truncated:
                        if decision != STREAM_DECISIONS - 1:
                            raise RuntimeError("matched branch ended before final decision")
                        break
                    action, branch_hidden = learner.deterministic_action(
                        branch_observation, branch_previous, branch_hidden
                    )
                branch.close()
                if len(branch_commanded) != STREAM_DECISIONS:
                    raise RuntimeError("matched branch has incorrect decision count")
                episodes.append(
                    {
                        "observations": np.stack(branch_observations),
                        "commanded_actions": np.stack(branch_commanded),
                        "executed_actions": np.stack(branch_executed),
                        "rewards": np.asarray(branch_rewards, dtype=np.float64),
                        "reward_components": np.asarray(branch_components, dtype=np.float64),
                        "terminated": np.asarray(branch_terminated, dtype=bool),
                        "truncated": np.asarray(branch_truncated, dtype=bool),
                    }
                )
                provenance.append(
                    {
                        "source_scenario_id": int(scenario.scenario_id),
                        "checkpoint_decision": int(checkpoint),
                        "checkpoint_seconds": float(checkpoint * 0.5),
                        "branch_action_index": int(action_index),
                        "branch_residual": float(RESIDUAL_GRID[action_index]),
                        "initial_error_m": float(
                            reset_info["raw_observation"]["e_current_m"]
                        ),
                        "robot_force_limit_count": int(branch_force_limits),
                        "numerical_failure_count": int(branch_numerical_failures),
                    }
                )
            checkpoint_env.close()
        finally:
            base.close()
    return episodes, provenance


def _save_replay(path: Path, episodes: list[dict[str, np.ndarray]]) -> None:
    np.savez_compressed(
        path,
        observations=np.stack([episode["observations"] for episode in episodes]),
        commanded_actions=np.stack([episode["commanded_actions"] for episode in episodes]),
        executed_actions=np.stack([episode["executed_actions"] for episode in episodes]),
        rewards=np.stack([episode["rewards"] for episode in episodes]),
        reward_components=np.stack([episode["reward_components"] for episode in episodes]),
        terminated=np.stack([episode["terminated"] for episode in episodes]),
        truncated=np.stack([episode["truncated"] for episode in episodes]),
    )


def _evaluate_candidate(
    config: V10EnvConfig,
    learner: Stage1SACLearner,
) -> dict[str, Any]:
    scenarios = finite.prior._validation_scenarios()
    session = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=current_run.VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=current_run.VALIDATION_GAZE_SOURCES,
    )
    session.env = current_run.MaskArtificialTimeLimit(
        session.env,
        total_outer_steps=STREAM_DECISIONS * config.max_steps // current_run.CHUNK_DECISIONS,
    )
    grid = np.stack(
        [session.action_contract.residual_to_normalized([value]).astype(np.float32) for value in RESIDUAL_GRID]
    )
    rows: list[dict[str, Any]] = []
    try:
        for episode_index, scenario in enumerate(scenarios):
            observation, reset_info = session.reset(
                seed=current_run.VALIDATION_SEED if episode_index == 0 else None
            )
            previous_action = np.zeros(learner.action_dim, dtype=np.float32)
            hidden = None
            observations = [np.asarray(observation, dtype=np.float32)]
            previous_actions = [previous_action.copy()]
            for decision in range(STREAM_DECISIONS):
                action, next_hidden = learner.deterministic_action(
                    observation, previous_action, hidden
                )
                if decision in current_run.CHECKPOINTS if hasattr(current_run, "CHECKPOINTS") else decision in (30, 70):
                    critic_values = learner.critic_action_values(
                        np.stack(observations), np.stack(previous_actions), grid
                    )
                    branches = [
                        horizon_audit._run_fixed_horizon_branch(
                            learner, session, next_hidden, candidate, config=config
                        )
                        for candidate in grid
                    ]
                    actor_branch = horizon_audit._run_fixed_horizon_branch(
                        learner, session, next_hidden, action, config=config
                    )
                    prefix = "30"
                    measured = np.asarray(
                        [branch["prefix_discounted_returns"][prefix] for branch in branches],
                        dtype=np.float64,
                    )
                    critic_best_index = int(np.argmax(critic_values))
                    centered_predicted = critic_values - np.mean(critic_values)
                    centered_measured = measured - np.mean(measured)
                    rows.append(
                        {
                            "episode_index": int(episode_index),
                            "scenario_id": int(scenario.scenario_id),
                            "decision_index": int(decision),
                            "critic_values": critic_values.tolist(),
                            "measured_returns_15s": measured.tolist(),
                            "critic_best_residual": float(RESIDUAL_GRID[critic_best_index]),
                            "measured_best_residual": float(RESIDUAL_GRID[int(np.argmax(measured))]),
                            "critic_selection_correct": bool(np.argmax(critic_values) == np.argmax(measured)),
                            "critic_selected_regret_15s": float(
                                np.max(measured) - measured[critic_best_index]
                            ),
                            "curve_correlation": float(np.corrcoef(critic_values, measured)[0, 1]),
                            "centered_curve_rmse": float(np.sqrt(np.mean((centered_predicted - centered_measured) ** 2))),
                            "actor_residual": float(session.action_contract.normalized_to_residual(action)[0]),
                            "actor_regret_15s": float(
                                np.max(measured)
                                - actor_branch["prefix_discounted_returns"][prefix]
                            ),
                            "actor_mean_tracking_error_m": float(
                                actor_branch["mean_tracking_error_m"]
                            ),
                            "actor_maximum_tracking_error_m": float(
                                actor_branch["maximum_tracking_error_m"]
                            ),
                            "actor_mean_robot_force_n": float(
                                actor_branch["mean_robot_force_n"]
                            ),
                            "all_branches_complete_and_finite": bool(
                                all(branch["complete"] and branch["all_finite"] for branch in branches)
                                and actor_branch["complete"]
                                and actor_branch["all_finite"]
                            ),
                            "robot_force_limit_count": int(
                                sum(branch["robot_force_limit_count"] for branch in branches)
                                + actor_branch["robot_force_limit_count"]
                            ),
                        }
                    )
                next_observation, _, terminated, truncated, info = session.step(action)
                observations.append(np.asarray(next_observation, dtype=np.float32))
                previous_actions.append(action.copy())
                previous_action = action.copy()
                observation = next_observation
                hidden = next_hidden
                if terminated or truncated:
                    break
    finally:
        session.close()
    return {
        "history_count": len(rows),
        "rows": rows,
        "mean_curve_correlation": float(np.mean([row["curve_correlation"] for row in rows])),
        "selection_accuracy": float(np.mean([row["critic_selection_correct"] for row in rows])),
        "mean_critic_selected_regret_15s": float(
            np.mean([row["critic_selected_regret_15s"] for row in rows])
        ),
        "mean_actor_regret_15s": float(np.mean([row["actor_regret_15s"] for row in rows])),
    }


def run() -> dict[str, Any]:
    required = (CONFIG, SOURCE_REPORT, BASELINE_EVALUATION)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if any(path.exists() for path in (REPORT, MODEL, REPLAY, RESUME)):
        raise FileExistsError("matched-history SAC artifact already exists")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    baseline_evaluation = json.loads(BASELINE_EVALUATION.read_text(encoding="utf-8"))
    value_mean = float(source["training"]["value_mean"])
    value_scale = float(source["training"]["value_scale"])
    scenarios = tuple(current_run._training_scenarios()[index] for index in (0, 5))
    probe = _new_env(config, scenarios[0], scheduler_seed=TRAIN_SCHEDULER_SEED)
    learner = _new_learner(
        config,
        int(probe.observation_space.shape[0]),
        int(probe.action_space.shape[0]),
        value_mean=value_mean,
        value_scale=value_scale,
    )
    probe.close()
    episodes, provenance = _collect_matched_history_branches(config, learner, scenarios)
    if len(episodes) != 16:
        raise RuntimeError("matched branch collection did not produce 16 episodes")
    replay = EpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=current_run.BURN_IN_STEPS,
        unroll_steps=current_run.UNROLL_STEPS,
        expected_episode_steps=STREAM_DECISIONS,
        bootstrap_time_limits=True,
        seed=TRAIN_SEED,
    )
    for index, episode in enumerate(episodes):
        replay.add_episode(
            session_id=f"matched-history-branch-{index}",
            scenario_group_id=f"scenario-{provenance[index]['source_scenario_id']}",
            **episode,
        )
    updates: list[SACUpdateResult] = []
    for _ in range(UPDATES):
        result = learner.update(replay.sample(BATCH_SIZE))
        if not result.all_finite:
            raise RuntimeError("matched-history SAC update became non-finite")
        updates.append(result)
    evaluation = _evaluate_candidate(config, learner)
    baseline_15s = baseline_evaluation["summary_by_horizon"]["30"]
    baseline_critic_regrets = []
    for row in baseline_evaluation["rows"]:
        prefix = row["prefixes"]["30"]
        measured = np.asarray(prefix["measured_returns"], dtype=np.float64)
        baseline_critic_regrets.append(
            float(np.max(measured) - measured[int(np.argmax(row["critic_values"]))])
        )
    comparison = {
        "baseline_mean_curve_correlation": float(
            baseline_15s["mean_action_curve_correlation"]
        ),
        "candidate_mean_curve_correlation": evaluation["mean_curve_correlation"],
        "correlation_change": float(
            evaluation["mean_curve_correlation"]
            - baseline_15s["mean_action_curve_correlation"]
        ),
        "baseline_selection_accuracy": float(
            baseline_15s["critic_selection_accuracy"]
        ),
        "candidate_selection_accuracy": evaluation["selection_accuracy"],
        "baseline_mean_critic_selected_regret": float(
            np.mean(baseline_critic_regrets)
        ),
        "candidate_mean_critic_selected_regret": evaluation[
            "mean_critic_selected_regret_15s"
        ],
        "critic_selected_regret_change": float(
            evaluation["mean_critic_selected_regret_15s"]
            - np.mean(baseline_critic_regrets)
        ),
        "baseline_mean_actor_regret": float(baseline_15s["mean_actor_regret"]),
        "candidate_mean_actor_regret": evaluation["mean_actor_regret_15s"],
        "actor_regret_change": float(
            evaluation["mean_actor_regret_15s"]
            - baseline_15s["mean_actor_regret"]
        ),
    }
    integrity = {
        "exactly_sixteen_complete_episodes": len(episodes) == 16,
        "all_collection_values_finite": bool(
            all(
                np.all(np.isfinite(episode[name]))
                for episode in episodes
                for name in (
                    "observations",
                    "commanded_actions",
                    "executed_actions",
                    "rewards",
                    "reward_components",
                )
            )
        ),
        "zero_collection_numerical_failures": all(
            row["numerical_failure_count"] == 0 for row in provenance
        ),
        "zero_collection_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in provenance
        ),
        "all_evaluation_branches_complete_and_finite": all(
            row["all_branches_complete_and_finite"] for row in evaluation["rows"]
        ),
        "zero_evaluation_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in evaluation["rows"]
        ),
        "all_updates_finite": bool(all(item.all_finite for item in updates)),
    }
    report = {
        "project": "V10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "small joint SAC pilot using matched-history full-episode branches",
        "collection": {
            "source_scenarios": [int(scenario.scenario_id) for scenario in scenarios],
            "checkpoint_decisions": [30, 70],
            "branch_actions_per_history": len(RESIDUAL_GRID),
            "complete_episode_count": len(episodes),
            "provenance": provenance,
        },
        "training": {
            "joint_update_count": len(updates),
            "batch_size": BATCH_SIZE,
            "burn_in_steps": current_run.BURN_IN_STEPS,
            "unroll_steps": current_run.UNROLL_STEPS,
            "value_mean_reused_from_source": value_mean,
            "value_scale_reused_from_source": value_scale,
            "last_100_mean_critic_loss": float(np.mean([item.critic_loss for item in updates[-100:]])),
            "last_100_mean_actor_loss": float(np.mean([item.actor_loss for item in updates[-100:]])),
            "all_updates_finite": bool(all(item.all_finite for item in updates)),
        },
        "evaluation": evaluation,
        "comparison_to_saved_baseline": comparison,
        "artifacts": {"model": str(MODEL), "replay": str(REPLAY), "resume": str(RESUME)},
        "integrity": integrity,
    }
    torch.save(
        {
            "learner": learner.state_dict(),
            "actor_optimizer": learner.actor_optimizer.state_dict(),
            "critic_optimizer": learner.critic_optimizer.state_dict(),
            "alpha_optimizer": learner.alpha_optimizer.state_dict(),
            "completed_episode_count": len(episodes),
            "updates": [asdict(item) for item in updates],
        },
        RESUME,
    )
    torch.save({"learner": learner.state_dict()}, MODEL)
    _save_replay(REPLAY, episodes)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "runtime_seconds": report["runtime_seconds"],
                "integrity": integrity,
                "comparison_to_saved_baseline": comparison,
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    run()
