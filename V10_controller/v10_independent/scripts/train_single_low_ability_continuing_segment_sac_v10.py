"""Small continuous-segment recurrent SAC experiment.

The approved 25 s physical/gaze progress scale is retained.  Two 25 s learner
chunks are collected without resetting patient, gaze, mechanics, or recurrent
policy state.  The logical boundary is a truncation for storage only and keeps
Bellman bootstrapping enabled.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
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

import audit_frozen_policy_one_step_closed_loop_v10 as branch_audit  # noqa: E402
import train_single_low_ability_closed_loop_sac_v10 as baseline  # noqa: E402
import train_single_low_ability_finite_episode_sac_v10 as finite  # noqa: E402
from audit_continuous_segment_boundary_v10 import (  # noqa: E402
    CHUNK_COUNT,
    CHUNK_DECISIONS,
    MaskArtificialTimeLimit,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
REPORT = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.json"
MODEL = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.model.pt"
REPLAY = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.replay.npz"
RESUME = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.resume.pt"

TOTAL_EPISODES = 32
COVERAGE_EPISODES = 8
LEARNING_EPISODES = TOTAL_EPISODES - COVERAGE_EPISODES
UPDATES_PER_LEARNING_EPISODE = 50
BATCH_SIZE = 8
BURN_IN_STEPS = 1
UNROLL_STEPS = CHUNK_COUNT * CHUNK_DECISIONS - BURN_IN_STEPS
TRAIN_SEED = 2026080731
TRAIN_SCHEDULER_SEED = 2026080732
TRAIN_SCENARIO_NAMESPACE = 2026080733
VALIDATION_SEED = finite.VALIDATION_SEED
TRAIN_GAZE_SOURCES = set(range(48))
VALIDATION_GAZE_SOURCES = finite.VALIDATION_GAZE_SOURCES
RESIDUAL_GRID = branch_audit.RESIDUAL_GRID.copy()
STREAM_DECISIONS = CHUNK_COUNT * CHUNK_DECISIONS


def _training_scenarios():
    return finite.prior.action_conditioned_training_scenarios(
        abilities=(finite.prior.ABILITY,),
        response_branches=(finite.prior.BRANCH,),
        phases_rad=(0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
        periods_seconds=(8.0, 11.0),
        initial_tracking_error_m=finite.prior.INITIAL_TRACKING_ERROR_M,
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
    )


def _make_env(
    config: V10EnvConfig,
    *,
    scheduler_seed: int,
    scenarios: Any,
    allowed_gaze_trials: set[int],
):
    session = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=scenarios,
        allowed_gaze_trials=allowed_gaze_trials,
    )
    # Mask only the old bookkeeping cutoff. The underlying plant keeps ticking.
    session.env = MaskArtificialTimeLimit(
        session.env,
        total_outer_steps=STREAM_DECISIONS * config.max_steps // CHUNK_DECISIONS,
    )
    return session


def _coverage_actions(env: Any, episode_index: int) -> np.ndarray:
    normalized_grid = np.stack(
        [
            env.action_contract.residual_to_normalized([residual]).astype(np.float32)
            for residual in RESIDUAL_GRID
        ]
    )
    rotation = episode_index % len(normalized_grid)
    return np.stack(
        [
            normalized_grid[
                (rotation + decision // finite.ACTION_BLOCK_DECISIONS)
                % len(normalized_grid)
            ]
            for decision in range(STREAM_DECISIONS)
        ]
    )


def _collect_episode(
    env: Any,
    learner: Stage1SACLearner,
    *,
    episode_index: int,
    coverage_actions: np.ndarray | None,
    deterministic: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    observation, reset_info = env.reset(
        seed=TRAIN_SCHEDULER_SEED if episode_index == 0 else None
    )
    observations = [np.asarray(observation, dtype=np.float32)]
    commanded: list[np.ndarray] = []
    executed: list[np.ndarray] = []
    rewards: list[float] = []
    components: list[list[float]] = []
    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    errors: list[float] = []
    robot_forces: list[float] = []
    patient_forces: list[float] = []
    residuals: list[float] = []
    force_limits = 0
    physical_steps = 0
    hidden = None
    previous_action = np.zeros(learner.action_dim, dtype=np.float32)
    for decision in range(STREAM_DECISIONS):
        if coverage_actions is not None:
            action = coverage_actions[decision].copy()
        elif deterministic:
            action, next_hidden = learner.deterministic_action(
                observation, previous_action, hidden
            )
        else:
            action, next_hidden = learner.stochastic_action(
                observation, previous_action, hidden
            )
        next_observation, reward, terminated, truncated, info = env.step(action)
        executed_action = np.asarray(info["normalized_policy_action"], dtype=np.float32)
        observations.append(np.asarray(next_observation, dtype=np.float32))
        commanded.append(action.copy())
        executed.append(executed_action.copy())
        rewards.append(float(reward))
        components.append(
            [float(info[name]) for name in baseline.REWARD_COMPONENTS]
        )
        terminated_values.append(bool(terminated))
        truncated_values.append(bool(truncated))
        errors.append(float(info["raw_observation"]["e_current_m"]))
        robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
        patient_forces.append(float(np.linalg.norm(info["patient_active_endpoint_force_n"])))
        residuals.append(float(np.asarray(info["policy_action"])[0]))
        force_limits += int(bool(info["robot_force_limited"]))
        physical_steps += int(info["macro_executed_outer_steps"])
        observation = next_observation
        previous_action = action.copy()
        if coverage_actions is None:
            hidden = next_hidden
        if terminated:
            break
        if truncated and decision != STREAM_DECISIONS - 1:
            raise RuntimeError("continuous stream truncated before its final decision")
    arrays = {
        "observations": np.stack(observations),
        "commanded_actions": np.stack(commanded),
        "executed_actions": np.stack(executed),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "reward_components": np.asarray(components, dtype=np.float64),
        "terminated": np.asarray(terminated_values, dtype=bool),
        "truncated": np.asarray(truncated_values, dtype=bool),
        "tracking_errors_m": np.asarray(errors, dtype=np.float64),
    }
    row = {
        "episode_index": int(episode_index),
        "scenario_id": int(reset_info["training_scenario_id"]),
        "scenario_group_id": int(reset_info["training_scenario_group_id"]),
        "decision_count": len(commanded),
        "physical_step_count": physical_steps,
        "episode_return": float(np.sum(arrays["rewards"], dtype=np.float64)),
        "mean_tracking_error_m": float(np.mean(arrays["tracking_errors_m"])),
        "maximum_tracking_error_m": float(np.max(arrays["tracking_errors_m"])),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_force_n": float(np.mean(patient_forces)),
        "mean_executed_residual": float(np.mean(residuals)),
        "completed": bool(
            len(commanded) == STREAM_DECISIONS
            and bool(arrays["truncated"][-1])
            and not bool(np.any(arrays["terminated"])),
        ),
        "finite": bool(
            all(np.all(np.isfinite(value)) for value in (
                arrays["observations"],
                arrays["commanded_actions"],
                arrays["executed_actions"],
                arrays["rewards"],
                arrays["reward_components"],
            ))
        ),
        "robot_force_limit_count": force_limits,
        "collection_policy": (
            "balanced_2s_action_blocks"
            if coverage_actions is not None
            else ("deterministic" if deterministic else "sac")
        ),
    }
    return arrays, row


def _summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "episode_count": len(rows),
        "mean_return": float(np.mean([row["episode_return"] for row in rows])),
        "mean_tracking_error_m": float(
            np.mean([row["mean_tracking_error_m"] for row in rows])
        ),
        "mean_robot_force_n": float(
            np.mean([row["mean_robot_force_n"] for row in rows])
        ),
        "mean_executed_residual": float(
            np.mean([row["mean_executed_residual"] for row in rows])
        ),
    }


def _evaluate(config: V10EnvConfig, learner: Stage1SACLearner) -> dict[str, Any]:
    scenarios = finite.prior._validation_scenarios()
    env = _make_env(
        config,
        scheduler_seed=VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=VALIDATION_GAZE_SOURCES,
    )
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            _, row = _collect_episode(
                env,
                learner,
                episode_index=episode_index,
                coverage_actions=None,
                deterministic=True,
            )
            rows.append(row)
    finally:
        env.close()
    return {"summary": _summary(rows), "episodes": rows}


def _local_audit(config: V10EnvConfig, learner: Stage1SACLearner, initial: Stage1SACLearner):
    scenarios = finite.prior._validation_scenarios()
    env = _make_env(
        config,
        scheduler_seed=VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=VALIDATION_GAZE_SOURCES,
    )
    grid = np.stack(
        [env.action_contract.residual_to_normalized([r]).astype(np.float32) for r in RESIDUAL_GRID]
    )
    checkpoints = (10, 30, 50, 70, 90)
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=VALIDATION_SEED if episode_index == 0 else None
            )
            previous = np.zeros(learner.action_dim, dtype=np.float32)
            hidden = None
            initial_hidden = None
            obs_history: list[np.ndarray] = []
            prev_history: list[np.ndarray] = []
            for decision in range(STREAM_DECISIONS):
                obs_history.append(np.asarray(observation, dtype=np.float32))
                prev_history.append(previous.copy())
                history_obs = np.stack(obs_history)
                history_prev = np.stack(prev_history)
                action, next_hidden = learner.deterministic_action(
                    observation, previous, hidden
                )
                initial_action, next_initial_hidden = initial.deterministic_action(
                    observation, previous, initial_hidden
                )
                if decision in checkpoints:
                    values = learner.critic_action_values(history_obs, history_prev, grid)
                    initial_values = initial.critic_action_values(
                        history_obs, history_prev, grid
                    )
                    branches = [
                        branch_audit._run_branch(
                            learner,
                            env,
                            next_hidden,
                            candidate,
                            remaining_decisions=STREAM_DECISIONS - decision,
                            config=config,
                        )
                        for candidate in grid
                    ]
                    measured = np.asarray([b["discounted_return"] for b in branches])
                    best = int(np.argmax(measured))
                    policy_branch = branch_audit._run_branch(
                        learner,
                        env,
                        next_hidden,
                        action,
                        remaining_decisions=STREAM_DECISIONS - decision,
                        config=config,
                    )
                    initial_policy_branch = branch_audit._run_branch(
                        learner,
                        env,
                        next_hidden,
                        initial_action,
                        remaining_decisions=STREAM_DECISIONS - decision,
                        config=config,
                    )
                    rows.append(
                        {
                            "episode_index": episode_index,
                            "decision_index": decision,
                            "time_seconds": 0.5 * decision,
                            "tracking_error_m": float(
                                info["raw_observation"]["e_current_m"]
                                if decision > 0
                                else reset_info["raw_observation"]["e_current_m"]
                            ),
                            "trained_policy_regret": float(measured[best] - policy_branch["discounted_return"]),
                            "initial_policy_regret": float(measured[best] - initial_policy_branch["discounted_return"]),
                            "trained_critic_exact_selection": bool(int(np.argmax(values)) == best),
                            "initial_critic_exact_selection": bool(int(np.argmax(initial_values)) == best),
                            "trained_critic_value_correlation": branch_audit._value_correlation(values, measured),
                            "initial_critic_value_correlation": branch_audit._value_correlation(initial_values, measured),
                            "all_branches_complete": bool(all(b["complete"] for b in branches) and initial_policy_branch["complete"]),
                            "all_branches_finite": bool(all(b["all_finite"] for b in branches) and initial_policy_branch["all_finite"]),
                            "robot_force_limit_count": int(sum(b["robot_force_limit_count"] for b in branches) + initial_policy_branch["robot_force_limit_count"]),
                            "measured_best_residual": float(RESIDUAL_GRID[best]),
                            "trained_critic_best_residual": float(RESIDUAL_GRID[int(np.argmax(values))]),
                        }
                    )
                observation, _, terminated, truncated, info = env.step(action)
                previous = action.copy()
                hidden = next_hidden
                initial_hidden = next_initial_hidden
                if terminated or truncated:
                    break
    finally:
        env.close()
    trained_regret = float(np.mean([row["trained_policy_regret"] for row in rows]))
    initial_regret = float(np.mean([row["initial_policy_regret"] for row in rows]))
    trained_corr = float(np.nanmean([row["trained_critic_value_correlation"] for row in rows]))
    initial_corr = float(np.nanmean([row["initial_critic_value_correlation"] for row in rows]))
    return {
        "checkpoint_decisions": list(checkpoints),
        "history_count": len(rows),
        "trained_policy_mean_regret": trained_regret,
        "initial_policy_mean_regret": initial_regret,
        "trained_critic_selection_accuracy": float(np.mean([row["trained_critic_exact_selection"] for row in rows])),
        "initial_critic_selection_accuracy": float(np.mean([row["initial_critic_exact_selection"] for row in rows])),
        "trained_critic_mean_value_correlation": trained_corr,
        "initial_critic_mean_value_correlation": initial_corr,
        "all_branches_complete_and_finite": bool(all(row["all_branches_complete"] and row["all_branches_finite"] for row in rows)),
        "robot_force_limit_count": int(sum(row["robot_force_limit_count"] for row in rows)),
        "histories": rows,
    }


def _save_replay(episodes: list[dict[str, np.ndarray]], rows: list[dict[str, Any]]) -> None:
    np.savez_compressed(
        REPLAY,
        observations=np.stack([item["observations"] for item in episodes]),
        commanded_actions=np.stack([item["commanded_actions"] for item in episodes]),
        executed_actions=np.stack([item["executed_actions"] for item in episodes]),
        rewards=np.stack([item["rewards"] for item in episodes]),
        reward_components=np.stack([item["reward_components"] for item in episodes]),
        terminated=np.stack([item["terminated"] for item in episodes]),
        truncated=np.stack([item["truncated"] for item in episodes]),
        tracking_errors_m=np.stack([item["tracking_errors_m"] for item in episodes]),
        episode_indices=np.asarray([row["episode_index"] for row in rows]),
        scenario_ids=np.asarray([row["scenario_id"] for row in rows]),
        collection_policies=np.asarray([row["collection_policy"] for row in rows]),
    )


def run() -> dict[str, Any]:
    if any(path.exists() for path in (REPORT, MODEL, REPLAY, RESUME)):
        raise FileExistsError("continuing-segment artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    scenarios = _training_scenarios()
    env = _make_env(
        config,
        scheduler_seed=TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=TRAIN_GAZE_SOURCES,
    )
    learner = Stage1SACLearner(
        "recurrent",
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
        critic_head_activation="silu",
    )
    initial = Stage1SACLearner(
        "recurrent",
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
        critic_head_activation="silu",
    )
    replay = EpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=STREAM_DECISIONS,
        bootstrap_time_limits=True,
        seed=TRAIN_SEED,
    )
    initial_validation = _evaluate(config, initial)
    episodes: list[dict[str, np.ndarray]] = []
    rows: list[dict[str, Any]] = []
    updates: list[Any] = []
    value_mean = value_scale = None
    try:
        for episode_index in range(TOTAL_EPISODES):
            coverage = (
                _coverage_actions(env, episode_index)
                if episode_index < COVERAGE_EPISODES
                else None
            )
            arrays, row = _collect_episode(
                env,
                learner,
                episode_index=episode_index,
                coverage_actions=coverage,
            )
            if not row["completed"] or not row["finite"]:
                raise RuntimeError("continuous training stream failed")
            if row["robot_force_limit_count"]:
                raise RuntimeError("continuous training used robot force limiting")
            replay.add_episode(
                session_id=f"continuing-low-stable-{episode_index}",
                scenario_group_id="low-ability-stable",
                observations=arrays["observations"],
                commanded_actions=arrays["commanded_actions"],
                executed_actions=arrays["executed_actions"],
                rewards=arrays["rewards"],
                reward_components=arrays["reward_components"],
                terminated=arrays["terminated"],
                truncated=arrays["truncated"],
            )
            episodes.append(arrays)
            rows.append(row)
            if episode_index + 1 == COVERAGE_EPISODES:
                warmup = np.concatenate(
                    [
                        finite.prior.discounted_returns(item["rewards"], learner.macro_gamma)
                        for item in episodes
                    ]
                )
                value_mean = float(np.mean(warmup))
                value_scale = float(np.std(warmup))
                learner.set_critic_value_normalization(value_mean, value_scale)
                initial.set_critic_value_normalization(value_mean, value_scale)
            if episode_index >= COVERAGE_EPISODES:
                for _ in range(UPDATES_PER_LEARNING_EPISODE):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    if not result.all_finite:
                        raise RuntimeError("continuous SAC update became non-finite")
                    updates.append(result)
            if (episode_index + 1) % len(scenarios) == 0:
                torch.save(
                    {
                        "learner": learner.state_dict(),
                        "actor_optimizer": learner.actor_optimizer.state_dict(),
                        "critic_optimizer": learner.critic_optimizer.state_dict(),
                        "alpha_optimizer": learner.alpha_optimizer.state_dict(),
                        "completed_episode_count": episode_index + 1,
                        "updates": [asdict(item) for item in updates],
                    },
                    RESUME,
                )
                print(json.dumps({"completed_episodes": episode_index + 1, "updates": learner.update_count}), flush=True)
    finally:
        env.close()
    assert value_mean is not None and value_scale is not None
    trained_validation = _evaluate(config, learner)
    local = _local_audit(config, learner, initial)
    paired_gains = np.asarray(
        [
            trained["episode_return"] - before["episode_return"]
            for trained, before in zip(
                trained_validation["episodes"], initial_validation["episodes"], strict=True
            )
        ]
    )
    counts = {str(sid): int(sum(row["scenario_id"] == sid for row in rows)) for sid in sorted({row["scenario_id"] for row in rows})}
    gates = {
        "patient_specific_same_history_policy_regret_improved": local["trained_policy_mean_regret"] < local["initial_policy_mean_regret"],
        "patient_specific_same_history_critic_correlation_improved": local["trained_critic_mean_value_correlation"] > local["initial_critic_mean_value_correlation"],
        "both_complete_validation_session_returns_improved": bool(np.all(paired_gains > 0.0)),
        "trained_validation_tracking_within_20mm": trained_validation["summary"]["mean_tracking_error_m"] <= 0.020,
        "all_training_and_audit_branches_complete_and_finite": bool(len(rows) == TOTAL_EPISODES and len(updates) == LEARNING_EPISODES * UPDATES_PER_LEARNING_EPISODE and local["all_branches_complete_and_finite"]),
        "zero_robot_force_limits": bool(all(row["robot_force_limit_count"] == 0 for row in rows) and local["robot_force_limit_count"] == 0),
        "equal_scenario_episode_exposure": bool(len(counts) == len(scenarios) and len(set(counts.values())) == 1),
        "continuing_segment_bootstrap_semantics_exact": bool(replay.bootstrap_time_limits and all(not bool(value) for item in episodes for value in item["truncated"][:-1])),
    }
    assert_patient_specific_primary_gates(gates)
    objective_met = bool(all(gates.values()))
    _save_replay(episodes, rows)
    torch.save({"learner": learner.state_dict(), "training_objective_met": objective_met}, MODEL)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "scope": "32-session two-chunk continuing single-low-ability recurrent SAC",
        "runtime_seconds": time.perf_counter() - started,
        "stream_contract": {"chunk_seconds": 25.0, "chunk_count": CHUNK_COUNT, "decisions_per_stream": STREAM_DECISIONS, "bootstrap_time_limits": True, "cross_segment_state_carry": True, "full_stream_burn_in": BURN_IN_STEPS},
        "training": {"episode_count": TOTAL_EPISODES, "coverage_episode_count": COVERAGE_EPISODES, "learning_episode_count": LEARNING_EPISODES, "joint_update_count": len(updates), "scenario_counts": counts, "value_mean": value_mean, "value_scale": value_scale},
        "initial_validation": initial_validation,
        "trained_validation": trained_validation,
        "paired_return_gains": paired_gains.tolist(),
        "local_history_audit": local,
        "primary_gates": gates,
        "training_objective_met": objective_met,
        "artifacts": {"model": str(MODEL), "replay": str(REPLAY), "resume_checkpoint": str(RESUME)},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "training_objective_met": objective_met, "runtime_seconds": report["runtime_seconds"], "paired_return_gains": report["paired_return_gains"], "local_history_audit": {key: local[key] for key in ("trained_policy_mean_regret", "initial_policy_mean_regret", "trained_critic_selection_accuracy", "initial_critic_selection_accuracy")}}, indent=2))
    return report


def reevaluate_saved() -> dict[str, Any]:
    """Correct the same-history comparison without repeating training."""

    if not REPORT.exists() or not MODEL.exists():
        raise FileNotFoundError("completed continuing-segment artifacts are required")
    config = V10EnvConfig.from_yaml(CONFIG)
    probe = _make_env(
        config,
        scheduler_seed=VALIDATION_SEED,
        scenarios=finite.prior._validation_scenarios(),
        allowed_gaze_trials=VALIDATION_GAZE_SOURCES,
    )
    observation_dim = int(probe.observation_space.shape[0])
    action_dim = int(probe.action_space.shape[0])
    macro_gamma = probe.macro_discount_gamma
    probe.close()

    payload = torch.load(MODEL, map_location="cpu", weights_only=False)
    state = payload["learner"]
    learner = Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=TRAIN_SEED,
        macro_gamma=macro_gamma,
        critic_head_activation=state["critic_head_activation"],
        critic_value_mean=state["critic_value_mean"],
        critic_value_scale=state["critic_value_scale"],
    )
    learner.actor.load_state_dict(state["actor"])
    learner.critics.load_state_dict(state["critics"])
    learner.target_critics.load_state_dict(state["target_critics"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])

    initial = Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=TRAIN_SEED,
        macro_gamma=macro_gamma,
        critic_head_activation=state["critic_head_activation"],
        critic_value_mean=state["critic_value_mean"],
        critic_value_scale=state["critic_value_scale"],
    )
    local = _local_audit(config, learner, initial)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    report["local_history_audit"] = local
    gates = report["primary_gates"]
    gates["patient_specific_same_history_policy_regret_improved"] = bool(
        local["trained_policy_mean_regret"] < local["initial_policy_mean_regret"]
    )
    gates["patient_specific_same_history_critic_correlation_improved"] = bool(
        local["trained_critic_mean_value_correlation"]
        > local["initial_critic_mean_value_correlation"]
    )
    gates["all_training_and_audit_branches_complete_and_finite"] = bool(
        gates["all_training_and_audit_branches_complete_and_finite"]
        and local["all_branches_complete_and_finite"]
    )
    gates["zero_robot_force_limits"] = bool(
        gates["zero_robot_force_limits"]
        and local["robot_force_limit_count"] == 0
    )
    assert_patient_specific_primary_gates(gates)
    report["training_objective_met"] = bool(all(gates.values()))
    report["evaluation_correction"] = {
        "corrected_at": datetime.now(timezone.utc).isoformat(),
        "training_repeated": False,
        "reason": (
            "Both first-action comparisons now use the same frozen trained "
            "policy for the remaining continuous stream."
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "training_repeated": False,
                "training_objective_met": report["training_objective_met"],
                "trained_policy_mean_regret": local["trained_policy_mean_regret"],
                "initial_policy_mean_regret": local["initial_policy_mean_regret"],
                "trained_critic_selection_accuracy": local[
                    "trained_critic_selection_accuracy"
                ],
                "trained_critic_mean_value_correlation": local[
                    "trained_critic_mean_value_correlation"
                ],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    if "--reevaluate-only" in sys.argv[1:]:
        reevaluate_saved()
    else:
        run()
