"""Train the approved finite-episode single-patient SAC experiment."""

from __future__ import annotations

from dataclasses import asdict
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

import audit_frozen_policy_one_step_closed_loop_v10 as branch_audit  # noqa: E402
import train_single_low_ability_closed_loop_sac_v10 as baseline  # noqa: E402
import train_single_low_ability_value_normalized_sac_v10 as prior  # noqa: E402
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
REPORT = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_FINITE_EPISODE_SAC.json"
MODEL = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_FINITE_EPISODE_SAC.model.pt"
REPLAY = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_FINITE_EPISODE_SAC.replay.npz"
RESUME = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_FINITE_EPISODE_SAC.resume.pt"

TOTAL_EPISODES = 80
COVERAGE_EPISODES = 16
LEARNING_EPISODES = 64
UPDATES_PER_LEARNING_EPISODE = 50
BATCH_SIZE = 32
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
ACTION_BLOCK_DECISIONS = 4
CHECKPOINT_DECISIONS = (5, 13, 21, 29, 37, 45)
TRAIN_SEED = 2026080721
TRAIN_SCHEDULER_SEED = 2026080722
TRAIN_SCENARIO_NAMESPACE = 2026080723
VALIDATION_SEED = prior.VALIDATION_SEED
TRAIN_GAZE_SOURCES = set(range(48))
VALIDATION_GAZE_SOURCES = prior.VALIDATION_GAZE_SOURCES
RESIDUAL_GRID = branch_audit.RESIDUAL_GRID.copy()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_scenarios():
    return prior.action_conditioned_training_scenarios(
        abilities=(prior.ABILITY,),
        response_branches=(prior.BRANCH,),
        phases_rad=(0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
        periods_seconds=(8.0, 11.0),
        initial_tracking_error_m=prior.INITIAL_TRACKING_ERROR_M,
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
    )


def _coverage_actions(env: Any, episode_index: int) -> np.ndarray:
    normalized_grid = np.stack(
        [
            env.action_contract.residual_to_normalized([residual]).astype(np.float32)
            for residual in RESIDUAL_GRID
        ]
    )
    decisions = decisions_per_episode(env.cfg)
    rotation = episode_index % len(normalized_grid)
    return np.stack(
        [
            normalized_grid[
                (rotation + decision // ACTION_BLOCK_DECISIONS)
                % len(normalized_grid)
            ]
            for decision in range(decisions)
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
    commanded_actions: list[np.ndarray] = []
    executed_actions: list[np.ndarray] = []
    rewards: list[float] = []
    reward_components: list[list[float]] = []
    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    errors: list[float] = []
    robot_forces: list[float] = []
    patient_forces: list[float] = []
    executed_residuals: list[float] = []
    robot_force_limit_count = 0
    physical_step_count = 0
    hidden = None
    previous_action = np.zeros(learner.action_dim, dtype=np.float32)

    for decision in range(decisions_per_episode(env.cfg)):
        if coverage_actions is not None:
            action = coverage_actions[decision].copy()
        elif deterministic:
            action, hidden = learner.deterministic_action(
                observation, previous_action, hidden
            )
        else:
            action, hidden = learner.stochastic_action(
                observation, previous_action, hidden
            )
        next_observation, reward, terminated, truncated, info = env.step(action)
        executed = np.asarray(info["normalized_policy_action"], dtype=np.float32)
        observations.append(np.asarray(next_observation, dtype=np.float32))
        commanded_actions.append(action.copy())
        executed_actions.append(executed.copy())
        rewards.append(float(reward))
        reward_components.append(
            [float(info[name]) for name in baseline.REWARD_COMPONENTS]
        )
        terminated_values.append(bool(terminated))
        truncated_values.append(bool(truncated))
        errors.append(float(info["raw_observation"]["e_current_m"]))
        robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
        patient_forces.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        executed_residuals.append(float(np.asarray(info["policy_action"])[0]))
        robot_force_limit_count += int(bool(info["robot_force_limited"]))
        physical_step_count += int(info["macro_executed_outer_steps"])
        observation = next_observation
        previous_action = action
        if terminated or truncated:
            break

    arrays = {
        "observations": np.stack(observations),
        "commanded_actions": np.stack(commanded_actions),
        "executed_actions": np.stack(executed_actions),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "reward_components": np.asarray(reward_components, dtype=np.float64),
        "terminated": np.asarray(terminated_values, dtype=bool),
        "truncated": np.asarray(truncated_values, dtype=bool),
        "tracking_errors_m": np.asarray(errors, dtype=np.float64),
    }
    numeric = (
        arrays["observations"],
        arrays["commanded_actions"],
        arrays["executed_actions"],
        arrays["rewards"],
        arrays["reward_components"],
    )
    row = {
        "episode_index": int(episode_index),
        "scenario_id": int(reset_info["training_scenario_id"]),
        "scenario_group_id": int(reset_info["training_scenario_group_id"]),
        "schedule_epoch": int(reset_info["training_schedule_epoch"]),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "ability": float(reset_info["episode_initial_ability"]),
        "response_branch": str(reset_info["training_response_branch"]),
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "trajectory_period_seconds": float(reset_info["trajectory_period_seconds"]),
        "decision_count": len(commanded_actions),
        "physical_step_count": int(physical_step_count),
        "episode_return": float(np.sum(rewards, dtype=np.float64)),
        "mean_tracking_error_m": float(np.mean(errors)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_force_n": float(np.mean(patient_forces)),
        "mean_commanded_normalized_action": float(np.mean(commanded_actions)),
        "mean_executed_residual": float(np.mean(executed_residuals)),
        "commanded_boundary_fraction": float(
            np.mean(np.abs(commanded_actions) >= 0.99)
        ),
        "completed": bool(
            truncated_values
            and truncated_values[-1]
            and not any(terminated_values)
            and len(commanded_actions) == decisions_per_episode(env.cfg)
        ),
        "finite": bool(all(np.all(np.isfinite(values)) for values in numeric)),
        "numerical_failure": bool(any(terminated_values)),
        "robot_force_limit_count": int(robot_force_limit_count),
        "collection_policy": "balanced_2s_action_blocks"
        if coverage_actions is not None
        else ("deterministic" if deterministic else "sac"),
    }
    return arrays, row


def _evaluate(config: V10EnvConfig, learner: Stage1SACLearner) -> dict[str, Any]:
    scenarios = prior._validation_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=VALIDATION_GAZE_SOURCES,
    )
    rows = []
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
    return {"summary": baseline._summary(rows), "episodes": rows}


def _initial_action(
    learner: Stage1SACLearner,
    observations: np.ndarray,
    previous_actions: np.ndarray,
) -> np.ndarray:
    with torch.no_grad():
        actions, _ = learner.actor.deterministic(
            torch.as_tensor(observations).unsqueeze(0),
            torch.as_tensor(previous_actions).unsqueeze(0),
        )
    return actions[0, -1].cpu().numpy().astype(np.float32)


def _local_history_audit(
    config: V10EnvConfig,
    learner: Stage1SACLearner,
    initial_learner: Stage1SACLearner,
) -> dict[str, Any]:
    scenarios = prior._validation_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=VALIDATION_GAZE_SOURCES,
    )
    normalized_grid = np.stack(
        [
            env.action_contract.residual_to_normalized([residual]).astype(np.float32)
            for residual in RESIDUAL_GRID
        ]
    )
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=VALIDATION_SEED if episode_index == 0 else None
            )
            previous_action = np.zeros(learner.action_dim, dtype=np.float32)
            hidden = None
            observations: list[np.ndarray] = []
            previous_actions: list[np.ndarray] = []
            for decision in range(decisions_per_episode(config)):
                observations.append(np.asarray(observation, dtype=np.float32))
                previous_actions.append(previous_action.copy())
                observation_history = np.stack(observations)
                previous_history = np.stack(previous_actions)
                action, next_hidden = learner.deterministic_action(
                    observation, previous_action, hidden
                )
                if decision in CHECKPOINT_DECISIONS:
                    trained_values = learner.critic_action_values(
                        observation_history, previous_history, normalized_grid
                    )
                    initial_values = initial_learner.critic_action_values(
                        observation_history, previous_history, normalized_grid
                    )
                    initial_action = _initial_action(
                        initial_learner, observation_history, previous_history
                    )
                    branches = [
                        branch_audit._run_branch(
                            learner,
                            env,
                            next_hidden,
                            candidate,
                            remaining_decisions=50 - decision,
                            config=config,
                        )
                        for candidate in normalized_grid
                    ]
                    trained_branch = branch_audit._run_branch(
                        learner,
                        env,
                        next_hidden,
                        action,
                        remaining_decisions=50 - decision,
                        config=config,
                    )
                    initial_action_branch = branch_audit._run_branch(
                        learner,
                        env,
                        next_hidden,
                        initial_action,
                        remaining_decisions=50 - decision,
                        config=config,
                    )
                    measured = np.asarray(
                        [branch["discounted_return"] for branch in branches]
                    )
                    best_index = int(np.argmax(measured))
                    trained_critic_index = int(np.argmax(trained_values))
                    initial_critic_index = int(np.argmax(initial_values))
                    trained_residual = float(
                        env.action_contract.normalized_to_residual(action)[0]
                    )
                    initial_residual = float(
                        env.action_contract.normalized_to_residual(initial_action)[0]
                    )
                    rows.append(
                        {
                            "episode_index": int(episode_index),
                            "scenario_id": int(reset_info["training_scenario_id"]),
                            "decision_index": int(decision),
                            "time_seconds": float(0.5 * decision),
                            "tracking_error_m": float(
                                reset_info["raw_observation"]["e_current_m"]
                                if decision == 0
                                else info["raw_observation"]["e_current_m"]
                            ),
                            "trained_policy_residual": trained_residual,
                            "initial_policy_residual_on_same_history": initial_residual,
                            "measured_best_residual": float(RESIDUAL_GRID[best_index]),
                            "measured_grid_returns": measured.tolist(),
                            "trained_critic_values": trained_values.tolist(),
                            "initial_critic_values": initial_values.tolist(),
                            "trained_policy_regret": float(
                                measured[best_index]
                                - trained_branch["discounted_return"]
                            ),
                            "initial_policy_regret_on_same_history": float(
                                measured[best_index]
                                - initial_action_branch["discounted_return"]
                            ),
                            "trained_critic_best_residual": float(
                                RESIDUAL_GRID[trained_critic_index]
                            ),
                            "initial_critic_best_residual": float(
                                RESIDUAL_GRID[initial_critic_index]
                            ),
                            "trained_critic_exact_selection": bool(
                                trained_critic_index == best_index
                            ),
                            "initial_critic_exact_selection": bool(
                                initial_critic_index == best_index
                            ),
                            "trained_critic_value_correlation": (
                                branch_audit._value_correlation(
                                    trained_values, measured
                                )
                            ),
                            "initial_critic_value_correlation": (
                                branch_audit._value_correlation(
                                    initial_values, measured
                                )
                            ),
                            "all_candidate_branches_complete": bool(
                                all(branch["complete"] for branch in branches)
                            ),
                            "all_candidate_branches_finite": bool(
                                all(branch["all_finite"] for branch in branches)
                            ),
                            "candidate_robot_force_limit_count": int(
                                sum(
                                    branch["robot_force_limit_count"]
                                    for branch in branches
                                )
                            ),
                        }
                    )
                observation, _, terminated, truncated, info = env.step(action)
                previous_action = action.copy()
                hidden = next_hidden
                if terminated or truncated:
                    break
    finally:
        env.close()

    def mean_present(name: str) -> float:
        values = [row[name] for row in rows if row[name] is not None]
        return float(np.mean(values)) if values else float("nan")

    summary = {
        "history_count": len(rows),
        "trained_policy_mean_regret": float(
            np.mean([row["trained_policy_regret"] for row in rows])
        ),
        "initial_policy_mean_regret_on_same_histories": float(
            np.mean([row["initial_policy_regret_on_same_history"] for row in rows])
        ),
        "trained_critic_selection_accuracy": float(
            np.mean([row["trained_critic_exact_selection"] for row in rows])
        ),
        "initial_critic_selection_accuracy": float(
            np.mean([row["initial_critic_exact_selection"] for row in rows])
        ),
        "trained_critic_mean_value_correlation": mean_present(
            "trained_critic_value_correlation"
        ),
        "initial_critic_mean_value_correlation": mean_present(
            "initial_critic_value_correlation"
        ),
        "all_branches_complete_and_finite": bool(
            all(
                row["all_candidate_branches_complete"]
                and row["all_candidate_branches_finite"]
                for row in rows
            )
        ),
        "robot_force_limit_count": int(
            sum(row["candidate_robot_force_limit_count"] for row in rows)
        ),
    }
    return {"checkpoint_decisions": list(CHECKPOINT_DECISIONS), "summary": summary, "histories": rows}


def _save_replay(arrays: list[dict[str, np.ndarray]], rows: list[dict[str, Any]]) -> None:
    np.savez_compressed(
        REPLAY,
        observations=np.stack([row["observations"] for row in arrays]),
        commanded_actions=np.stack([row["commanded_actions"] for row in arrays]),
        executed_actions=np.stack([row["executed_actions"] for row in arrays]),
        rewards=np.stack([row["rewards"] for row in arrays]),
        reward_components=np.stack([row["reward_components"] for row in arrays]),
        terminated=np.stack([row["terminated"] for row in arrays]),
        truncated=np.stack([row["truncated"] for row in arrays]),
        tracking_errors_m=np.stack([row["tracking_errors_m"] for row in arrays]),
        episode_indices=np.asarray([row["episode_index"] for row in rows]),
        scenario_ids=np.asarray([row["scenario_id"] for row in rows]),
        collection_policies=np.asarray([row["collection_policy"] for row in rows]),
    )


def _observable_coverage_counts(
    arrays: list[dict[str, np.ndarray]],
    config: V10EnvConfig,
) -> dict[str, Any]:
    contract = baseline.ActionContract(config.action_profile)
    normalized = np.concatenate([row["commanded_actions"][:, 0] for row in arrays])
    residuals = np.asarray(
        [contract.normalized_to_residual([value])[0] for value in normalized]
    )
    errors = np.concatenate([row["tracking_errors_m"] for row in arrays])
    nearest = np.argmin(np.abs(residuals[:, None] - RESIDUAL_GRID[None, :]), axis=1)
    error_bands = (
        ("below_10mm", 0.0, 0.010),
        ("10_to_20mm", 0.010, 0.020),
        ("20_to_30mm", 0.020, 0.030),
        ("at_least_30mm", 0.030, np.inf),
    )
    return {
        "transition_count": int(len(errors)),
        "nearest_action_bin_counts": {
            f"{residual:+.2f}": int(np.sum(nearest == index))
            for index, residual in enumerate(RESIDUAL_GRID)
        },
        "error_band_by_nearest_action_bin_counts": {
            name: {
                f"{residual:+.2f}": int(
                    np.sum((errors >= lower) & (errors < upper) & (nearest == index))
                )
                for index, residual in enumerate(RESIDUAL_GRID)
            }
            for name, lower, upper in error_bands
        },
    }


def _checkpoint_payload(
    learner: Stage1SACLearner,
    episode_arrays: list[dict[str, np.ndarray]],
    rows: list[dict[str, Any]],
    updates: list[Any],
) -> dict[str, Any]:
    return {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "bootstrap_time_limits": False,
        "completed_episode_count": len(rows),
        "learner": learner.state_dict(),
        "actor_optimizer": learner.actor_optimizer.state_dict(),
        "critic_optimizer": learner.critic_optimizer.state_dict(),
        "alpha_optimizer": learner.alpha_optimizer.state_dict(),
        "episode_arrays": episode_arrays,
        "episode_rows": rows,
        "updates": [asdict(update) for update in updates],
        "torch_rng_state": torch.get_rng_state(),
    }


def run() -> dict[str, Any]:
    if any(path.exists() for path in (REPORT, MODEL, REPLAY)):
        raise FileExistsError("finite-episode single-patient artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    scenarios = _training_scenarios()
    env = make_action_conditioned_complete_session_env(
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
    initial_learner = Stage1SACLearner(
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
        expected_episode_steps=decisions_per_episode(config),
        bootstrap_time_limits=False,
        seed=TRAIN_SEED,
    )
    initial_validation = _evaluate(config, initial_learner)
    episode_arrays: list[dict[str, np.ndarray]] = []
    rows: list[dict[str, Any]] = []
    updates: list[Any] = []
    value_mean = None
    value_scale = None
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
                raise RuntimeError("finite-episode training session failed")
            if row["robot_force_limit_count"]:
                raise RuntimeError("finite-episode training used robot force limiting")
            replay.add_episode(
                session_id=f"finite-low-stable-{episode_index}",
                scenario_group_id="low-ability-stable",
                observations=arrays["observations"],
                commanded_actions=arrays["commanded_actions"],
                executed_actions=arrays["executed_actions"],
                rewards=arrays["rewards"],
                reward_components=arrays["reward_components"],
                terminated=arrays["terminated"],
                truncated=arrays["truncated"],
            )
            episode_arrays.append(arrays)
            rows.append(row)
            if episode_index + 1 == COVERAGE_EPISODES:
                warmup_values = np.concatenate(
                    [
                        prior.discounted_returns(item["rewards"], learner.macro_gamma)
                        for item in episode_arrays
                    ]
                )
                value_mean = float(np.mean(warmup_values))
                value_scale = float(np.std(warmup_values))
                learner.set_critic_value_normalization(value_mean, value_scale)
                initial_learner.set_critic_value_normalization(value_mean, value_scale)
            if episode_index >= COVERAGE_EPISODES:
                for _ in range(UPDATES_PER_LEARNING_EPISODE):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    if not result.all_finite:
                        raise RuntimeError("finite-episode SAC update became non-finite")
                    updates.append(result)
            if (episode_index + 1) % len(scenarios) == 0:
                torch.save(
                    _checkpoint_payload(learner, episode_arrays, rows, updates),
                    RESUME,
                )
                print(
                    json.dumps(
                        {
                            "completed_episodes": episode_index + 1,
                            "updates": learner.update_count,
                        }
                    ),
                    flush=True,
                )
    finally:
        env.close()

    assert value_mean is not None and value_scale is not None
    trained_validation = _evaluate(config, learner)
    local_audit = _local_history_audit(config, learner, initial_learner)
    paired_return_gains = np.asarray(
        [
            trained["episode_return"] - initial["episode_return"]
            for trained, initial in zip(
                trained_validation["episodes"],
                initial_validation["episodes"],
                strict=True,
            )
        ]
    )
    scenario_counts = {
        str(scenario_id): int(
            sum(row["scenario_id"] == scenario_id for row in rows)
        )
        for scenario_id in sorted({row["scenario_id"] for row in rows})
    }
    audit_summary = local_audit["summary"]
    primary_gates = {
        "patient_specific_same_history_policy_regret_improved": bool(
            audit_summary["trained_policy_mean_regret"]
            < audit_summary["initial_policy_mean_regret_on_same_histories"]
        ),
        "patient_specific_same_history_critic_correlation_improved": bool(
            np.isfinite(audit_summary["trained_critic_mean_value_correlation"])
            and np.isfinite(audit_summary["initial_critic_mean_value_correlation"])
            and audit_summary["trained_critic_mean_value_correlation"]
            > audit_summary["initial_critic_mean_value_correlation"]
        ),
        "both_complete_validation_session_returns_improved": bool(
            np.all(paired_return_gains > 0.0)
        ),
        "trained_validation_tracking_within_20mm": bool(
            trained_validation["summary"]["mean_tracking_error_m"] <= 0.020
        ),
        "all_training_and_audit_branches_complete_and_finite": bool(
            len(rows) == TOTAL_EPISODES
            and len(updates) == LEARNING_EPISODES * UPDATES_PER_LEARNING_EPISODE
            and audit_summary["all_branches_complete_and_finite"]
        ),
        "zero_robot_force_limits": bool(
            all(row["robot_force_limit_count"] == 0 for row in rows)
            and audit_summary["robot_force_limit_count"] == 0
        ),
        "equal_scenario_episode_exposure": bool(
            len(scenario_counts) == len(scenarios)
            and len(set(scenario_counts.values())) == 1
            and next(iter(scenario_counts.values())) == 10
        ),
        "finite_episode_bootstrap_semantics_exact": bool(
            replay.bootstrap_time_limits is False
        ),
    }
    assert_patient_specific_primary_gates(primary_gates)
    objective_met = bool(all(primary_gates.values()))
    _save_replay(episode_arrays, rows)
    torch.save(
        {
            **_checkpoint_payload(learner, episode_arrays, rows, updates),
            "observation_profile": config.observation_profile,
            "action_profile": config.action_profile,
            "training_objective_met": objective_met,
            "replay_path": str(REPLAY),
        },
        MODEL,
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "80-session finite-episode single-low-ability recurrent SAC",
        "finite_episode_contract": {
            "episode_seconds": float(config.episode_seconds),
            "decisions_per_episode": decisions_per_episode(config),
            "bootstrap_time_limits": False,
            "true_termination_bootstrap": False,
            "time_limit_truncation_bootstrap": False,
            "cross_segment_state_carry": False,
        },
        "training": {
            "ability": prior.ABILITY,
            "response_branch": prior.BRANCH.value,
            "initial_tracking_error_m": prior.INITIAL_TRACKING_ERROR_M,
            "scenario_count": len(scenarios),
            "scenario_episode_counts": scenario_counts,
            "episode_count": len(rows),
            "coverage_episode_count": COVERAGE_EPISODES,
            "coverage_action_block_decisions": ACTION_BLOCK_DECISIONS,
            "coverage_action_block_seconds": 0.5 * ACTION_BLOCK_DECISIONS,
            "learning_episode_count": LEARNING_EPISODES,
            "joint_update_count": learner.update_count,
            "value_mean": value_mean,
            "value_scale": value_scale,
            "coverage_summary": baseline._summary(rows[:COVERAGE_EPISODES]),
            "coverage_transition_distribution": _observable_coverage_counts(
                episode_arrays[:COVERAGE_EPISODES], config
            ),
            "all_training_transition_distribution": _observable_coverage_counts(
                episode_arrays, config
            ),
            "last_eight_summary": baseline._summary(rows[-8:]),
            "episodes": rows,
            "last_100_mean_critic_loss": float(
                np.mean([result.critic_loss for result in updates[-100:]])
            ),
            "last_100_mean_actor_loss": float(
                np.mean([result.actor_loss for result in updates[-100:]])
            ),
            "alpha_final": float(learner.alpha.detach().cpu().item()),
        },
        "same_patient_validation": {
            "initial_untrained": initial_validation,
            "trained": trained_validation,
            "paired_return_gains": paired_return_gains.tolist(),
            "mean_paired_return_gain": float(np.mean(paired_return_gains)),
        },
        "patient_specific_local_history_audit": local_audit,
        "primary_gates": primary_gates,
        "training_objective_met": objective_met,
        "eligible_for_multi_patient_expansion": objective_met,
        "artifacts": {
            "model": str(MODEL),
            "replay": str(REPLAY),
            "resume_checkpoint": str(RESUME),
        },
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONFIG,
                REPLAY,
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                Path(__file__),
            )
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
                "model": str(MODEL),
                "replay": str(REPLAY),
                "runtime_seconds": report["runtime_seconds"],
                "training_objective_met": objective_met,
                "failed_gates": [
                    name for name, passed in primary_gates.items() if not passed
                ],
                "mean_paired_return_gain": float(np.mean(paired_return_gains)),
                "trained_mean_tracking_error_m": trained_validation["summary"][
                    "mean_tracking_error_m"
                ],
                "trained_policy_mean_regret": audit_summary[
                    "trained_policy_mean_regret"
                ],
                "initial_policy_mean_regret": audit_summary[
                    "initial_policy_mean_regret_on_same_histories"
                ],
                "trained_critic_selection_accuracy": audit_summary[
                    "trained_critic_selection_accuracy"
                ],
                "trained_critic_mean_value_correlation": audit_summary[
                    "trained_critic_mean_value_correlation"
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
