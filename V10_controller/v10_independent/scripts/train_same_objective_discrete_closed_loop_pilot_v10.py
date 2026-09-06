"""Run the same-objective discrete closed-loop SAC corrective pilot."""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    action_conditioned_training_scenarios,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_candidates.discrete_recurrent_sac import (  # noqa: E402
    DiscreteRecurrentSAC,
    HistoryTransitionReplay,
    OrderedHistory,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.assist_as_needed_objective import session_outcome  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
CONTRACT = (
    ROOT / "docs" / "V10_SAME_OBJECTIVE_DISCRETE_CLOSED_LOOP_PILOT_CONTRACT.md"
)
REPORT = ROOT / "reports" / "E1_SAME_OBJECTIVE_DISCRETE_CLOSED_LOOP_PILOT.json"
MODEL = ROOT / "reports" / "E1_SAME_OBJECTIVE_DISCRETE_CLOSED_LOOP_PILOT.model.pt"
TRAIN_SEED = 2026080861
TRAIN_SCHEDULER_SEED = 2026080862
VALIDATION_SCHEDULER_SEED = 2026080863
TRAIN_SCENARIO_NAMESPACE = 2026080864
VALIDATION_SCENARIO_NAMESPACE = 2026080865
BRANCH_SCHEDULER_SEED = 2026080866
BRANCH_SCENARIO_NAMESPACE = 2026080867
TRAIN_EPISODES = 16
WARMUP_EPISODES = 4
UPDATES_PER_EPISODE = 20
VALIDATION_EPISODES = 4
HISTORY_STEPS = 8
BATCH_SIZE = 64
INITIAL_TRACKING_ERROR_M = 0.030
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050
LOOKAHEAD_DECISIONS = 4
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


def _scenario(seed_namespace: int):
    return action_conditioned_training_scenarios(
        abilities=(0.20,),
        response_branches=(PatientResponseBranch.CHALLENGE_RESPONSIVE,),
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
        initial_tracking_error_m=INITIAL_TRACKING_ERROR_M,
        seed_namespace=seed_namespace,
    )


def _env(
    config: V10EnvConfig,
    *,
    scheduler_seed: int,
    seed_namespace: int,
    gaze_trials: set[int],
):
    base = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=_scenario(seed_namespace),
        allowed_gaze_trials=gaze_trials,
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        base,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision,
            repeat_steps,
        ),
    )


def _normalized_grid(config: V10EnvConfig) -> np.ndarray:
    contract = ActionContract(config.action_profile)
    registered = np.asarray(contract.calibration_residual_grid, dtype=np.float64)
    if not np.array_equal(registered, RESIDUAL_GRID):
        raise RuntimeError("registered calibration grid is not the approved eight actions")
    return np.stack(
        [
            contract.residual_to_normalized([residual]).astype(np.float32)
            for residual in RESIDUAL_GRID
        ]
    )


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().cpu().clone() for parameter in module.parameters()]


def _maximum_change(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    return float(
        max(
            torch.max(torch.abs(old - new.detach().cpu())).item()
            for old, new in zip(before, module.parameters(), strict=True)
        )
    )


def _process_coverage(blocks: list[dict[str, float]]) -> dict[str, int]:
    poor_low_assistance = 0
    good_then_degrades = 0
    recovery_after_increase = 0
    stable_after_recovery = 0
    for index, block in enumerate(blocks):
        poor = block["maximum_tracking_error_m"] > TOLERANCE_M
        low_assistance = block["residual"] <= 0.0
        poor_low_assistance += int(poor and low_assistance)
        if index > 0:
            previous = blocks[index - 1]
            previous_good = previous["maximum_tracking_error_m"] <= TOLERANCE_M
            good_then_degrades += int(previous_good and poor)
            recovery_after_increase += int(
                previous["maximum_tracking_error_m"] > TOLERANCE_M
                and block["residual"] > previous["residual"]
                and not poor
            )
            stable_after_recovery += int(
                previous_good and not poor and block["maximum_tracking_error_m"] <= TOLERANCE_M
            )
    return {
        "poor_tracking_with_low_assistance_blocks": poor_low_assistance,
        "good_then_degrades_blocks": good_then_degrades,
        "recovery_after_assistance_increase_blocks": recovery_after_increase,
        "stable_after_recovery_blocks": stable_after_recovery,
    }


def _episode_summary(
    *,
    episode_index: int,
    reset_info: dict[str, Any],
    errors: list[float],
    forces: list[float],
    residuals: list[float],
    rewards: list[float],
    blocks: list[dict[str, float]],
    terminated: bool,
    truncated: bool,
    force_limit_count: int,
) -> dict[str, Any]:
    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(forces, dtype=np.float64)
    outcome = session_outcome(
        tracking_errors_m=error_values,
        robot_forces_n=force_values,
        dt_seconds=0.02,
    )
    return {
        "episode_index": episode_index,
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "ability_metadata": float(reset_info["episode_initial_ability"]),
        "response_branch_metadata": str(reset_info["training_response_branch"]),
        "declared_initial_tracking_error_m": float(
            reset_info["training_declared_initial_tracking_error_m"]
        ),
        "initial_observation_tracking_error_m": reset_info.get(
            "raw_observation", {}
        ).get("e_current_m"),
        "decision_count": len(residuals),
        "physical_step_count": len(error_values),
        "episode_return": float(np.sum(rewards, dtype=np.float64)),
        "mean_tracking_error_m": outcome.mean_tracking_error_m,
        "median_tracking_error_m": outcome.median_tracking_error_m,
        "tracking_error_p90_m": outcome.tracking_error_p90_m,
        "maximum_tracking_error_m": outcome.maximum_tracking_error_m,
        "fraction_above_20mm": outcome.time_above_tolerance_fraction,
        "fraction_above_50mm": outcome.time_above_recoverable_fraction,
        "mean_robot_force_n": outcome.mean_robot_force_n,
        "robot_force_impulse_n_s": outcome.robot_force_impulse_n_s,
        "mean_executed_residual": float(np.mean(residuals)),
        "executed_residual_counts": {
            str(float(value)): int(np.sum(np.asarray(residuals) == value))
            for value in np.unique(residuals)
        },
        "process_coverage": _process_coverage(blocks),
        "blocks": blocks,
        "task_qualified": outcome.task_qualified,
        "completed_by_time_limit": bool(
            truncated and not terminated and len(residuals) == 50
        ),
        "numerical_failure": bool(terminated),
        "robot_force_limit_count": int(force_limit_count),
        "finite": bool(
            np.all(np.isfinite(error_values))
            and np.all(np.isfinite(force_values))
            and np.all(np.isfinite(residuals))
            and np.all(np.isfinite(rewards))
        ),
    }


def _train(
    config: V10EnvConfig, normalized_grid: np.ndarray
) -> tuple[DiscreteRecurrentSAC, dict[str, Any]]:
    env = _env(
        config,
        scheduler_seed=TRAIN_SCHEDULER_SEED,
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
        gaze_trials=set(range(16)),
    )
    observation_dim = int(env.observation_space.shape[0])
    learner = DiscreteRecurrentSAC(
        observation_dim,
        len(RESIDUAL_GRID),
        seed=TRAIN_SEED,
        gamma=env.macro_discount_gamma,
    )
    replay = HistoryTransitionReplay(
        observation_dim,
        len(RESIDUAL_GRID),
        HISTORY_STEPS,
        capacity=2048,
        seed=TRAIN_SEED,
    )
    rng = np.random.default_rng(TRAIN_SEED)
    actor_before = _snapshot(learner.actor)
    critic_before = _snapshot(learner.critics)
    rows: list[dict[str, Any]] = []
    updates = []
    try:
        for episode_index in range(TRAIN_EPISODES):
            observation, reset_info = env.reset(
                seed=TRAIN_SCHEDULER_SEED if episode_index == 0 else None
            )
            history = OrderedHistory(
                observation_dim, len(RESIDUAL_GRID), HISTORY_STEPS
            )
            history.append(observation, None)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            rewards: list[float] = []
            blocks: list[dict[str, float]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            for decision_index in range(decisions_per_episode(config)):
                state = history.snapshot()
                if episode_index < WARMUP_EPISODES:
                    action_index = int(rng.integers(0, len(RESIDUAL_GRID)))
                else:
                    action_index = learner.act(*state, deterministic=False)
                next_observation, reward, terminated, truncated, info = env.step(
                    normalized_grid[action_index]
                )
                next_history = copy.deepcopy(history)
                next_history.append(next_observation, action_index)
                block_errors = np.asarray(
                    info["macro_tracking_errors_m"], dtype=np.float64
                )
                block_forces = np.asarray(
                    info["macro_robot_forces_n"], dtype=np.float64
                )
                replay.add(
                    observations=state[0],
                    previous_actions=state[1],
                    valid=state[2],
                    action=action_index,
                    reward=float(reward),
                    next_observations=next_history.observations,
                    next_previous_actions=next_history.previous_actions,
                    next_valid=next_history.valid,
                    terminated=bool(terminated or truncated),
                )
                blocks.append(
                    {
                        "decision_index": float(decision_index),
                        "residual": float(np.asarray(info["policy_action"])[0]),
                        "reward": float(reward),
                        "median_tracking_error_m": float(np.median(block_errors)),
                        "maximum_tracking_error_m": float(np.max(block_errors)),
                        "mean_robot_force_n": float(np.mean(block_forces)),
                    }
                )
                history = next_history
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                rewards.append(float(reward))
                residuals.append(float(np.asarray(info["policy_action"])[0]))
                force_limit_count += int(info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break
            row = _episode_summary(
                episode_index=episode_index,
                reset_info=reset_info,
                errors=errors,
                forces=forces,
                residuals=residuals,
                rewards=rewards,
                blocks=blocks,
                terminated=terminated,
                truncated=truncated,
                force_limit_count=force_limit_count,
            )
            if (
                not row["completed_by_time_limit"]
                or not row["finite"]
                or row["numerical_failure"]
                or row["robot_force_limit_count"]
            ):
                raise RuntimeError("training episode failed its physical gates")
            rows.append(row)
            if episode_index >= WARMUP_EPISODES:
                for _ in range(UPDATES_PER_EPISODE):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    updates.append(result)
                    if not result.all_finite:
                        raise RuntimeError("same-objective SAC update became non-finite")
    finally:
        env.close()
    return learner, {
        "episode_count": len(rows),
        "decision_count": int(sum(row["decision_count"] for row in rows)),
        "physical_step_count": int(sum(row["physical_step_count"] for row in rows)),
        "replay_size": len(replay),
        "warmup_episodes": WARMUP_EPISODES,
        "updates_per_eligible_episode": UPDATES_PER_EPISODE,
        "joint_update_count": learner.update_count,
        "actor_max_parameter_change": _maximum_change(actor_before, learner.actor),
        "twin_critic_max_parameter_change": _maximum_change(
            critic_before, learner.critics
        ),
        "all_updates_finite": bool(all(row.all_finite for row in updates)),
        "final_alpha": updates[-1].alpha if updates else None,
        "final_entropy": updates[-1].entropy if updates else None,
        "reward_path": {
            "physical_components": [
                "r_tracking",
                "r_robot_contribution",
                "r_action_smoothness",
            ],
            "macro_physical_steps": decision_repeat_steps(config),
            "macro_decision_seconds": 0.5,
            "micro_discount_gamma": float(env.micro_discount_gamma),
            "decision_discount_gamma": float(env.macro_discount_gamma),
            "mean_discounted_horizon_seconds": 50.0,
            "half_life_seconds": float(np.log(0.5) / np.log(0.99) * 0.5),
        },
        "episodes": rows,
    }


def _evaluate(
    config: V10EnvConfig,
    normalized_grid: np.ndarray,
    selector: Callable[[OrderedHistory], int],
    *,
    name: str,
) -> dict[str, Any]:
    env = _env(
        config,
        scheduler_seed=VALIDATION_SCHEDULER_SEED,
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials=set(range(48, 48 + VALIDATION_EPISODES)),
    )
    rows = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            observation, reset_info = env.reset(
                seed=VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            history = OrderedHistory(
                int(env.observation_space.shape[0]),
                len(RESIDUAL_GRID),
                HISTORY_STEPS,
            )
            history.append(observation, None)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            rewards: list[float] = []
            blocks: list[dict[str, float]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            for decision_index in range(decisions_per_episode(config)):
                action_index = int(selector(history))
                observation, reward, terminated, truncated, info = env.step(
                    normalized_grid[action_index]
                )
                history.append(observation, action_index)
                block_errors = np.asarray(
                    info["macro_tracking_errors_m"], dtype=np.float64
                )
                block_forces = np.asarray(
                    info["macro_robot_forces_n"], dtype=np.float64
                )
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                rewards.append(float(reward))
                residuals.append(float(np.asarray(info["policy_action"])[0]))
                blocks.append(
                    {
                        "decision_index": float(decision_index),
                        "residual": float(np.asarray(info["policy_action"])[0]),
                        "reward": float(reward),
                        "median_tracking_error_m": float(np.median(block_errors)),
                        "maximum_tracking_error_m": float(np.max(block_errors)),
                        "mean_robot_force_n": float(np.mean(block_forces)),
                    }
                )
                force_limit_count += int(info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break
            rows.append(
                _episode_summary(
                    episode_index=episode_index,
                    reset_info=reset_info,
                    errors=errors,
                    forces=forces,
                    residuals=residuals,
                    rewards=rewards,
                    blocks=blocks,
                    terminated=terminated,
                    truncated=truncated,
                    force_limit_count=force_limit_count,
                )
            )
    finally:
        env.close()
    return {
        "name": name,
        "episode_count": len(rows),
        "mean_return": float(np.mean([row["episode_return"] for row in rows])),
        "median_tracking_error_m": float(
            np.median([row["median_tracking_error_m"] for row in rows])
        ),
        "maximum_tracking_error_m": float(
            np.max([row["maximum_tracking_error_m"] for row in rows])
        ),
        "mean_robot_force_n": float(
            np.mean([row["mean_robot_force_n"] for row in rows])
        ),
        "mean_executed_residual": float(
            np.mean([row["mean_executed_residual"] for row in rows])
        ),
        "episodes": rows,
    }


def _branch(session: Any, action: np.ndarray, horizon: int) -> dict[str, Any]:
    branch = copy.deepcopy(session)
    errors: list[float] = []
    forces: list[float] = []
    numerical_failure = False
    force_limit_count = 0
    try:
        for _ in range(horizon):
            _, _, terminated, truncated, info = branch.step(action)
            errors.extend(
                np.asarray(info["macro_tracking_errors_m"], dtype=np.float64).tolist()
            )
            forces.extend(
                np.asarray(info["macro_robot_forces_n"], dtype=np.float64).tolist()
            )
            numerical_failure |= bool(terminated)
            force_limit_count += int(info["macro_robot_force_limit_count"])
            if terminated or truncated:
                break
    finally:
        branch.close()
    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(forces, dtype=np.float64)
    finite = bool(
        len(error_values)
        and np.all(np.isfinite(error_values))
        and np.all(np.isfinite(force_values))
    )
    return {
        "median_tracking_error_m": float(np.median(error_values)),
        "maximum_tracking_error_m": float(np.max(error_values)),
        "fraction_above_20mm": float(np.mean(error_values > TOLERANCE_M)),
        "fraction_above_50mm": float(np.mean(error_values > RECOVERABLE_M)),
        "robot_force_impulse_n_s": float(np.sum(force_values) * 0.02),
        "feasible": bool(
            finite
            and not numerical_failure
            and force_limit_count == 0
            and np.median(error_values) <= TOLERANCE_M
            and np.max(error_values) <= RECOVERABLE_M
        ),
        "finite": finite,
        "numerical_failure": numerical_failure,
        "robot_force_limit_count": force_limit_count,
    }


def _measured_best(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    feasible = [row for row in candidates if row["feasible"]]
    if feasible:
        return min(
            feasible,
            key=lambda row: (
                row["robot_force_impulse_n_s"],
                abs(row["residual"]),
            ),
        )
    return min(
        candidates,
        key=lambda row: (
            row["fraction_above_50mm"],
            row["maximum_tracking_error_m"],
            row["fraction_above_20mm"],
            row["median_tracking_error_m"],
            row["robot_force_impulse_n_s"],
        ),
    )


def _branch_diagnostic(
    config: V10EnvConfig,
    normalized_grid: np.ndarray,
    learner: DiscreteRecurrentSAC,
) -> dict[str, Any]:
    env = _env(
        config,
        scheduler_seed=BRANCH_SCHEDULER_SEED,
        seed_namespace=BRANCH_SCENARIO_NAMESPACE,
        gaze_trials=set(range(48, 56)),
    )
    observation, reset_info = env.reset(seed=BRANCH_SCHEDULER_SEED)
    history = OrderedHistory(
        int(env.observation_space.shape[0]), len(RESIDUAL_GRID), HISTORY_STEPS
    )
    history.append(observation, None)
    rows = []
    try:
        for decision_index in range(decisions_per_episode(config)):
            horizon = min(LOOKAHEAD_DECISIONS, 50 - decision_index)
            selected_index = learner.act(*history.snapshot(), deterministic=True)
            candidates = [
                {
                    "residual": float(residual),
                    **_branch(env, action, horizon),
                }
                for residual, action in zip(RESIDUAL_GRID, normalized_grid, strict=True)
            ]
            best = _measured_best(candidates)
            selected = candidates[selected_index]
            feasible_exists = any(candidate["feasible"] for candidate in candidates)
            rows.append(
                {
                    "decision_index": decision_index,
                    "selected_residual": float(RESIDUAL_GRID[selected_index]),
                    "measured_best_residual": float(best["residual"]),
                    "exact_measured_best": bool(
                        RESIDUAL_GRID[selected_index] == best["residual"]
                    ),
                    "feasible_action_exists": feasible_exists,
                    "selected_action_feasible": bool(selected["feasible"]),
                    "feasibility_regret": int(
                        feasible_exists and not selected["feasible"]
                    ),
                    "force_impulse_regret_n_s": (
                        float(
                            selected["robot_force_impulse_n_s"]
                            - best["robot_force_impulse_n_s"]
                        )
                        if feasible_exists and selected["feasible"]
                        else None
                    ),
                    "maximum_error_regret_m": float(
                        selected["maximum_tracking_error_m"]
                        - best["maximum_tracking_error_m"]
                    ),
                    "fraction_above_20mm_regret": float(
                        selected["fraction_above_20mm"]
                        - best["fraction_above_20mm"]
                    ),
                }
            )
            observation, _, terminated, truncated, _ = env.step(
                normalized_grid[selected_index]
            )
            history.append(observation, selected_index)
            if terminated or truncated:
                break
    finally:
        env.close()
    force_regrets = [
        row["force_impulse_regret_n_s"]
        for row in rows
        if row["force_impulse_regret_n_s"] is not None
    ]
    return {
        "status": "complete",
        "reset_provenance": {
            key: reset_info[key]
            for key in (
                "training_episode_seed",
                "training_gaze_source_sequence_index",
                "training_gaze_source_start_index",
                "training_declared_initial_tracking_error_m",
            )
        },
        "decision_count": len(rows),
        "exact_measured_best_selection_accuracy": float(
            np.mean([row["exact_measured_best"] for row in rows])
        ),
        "feasibility_regret_fraction": float(
            np.mean([row["feasibility_regret"] for row in rows])
        ),
        "mean_force_impulse_regret_n_s_when_both_feasible": (
            float(np.mean(force_regrets)) if force_regrets else None
        ),
        "selected_residual_counts": {
            str(float(value)): int(
                sum(row["selected_residual"] == value for row in rows)
            )
            for value in RESIDUAL_GRID
        },
        "measured_best_residual_counts": {
            str(float(value)): int(
                sum(row["measured_best_residual"] == value for row in rows)
            )
            for value in RESIDUAL_GRID
        },
        "per_history_regret": rows,
    }


def _write_report(report: dict[str, Any]) -> None:
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def run(config_path: Path = CONFIG) -> dict[str, Any]:
    for path in (REPORT, MODEL):
        if path.exists():
            raise FileExistsError(f"corrective pilot artifact already exists: {path}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    normalized_grid = _normalized_grid(config)
    learner, training = _train(config, normalized_grid)
    learned = _evaluate(
        config,
        normalized_grid,
        lambda history: learner.act(*history.snapshot(), deterministic=True),
        name="learned_same_objective_discrete_policy",
    )
    maximum = _evaluate(
        config,
        normalized_grid,
        lambda _history: len(RESIDUAL_GRID) - 1,
        name="descriptive_full_maximum_assistance",
    )
    learned_rows = learned["episodes"]
    primary_gates = {
        "exact_approved_training_budget": bool(
            training["episode_count"] == TRAIN_EPISODES
            and training["decision_count"] == TRAIN_EPISODES * 50
            and training["joint_update_count"]
            == (TRAIN_EPISODES - WARMUP_EPISODES) * UPDATES_PER_EPISODE
        ),
        "actor_and_twin_critic_changed": bool(
            training["actor_max_parameter_change"] > 0.0
            and training["twin_critic_max_parameter_change"] > 0.0
        ),
        "all_learning_updates_finite": training["all_updates_finite"],
        "learned_validation_sessions_complete_finite_without_force_limit": all(
            row["completed_by_time_limit"]
            and row["finite"]
            and not row["numerical_failure"]
            and row["robot_force_limit_count"] == 0
            for row in learned_rows
        ),
        "learned_all_sessions_median_within_20mm": all(
            row["median_tracking_error_m"] <= TOLERANCE_M for row in learned_rows
        ),
        "learned_all_samples_within_50mm": all(
            row["maximum_tracking_error_m"] <= RECOVERABLE_M for row in learned_rows
        ),
    }
    assert_patient_specific_primary_gates(primary_gates)
    passed = bool(all(primary_gates.values()))
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds_before_optional_diagnostic": float(
            time.perf_counter() - started
        ),
        "scope": "same-objective eight-action recurrent closed-loop SAC pilot",
        "contract": str(CONTRACT.resolve()),
        "algorithm": {
            "name": "existing recurrent discrete SAC",
            "history_steps": HISTORY_STEPS,
            "history_seconds": HISTORY_STEPS * 0.5,
            "decision_interval_seconds": 0.5,
            "residual_grid": RESIDUAL_GRID.tolist(),
            "learning_target": "environment macro total reward only",
            "separate_tracking_or_force_critics": False,
        },
        "level": {
            "ability_metadata": 0.20,
            "response_branch_metadata": PatientResponseBranch.CHALLENGE_RESPONSIVE,
            "initial_tracking_error_m": INITIAL_TRACKING_ERROR_M,
            "initial_error_direction": "behind target motion",
            "trajectory_center_m": [0.32, -0.20],
            "trajectory_radius_m": 0.08,
            "trajectory_period_seconds": 8.0,
            "initial_phase_rad": 0.0,
        },
        "training": training,
        "validation": {
            "learned": learned,
            "descriptive_full_maximum_assistance": maximum,
        },
        "primary_gates": primary_gates,
        "all_primary_gates_passed": passed,
        "model_retained": passed,
        "optional_diagnostic": {
            "status": "pending",
            "is_primary_gate": False,
        },
        "decision": (
            "main closed-loop result passed; optional diagnostic pending"
            if passed
            else "stop; main closed-loop result did not pass"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "discrete_recurrent_sac.py",
                Path(__file__),
            )
        },
    }
    _write_report(report)
    if passed:
        torch.save(
            {
                "project": "V10",
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "residual_grid": RESIDUAL_GRID,
                "history_steps": HISTORY_STEPS,
                "learner": learner.state_dict(),
            },
            MODEL,
        )
        try:
            report["optional_diagnostic"] = _branch_diagnostic(
                config, normalized_grid, learner
            )
        except Exception as exc:  # diagnostic is explicitly non-blocking
            report["optional_diagnostic"] = {
                "status": "incomplete",
                "is_primary_gate": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        report["runtime_seconds_total"] = float(time.perf_counter() - started)
        report["decision"] = (
            "main closed-loop result passed; optional diagnostic complete"
            if report["optional_diagnostic"]["status"] == "complete"
            else "main closed-loop result passed; optional diagnostic incomplete"
        )
        _write_report(report)
    return report


def main() -> int:
    report = run(CONFIG)
    learned = report["validation"]["learned"]
    print(
        json.dumps(
            {
                "all_primary_gates_passed": report["all_primary_gates_passed"],
                "failed_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "learned_median_tracking_error_m": learned[
                    "median_tracking_error_m"
                ],
                "learned_maximum_tracking_error_m": learned[
                    "maximum_tracking_error_m"
                ],
                "learned_mean_robot_force_n": learned["mean_robot_force_n"],
                "optional_diagnostic_status": report["optional_diagnostic"][
                    "status"
                ],
                "report": str(REPORT),
                "model_retained": report["model_retained"],
            },
            indent=2,
        )
    )
    return 0 if report["all_primary_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
