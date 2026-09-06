"""Run the approved K30 nine-patient shared-policy closed-loop pilot."""

from __future__ import annotations

import copy
from datetime import datetime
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

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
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
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import (  # noqa: E402
    TaskFirstDiscreteSAC,
    TaskFirstHistoryTransitionReplay,
)
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.controllers import RuleAANController  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_K30_NINE_PATIENT_SHARED_POLICY_PILOT_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_K30_NINE_PATIENT_SHARED_POLICY_PILOT.json"
CHECKPOINT = (
    ROOT / "reports" / "E1_K30_NINE_PATIENT_SHARED_POLICY_PILOT.checkpoint.pt"
)

TRAIN_SEED = 2026080911
TRAIN_SCHEDULER_SEED = 2026080912
TRAIN_SCENARIO_NAMESPACE = 2026080913
VALIDATION_SCHEDULER_SEED = 2026080914
VALIDATION_SCENARIO_NAMESPACE = 2026080915

ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = (
    PatientResponseBranch.STABLE,
    PatientResponseBranch.CHALLENGE_RESPONSIVE,
    PatientResponseBranch.PERSISTENT_LOW,
)
PHASES = (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0)
PERIOD_SECONDS = 8.0
INITIAL_ERROR_M = 0.080
TRAIN_EPISODES = 36
UPDATES_PER_EPISODE = 25
FIRST_UPDATE_EPISODE_INDEX = 1
EXPECTED_UPDATES = 875
VALIDATION_EPISODES = 9
HISTORY_STEPS = 8
BATCH_SIZE = 64
REPLAY_CAPACITY = 2048
ENTROPY_START = 0.80
ENTROPY_END = 0.20
EXPLORATION_INTERVALS = ((0, 16), (32, 48))
TRAIN_GAZE = set(range(36))
VALIDATION_GAZE = set(range(48, 57))


def _scenarios(*, training: bool):
    return action_conditioned_training_scenarios(
        abilities=ABILITIES,
        response_branches=BRANCHES,
        phases_rad=PHASES if training else (0.0,),
        periods_seconds=(PERIOD_SECONDS,),
        initial_tracking_error_m=INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=(
            TRAIN_SCENARIO_NAMESPACE if training else VALIDATION_SCENARIO_NAMESPACE
        ),
    )


def _env(config, *, training: bool, record_paper_physical_trace: bool):
    wrapped = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=(
            TRAIN_SCHEDULER_SEED if training else VALIDATION_SCHEDULER_SEED
        ),
        scenarios=_scenarios(training=training),
        allowed_gaze_trials=TRAIN_GAZE if training else VALIDATION_GAZE,
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision,
            repeat_steps,
        ),
        record_paper_physical_trace=record_paper_physical_trace,
    )


def _exploration_schedule(episode_index: int) -> dict[int, int]:
    schedule: dict[int, int] = {}
    for interval_index, (start, stop) in enumerate(EXPLORATION_INTERVALS):
        rng = np.random.default_rng(
            np.random.SeedSequence([TRAIN_SEED, episode_index, interval_index])
        )
        permutation = rng.permutation(len(base.RESIDUAL_GRID))
        first = np.roll(permutation, int(rng.integers(len(permutation))))
        second = np.roll(permutation, int(rng.integers(len(permutation))))
        actions = np.concatenate((first, second)).astype(np.int64)
        if len(actions) != stop - start:
            raise RuntimeError("exploration interval length does not match schedule")
        if not np.array_equal(
            np.bincount(actions, minlength=len(base.RESIDUAL_GRID)),
            np.full(len(base.RESIDUAL_GRID), 2, dtype=np.int64),
        ):
            raise RuntimeError("exploration interval is not balanced")
        schedule.update(
            {decision: int(action) for decision, action in zip(range(start, stop), actions)}
        )
    return schedule


def _cell_key(ability: float, branch: str) -> str:
    return f"ability={ability:.2f}|branch={branch}"


def _train(config, normalized_grid):
    env = _env(config, training=True, record_paper_physical_trace=False)
    observation_dim = int(env.observation_space.shape[0])
    learner = TaskFirstDiscreteSAC(
        observation_dim,
        len(base.RESIDUAL_GRID),
        seed=TRAIN_SEED,
        gamma=env.macro_discount_gamma,
        hidden_dim=48,
        secondary_objective="maximum_patient_active_task_support",
    )
    replay = TaskFirstHistoryTransitionReplay(
        observation_dim,
        len(base.RESIDUAL_GRID),
        HISTORY_STEPS,
        capacity=REPLAY_CAPACITY,
        seed=TRAIN_SEED,
    )
    actor_before = base._snapshot(learner.actor)
    tracking_before = base._snapshot(learner.tracking_critics)
    support_before = base._snapshot(learner.force_critics)
    episodes: list[dict[str, Any]] = []
    updates = []
    forced_counts_by_cell: dict[str, np.ndarray] = {}
    forced_counts_by_regime = {
        "recovery": np.zeros(len(base.RESIDUAL_GRID), dtype=np.int64),
        "qualified": np.zeros(len(base.RESIDUAL_GRID), dtype=np.int64),
    }
    entropy_schedule = []
    try:
        for episode_index in range(TRAIN_EPISODES):
            if episode_index >= FIRST_UPDATE_EPISODE_INDEX:
                fraction = (episode_index - FIRST_UPDATE_EPISODE_INDEX) / max(
                    TRAIN_EPISODES - FIRST_UPDATE_EPISODE_INDEX - 1, 1
                )
                learner.target_entropy_fraction = float(
                    ENTROPY_START + fraction * (ENTROPY_END - ENTROPY_START)
                )
            observation, reset_info = env.reset(
                seed=TRAIN_SCHEDULER_SEED if episode_index == 0 else None
            )
            history = OrderedHistory(
                observation_dim, len(base.RESIDUAL_GRID), HISTORY_STEPS
            )
            history.append(observation, None)
            schedule = _exploration_schedule(episode_index)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            decision_trace: list[dict[str, Any]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            cell = _cell_key(
                float(reset_info["episode_initial_ability"]),
                str(reset_info["training_response_branch"]),
            )
            forced_counts_by_cell.setdefault(
                cell, np.zeros(len(base.RESIDUAL_GRID), dtype=np.int64)
            )
            for decision_index in range(decisions_per_episode(config)):
                state = history.snapshot()
                start_observation = np.asarray(observation, dtype=np.float64).copy()
                if decision_index in schedule:
                    action_index = schedule[decision_index]
                    selection_mode = "balanced_forced_exploration"
                    forced_counts_by_cell[cell][action_index] += 1
                    regime = (
                        "recovery"
                        if not decision_trace
                        or decision_trace[-1]["block_median_tracking_error_m"]
                        > base.TOLERANCE_M
                        else "qualified"
                    )
                    forced_counts_by_regime[regime][action_index] += 1
                else:
                    action_index = learner.act(*state, deterministic=False)
                    selection_mode = "stochastic_actor"
                next_observation, reward, terminated, truncated, info = env.step(
                    normalized_grid[action_index]
                )
                next_history = copy.deepcopy(history)
                next_history.append(next_observation, action_index)
                block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
                block_forces = np.asarray(info["macro_robot_forces_n"], dtype=np.float64)
                trace_row = base._decision_trace_row(
                    config=config,
                    decision_index=decision_index,
                    start_observation=start_observation,
                    next_observation=next_observation,
                    action_index=action_index,
                    macro_reward=reward,
                    info=info,
                    block_errors=block_errors,
                    block_forces=block_forces,
                    selection_mode=selection_mode,
                )
                decision_trace.append(trace_row)
                replay.add(
                    observations=state[0],
                    previous_actions=state[1],
                    valid=state[2],
                    action=action_index,
                    next_observations=next_history.observations,
                    next_previous_actions=next_history.previous_actions,
                    next_valid=next_history.valid,
                    terminated=bool(terminated or truncated),
                    tracking_violation_fraction=float(
                        np.mean(block_errors > base.TOLERANCE_M)
                    ),
                    tracking_signed_median_margin=float(
                        np.median(block_errors) / base.TOLERANCE_M - 1.0
                    ),
                    mean_robot_force_n=float(np.mean(block_forces)),
                    mean_patient_active_task_support_n=float(
                        np.mean(info["macro_patient_active_task_supports_n"])
                    ),
                )
                history = next_history
                observation = next_observation
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                residuals.append(float(np.asarray(info["policy_action"])[0]))
                force_limit_count += int(info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break
            episode = base._episode_summary(
                episode_index=episode_index,
                reset_info=reset_info,
                errors=errors,
                forces=forces,
                residuals=residuals,
                terminated=terminated,
                truncated=truncated,
                force_limit_count=force_limit_count,
                decision_trace=decision_trace,
            )
            episode["training_scenario_id"] = int(reset_info["training_scenario_id"])
            episode["training_scenario_group_id"] = int(
                reset_info["training_scenario_group_id"]
            )
            episode["cell_key"] = cell
            episodes.append(episode)
            if episode_index >= FIRST_UPDATE_EPISODE_INDEX:
                for _ in range(UPDATES_PER_EPISODE):
                    update = learner.update(replay.sample(BATCH_SIZE))
                    updates.append(update)
                    if not update.all_finite:
                        raise RuntimeError("joint learner update became non-finite")
            entropy_schedule.append(
                {
                    "episode_index": episode_index,
                    "target_entropy_fraction": float(learner.target_entropy_fraction),
                    "updates_after_episode": int(learner.update_count),
                }
            )
    finally:
        env.close()

    cell_episode_counts: dict[str, int] = {}
    cell_transition_counts: dict[str, int] = {}
    phase_counts: dict[str, dict[str, int]] = {}
    for episode in episodes:
        cell = episode["cell_key"]
        cell_episode_counts[cell] = cell_episode_counts.get(cell, 0) + 1
        cell_transition_counts[cell] = cell_transition_counts.get(cell, 0) + int(
            episode["decision_count"]
        )
        phase = f"{float(episode['initial_phase_rad']):.12f}"
        phase_counts.setdefault(cell, {})[phase] = phase_counts.setdefault(cell, {}).get(
            phase, 0
        ) + 1

    integrity = {
        "exact_36_complete_episodes": len(episodes) == TRAIN_EPISODES
        and all(row["completed_by_time_limit"] for row in episodes),
        "all_training_values_finite": all(
            row["finite"] and not row["numerical_failure"] for row in episodes
        )
        and all(update.all_finite for update in updates),
        "no_training_robot_force_limit": all(
            row["robot_force_limit_count"] == 0 for row in episodes
        ),
        "nine_cells_equal_four_episodes": len(cell_episode_counts) == 9
        and set(cell_episode_counts.values()) == {4},
        "nine_cells_equal_two_hundred_transitions": len(cell_transition_counts) == 9
        and set(cell_transition_counts.values()) == {200},
        "four_phases_once_per_cell": all(
            len(counts) == 4 and set(counts.values()) == {1}
            for counts in phase_counts.values()
        ),
        "forced_exploration_four_per_action_per_episode": all(
            np.array_equal(counts, np.full(len(base.RESIDUAL_GRID), 16))
            for counts in forced_counts_by_cell.values()
        ),
        "exact_875_joint_updates": learner.update_count == EXPECTED_UPDATES,
    }
    return learner, {
        "episode_count": len(episodes),
        "decision_count": int(sum(row["decision_count"] for row in episodes)),
        "physical_sample_count": int(
            sum(row["physical_step_count"] for row in episodes)
        ),
        "replay_size": len(replay),
        "joint_update_count": learner.update_count,
        "cell_episode_counts": cell_episode_counts,
        "cell_transition_counts": cell_transition_counts,
        "cell_phase_counts": phase_counts,
        "forced_action_counts_by_cell": {
            key: value.astype(int).tolist()
            for key, value in sorted(forced_counts_by_cell.items())
        },
        "forced_action_counts_by_actual_state_regime": {
            key: value.astype(int).tolist()
            for key, value in forced_counts_by_regime.items()
        },
        "entropy_schedule": entropy_schedule,
        "final_alpha": updates[-1].alpha if updates else None,
        "final_entropy": updates[-1].entropy if updates else None,
        "actor_max_parameter_change": base._maximum_change(actor_before, learner.actor),
        "tracking_critics_max_parameter_change": base._maximum_change(
            tracking_before, learner.tracking_critics
        ),
        "patient_support_critics_max_parameter_change": base._maximum_change(
            support_before, learner.force_critics
        ),
        "integrity_gates": integrity,
        "episodes": episodes,
    }


def _evaluate_controller(config, normalized_grid, *, name: str, learner=None):
    env = _env(config, training=False, record_paper_physical_trace=True)
    rule = RuleAANController(ActionContract(config.action_profile)) if name == "rule_aan" else None
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            observation, info_for_controller = env.reset(
                seed=VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            reset_info = dict(info_for_controller)
            if rule is not None:
                rule.reset()
            history = OrderedHistory(
                int(env.observation_space.shape[0]),
                len(base.RESIDUAL_GRID),
                HISTORY_STEPS,
            )
            history.append(observation, None)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            trace: list[dict[str, Any]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            for decision_index in range(decisions_per_episode(config)):
                start_observation = np.asarray(observation, dtype=np.float64).copy()
                if name == "learned":
                    action_index = learner.act(*history.snapshot(), deterministic=True)
                    normalized_action = normalized_grid[action_index]
                    selection_mode = "frozen_deterministic_actor"
                elif name == "fixed_k30":
                    action_index = int(np.flatnonzero(base.RESIDUAL_GRID == 0.0)[0])
                    normalized_action = normalized_grid[action_index]
                    selection_mode = "fixed_k30"
                else:
                    normalized_action = rule.predict(observation, info_for_controller)
                    requested_residual = float(
                        ActionContract(config.action_profile).normalized_to_residual(
                            normalized_action
                        )[0]
                    )
                    action_index = int(np.argmin(np.abs(base.RESIDUAL_GRID - requested_residual)))
                    selection_mode = "existing_rule_aan_continuous"
                next_observation, reward, terminated, truncated, step_info = env.step(
                    normalized_action
                )
                block_errors = np.asarray(
                    step_info["macro_tracking_errors_m"], dtype=np.float64
                )
                block_forces = np.asarray(
                    step_info["macro_robot_forces_n"], dtype=np.float64
                )
                item = base._decision_trace_row(
                    config=config,
                    decision_index=decision_index,
                    start_observation=start_observation,
                    next_observation=next_observation,
                    action_index=action_index,
                    macro_reward=reward,
                    info=step_info,
                    block_errors=block_errors,
                    block_forces=block_forces,
                    selection_mode=selection_mode,
                )
                if name == "rule_aan":
                    item["requested_action_index"] = None
                    item["requested_delta_k"] = float(
                        ActionContract(config.action_profile).normalized_to_residual(
                            normalized_action
                        )[0]
                    )
                if name == "learned":
                    item["policy_decision"] = base._policy_decision_diagnostic(
                        learner, history, action_index
                    )
                trace.append(item)
                history.append(next_observation, action_index)
                observation = next_observation
                info_for_controller = step_info
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                residuals.append(float(np.asarray(step_info["policy_action"])[0]))
                force_limit_count += int(step_info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break
            episode = base._episode_summary(
                episode_index=episode_index,
                reset_info=reset_info,
                errors=errors,
                forces=forces,
                residuals=residuals,
                terminated=terminated,
                truncated=truncated,
                force_limit_count=force_limit_count,
                decision_trace=trace,
            )
            episode["training_scenario_id"] = int(reset_info["training_scenario_id"])
            episode["cell_key"] = _cell_key(
                episode["ability"], episode["response_branch"]
            )
            rows.append(episode)
    finally:
        env.close()
    return {"name": name, "episodes": rows, **_aggregate(rows)}


def _aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    excess = []
    patient_impulses = []
    robot_task_impulses = []
    action_changes = []
    post_recovery_action_changes = []
    repeated_after_recovery = []
    for episode in episodes:
        trace = episode["decision_trace"]
        errors = np.asarray(
            [value for row in trace for value in row["tracking_error_trace_m"]],
            dtype=np.float64,
        )
        excess.append(
            float(np.sum(np.maximum(errors - base.TOLERANCE_M, 0.0) / base.TOLERANCE_M) * 0.02)
        )
        patient_impulses.append(
            float(sum(row["block_patient_active_task_support_impulse_n_s"] for row in trace))
        )
        robot_task_impulses.append(
            float(sum(row["block_robot_task_support_impulse_n_s"] for row in trace))
        )
        actions = np.asarray([row["executed_delta_k"] for row in trace], dtype=float)
        changes = np.flatnonzero(~np.isclose(actions[1:], actions[:-1])) + 1
        action_changes.append(int(len(changes)))
        recovery_index = episode["paper_aan_metrics"]["recovery_decision_index"]
        after = changes[changes > recovery_index] if recovery_index is not None else np.asarray([], dtype=int)
        post_recovery_action_changes.append(int(len(after)))
        repeated_after_recovery.append(bool(len(after)))
        episode["normalized_excess_error_area_seconds"] = excess[-1]
        episode["patient_task_support_impulse_n_s"] = patient_impulses[-1]
        episode["robot_task_support_impulse_n_s"] = robot_task_impulses[-1]
        episode["action_change_count"] = action_changes[-1]
        episode["post_recovery_action_change_count"] = post_recovery_action_changes[-1]
    return {
        "episode_count": len(episodes),
        "all_complete_finite": all(
            row["completed_by_time_limit"]
            and row["finite"]
            and not row["numerical_failure"]
            and row["robot_force_limit_count"] == 0
            for row in episodes
        ),
        "recovery_rate": float(np.mean([row["recovered_within_session"] for row in episodes])),
        "equal_weight_mean_normalized_excess_error_area_seconds": float(np.mean(excess)),
        "equal_weight_mean_patient_task_support_impulse_n_s": float(np.mean(patient_impulses)),
        "equal_weight_mean_robot_task_support_impulse_n_s": float(np.mean(robot_task_impulses)),
        "median_tracking_error_m": float(np.median([row["median_tracking_error_m"] for row in episodes])),
        "maximum_tracking_error_m": float(np.max([row["maximum_tracking_error_m"] for row in episodes])),
        "mean_action_change_count": float(np.mean(action_changes)),
        "sessions_with_post_recovery_action_change": int(sum(repeated_after_recovery)),
        "executed_delta_k_counts": {
            str(float(value)): int(
                sum(
                    count
                    for row in episodes
                    for residual, count in row["executed_residual_counts"].items()
                    if np.isclose(float(residual), value)
                )
            )
            for value in base.RESIDUAL_GRID
        },
    }


def _provenance(result: dict[str, Any]):
    return [
        {
            "cell_key": row["cell_key"],
            "episode_seed": row["episode_seed"],
            "gaze_sequence": row["gaze_source_sequence_index"],
            "gaze_start": row["gaze_source_start_index"],
            "initial_phase_rad": row["initial_phase_rad"],
        }
        for row in result["episodes"]
    ]


def _paired_cells(learned, fixed, rule):
    tables = {
        name: {row["cell_key"]: row for row in result["episodes"]}
        for name, result in (("learned", learned), ("fixed_k30", fixed), ("rule_aan", rule))
    }
    rows = []
    for cell in sorted(tables["learned"]):
        item = {"cell_key": cell}
        for name, table in tables.items():
            source = table[cell]
            item[name] = {
                "recovered": source["recovered_within_session"],
                "normalized_excess_error_area_seconds": source[
                    "normalized_excess_error_area_seconds"
                ],
                "patient_task_support_impulse_n_s": source[
                    "patient_task_support_impulse_n_s"
                ],
                "robot_task_support_impulse_n_s": source[
                    "robot_task_support_impulse_n_s"
                ],
                "median_tracking_error_m": source["median_tracking_error_m"],
                "maximum_tracking_error_m": source["maximum_tracking_error_m"],
            }
        item["learned_simultaneously_worse_excess_and_robot_than_k30"] = bool(
            item["learned"]["normalized_excess_error_area_seconds"]
            > item["fixed_k30"]["normalized_excess_error_area_seconds"]
            and item["learned"]["robot_task_support_impulse_n_s"]
            > item["fixed_k30"]["robot_task_support_impulse_n_s"]
        )
        rows.append(item)
    return rows


def run() -> dict[str, Any]:
    if REPORT.exists() or CHECKPOINT.exists():
        raise FileExistsError("refusing to overwrite nine-patient pilot artifacts")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = k30._temporary_k30_config()
    normalized_grid = base._normalized_grid(config)
    if len(_scenarios(training=True)) != TRAIN_EPISODES or len(_scenarios(training=False)) != VALIDATION_EPISODES:
        raise RuntimeError("scenario count differs from the approved contract")
    learner, training = _train(config, normalized_grid)
    if not all(training["integrity_gates"].values()):
        raise RuntimeError(
            "training integrity gate failed: "
            + ", ".join(
                name for name, passed in training["integrity_gates"].items() if not passed
            )
        )

    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "diagnostic nine-patient shared-policy checkpoint",
            "model_retained_for_deployment": False,
            "random_seeds": {
                "learner": TRAIN_SEED,
                "training_scheduler": TRAIN_SCHEDULER_SEED,
                "training_scenario_namespace": TRAIN_SCENARIO_NAMESPACE,
                "validation_scheduler": VALIDATION_SCHEDULER_SEED,
                "validation_scenario_namespace": VALIDATION_SCENARIO_NAMESPACE,
            },
            "source_hashes": {
                "config_sha256": base._sha256(k30.CONFIG),
                "contract_sha256": base._sha256(CONTRACT),
                "runner_sha256": base._sha256(Path(__file__)),
            },
            "residual_grid": base.RESIDUAL_GRID,
            "history_steps": HISTORY_STEPS,
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )

    learned = _evaluate_controller(
        config, normalized_grid, name="learned", learner=learner
    )
    fixed = _evaluate_controller(config, normalized_grid, name="fixed_k30")
    rule = _evaluate_controller(config, normalized_grid, name="rule_aan")
    provenance_equal = _provenance(learned) == _provenance(fixed) == _provenance(rule)
    paired = _paired_cells(learned, fixed, rule)
    used_actions = sum(value > 0 for value in learned["executed_delta_k_counts"].values())
    primary_gates = {
        "all_nine_learned_sessions_recovered": learned["recovery_rate"] == 1.0,
        "learned_policy_used_at_least_two_actions": used_actions >= 2,
        "equal_weight_excess_area_not_higher_than_reference": learned[
            "equal_weight_mean_normalized_excess_error_area_seconds"
        ] <= fixed["equal_weight_mean_normalized_excess_error_area_seconds"],
        "equal_weight_robot_task_impulse_lower_than_reference": learned[
            "equal_weight_mean_robot_task_support_impulse_n_s"
        ] < fixed["equal_weight_mean_robot_task_support_impulse_n_s"],
        "equal_weight_patient_task_impulse_not_lower_than_reference": learned[
            "equal_weight_mean_patient_task_support_impulse_n_s"
        ] >= fixed["equal_weight_mean_patient_task_support_impulse_n_s"],
        "no_patient_cell_simultaneously_worse_excess_and_robot": not any(
            row["learned_simultaneously_worse_excess_and_robot_than_k30"]
            for row in paired
        ),
        "policy_redecided_after_recovery": learned[
            "sessions_with_post_recovery_action_change"
        ] > 0,
    }
    assert_patient_specific_primary_gates(primary_gates)
    integrity_gates = {
        **training["integrity_gates"],
        "validation_exact_27_sessions": sum(
            result["episode_count"] for result in (learned, fixed, rule)
        ) == 27,
        "validation_provenance_exactly_paired": provenance_equal,
        "all_validation_sessions_complete_finite": all(
            result["all_complete_finite"] for result in (learned, fixed, rule)
        ),
        "all_validation_ordered_traces_complete": all(
            base._ordered_trace_complete(result["episodes"])
            for result in (learned, fixed, rule)
        ),
    }
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "approved nine-patient shared-policy learnability pilot; diagnostic only",
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": base._sha256(CONTRACT),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "random_seeds": {
            "learner": TRAIN_SEED,
            "training_scheduler": TRAIN_SCHEDULER_SEED,
            "training_scenario_namespace": TRAIN_SCENARIO_NAMESPACE,
            "validation_scheduler": VALIDATION_SCHEDULER_SEED,
            "validation_scenario_namespace": VALIDATION_SCENARIO_NAMESPACE,
        },
        "source_hashes": {
            "config_sha256": base._sha256(k30.CONFIG),
            "contract_sha256": base._sha256(CONTRACT),
            "runner_sha256": base._sha256(Path(__file__)),
        },
        "objective": "tracking feasibility then maximum patient active task support",
        "runtime_seconds": float(time.perf_counter() - started),
        "configuration": {
            "base_k_n_per_m": config.base_k_n_per_m,
            "base_d_n_s_per_m": config.base_d_n_s_per_m,
            "base_m_kg": config.base_m_kg,
            "action_grid_delta_k": base.RESIDUAL_GRID.tolist(),
            "history_steps": HISTORY_STEPS,
            "history_seconds": 4.0,
            "decision_seconds": 0.5,
            "episode_seconds": 25.0,
            "initial_tracking_error_m": INITIAL_ERROR_M,
            "trajectory_period_seconds": PERIOD_SECONDS,
            "abilities": list(ABILITIES),
            "response_branches": [branch.value for branch in BRANCHES],
            "training_gaze_sources": sorted(TRAIN_GAZE),
            "validation_gaze_sources": sorted(VALIDATION_GAZE),
            "learning_rate": 3e-4,
            "batch_size": BATCH_SIZE,
            "tau": 0.005,
            "decision_discount_gamma": float(0.99**25),
            "effective_time_horizon_seconds": float(0.5 / (1.0 - 0.99**25)),
            "updates_per_eligible_episode": UPDATES_PER_EPISODE,
            "first_update_after_episode_index": FIRST_UPDATE_EPISODE_INDEX,
            "exploration_intervals": [list(value) for value in EXPLORATION_INTERVALS],
        },
        "training": training,
        "validation": {
            "learned": learned,
            "fixed_k30": fixed,
            "rule_aan": rule,
            "paired_cells": paired,
            "provenance_equal": provenance_equal,
        },
        "integrity_gates": integrity_gates,
        "primary_gates": primary_gates,
        "all_integrity_gates_passed": all(integrity_gates.values()),
        "all_primary_gates_passed": all(primary_gates.values()),
        "all_gates_passed": all(integrity_gates.values()) and all(primary_gates.values()),
        "model_retained_for_deployment": False,
        "checkpoint": str(CHECKPOINT.resolve()),
        "next_step_policy": (
            "stop on any scientific failure; do not tune, add episodes, add patients, or change algorithm"
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run()
    learned = report["validation"]["learned"]
    fixed = report["validation"]["fixed_k30"]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_integrity_gates": [
                    name for name, value in report["integrity_gates"].items() if not value
                ],
                "failed_primary_gates": [
                    name for name, value in report["primary_gates"].items() if not value
                ],
                "learned_recovery_rate": learned["recovery_rate"],
                "learned_actions": learned["executed_delta_k_counts"],
                "learned_excess_area": learned[
                    "equal_weight_mean_normalized_excess_error_area_seconds"
                ],
                "fixed_k30_excess_area": fixed[
                    "equal_weight_mean_normalized_excess_error_area_seconds"
                ],
                "learned_robot_task_impulse": learned[
                    "equal_weight_mean_robot_task_support_impulse_n_s"
                ],
                "fixed_k30_robot_task_impulse": fixed[
                    "equal_weight_mean_robot_task_support_impulse_n_s"
                ],
                "learned_patient_task_impulse": learned[
                    "equal_weight_mean_patient_task_support_impulse_n_s"
                ],
                "fixed_k30_patient_task_impulse": fixed[
                    "equal_weight_mean_patient_task_support_impulse_n_s"
                ],
                "report": str(REPORT),
                "checkpoint": str(CHECKPOINT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
