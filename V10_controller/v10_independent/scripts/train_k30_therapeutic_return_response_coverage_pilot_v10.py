"""Run the approved K30 therapeutic-return and response-coverage pilot."""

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

import train_k30_nine_patient_shared_policy_pilot_v10 as previous  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import (  # noqa: E402
    THERAPEUTIC_DECISION_SECONDS,
    THERAPEUTIC_FORCE_SCALE_N,
    THERAPEUTIC_SMOOTHNESS_WEIGHT,
    TaskFirstDiscreteSAC,
    TaskFirstHistoryTransitionReplay,
    compute_therapeutic_reward,
)
from v10_policy.complete_session import decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = (
    ROOT
    / "docs"
    / "V10_K30_THERAPEUTIC_RETURN_AND_RESPONSE_COVERAGE_NEXT_STEP_DESIGN.md"
)
REPORT = (
    ROOT
    / "reports"
    / "E1_K30_THERAPEUTIC_RETURN_RESPONSE_COVERAGE_PILOT.json"
)
CHECKPOINT = (
    ROOT
    / "reports"
    / "E1_K30_THERAPEUTIC_RETURN_RESPONSE_COVERAGE_PILOT.checkpoint.pt"
)
PREVIOUS_REPORT = ROOT / "reports" / "E1_K30_NINE_PATIENT_SHARED_POLICY_PILOT.json"

DECISION_DISCOUNT_GAMMA = 0.95
OLD_ACTION_TOTAL_VARIATION = 26.19


def _reward_components(
    *,
    patient_impulse: float,
    robot_impulse: float,
    executed_delta_k: float,
    previous_delta_k: float,
) -> dict[str, float]:
    scale = THERAPEUTIC_FORCE_SCALE_N * THERAPEUTIC_DECISION_SECONDS
    return {
        "normalized_patient_task_support": float(patient_impulse / scale),
        "normalized_robot_task_substitution": float(robot_impulse / scale),
        "action_change_penalty": float(
            THERAPEUTIC_SMOOTHNESS_WEIGHT
            * abs(executed_delta_k - previous_delta_k)
        ),
    }


def _response_episode_audit(episode: dict[str, Any]) -> dict[str, Any]:
    trace = episode["decision_trace"]
    triggered = [
        bool(value)
        for row in trace
        for value in row.get("candidate_response_triggered_trace", [])
    ]
    eligible = [
        bool(value)
        for row in trace
        for value in row.get("candidate_response_eligible_trace", [])
    ]
    recovery_sequences = [
        value
        for row in trace
        for value in row.get(
            "candidate_recovery_source_sequence_index_trace", []
        )
    ]
    recovery_indices = [
        value
        for row in trace
        for value in row.get("candidate_recovery_source_index_trace", [])
    ]
    step_changes = [
        value
        for row in trace
        for value in row.get("candidate_continuity_step_change_trace", [])
    ]
    velocity_changes = [
        value
        for row in trace
        for value in row.get("candidate_continuity_velocity_change_trace", [])
    ]
    step_limits = [
        value
        for row in trace
        for value in row.get("candidate_continuity_step_limit_trace", [])
    ]
    velocity_limits = [
        value
        for row in trace
        for value in row.get("candidate_continuity_velocity_limit_trace", [])
    ]
    failure_reasons = sorted(
        {
            str(value)
            for row in trace
            for value in row.get("candidate_response_failure_reason_trace", [])
            if value is not None
        }
    )
    actual_trigger = any(triggered)
    splice_recorded = bool(
        actual_trigger
        and any(value is not None for value in recovery_sequences)
        and any(value is not None for value in recovery_indices)
    )
    continuity_passed = bool(
        splice_recorded
        and all(
            change is None or float(change) <= float(limit) + 1e-12
            for change, limit in zip(step_changes, step_limits, strict=True)
        )
        and all(
            change is None or float(change) <= float(limit) + 1e-12
            for change, limit in zip(
                velocity_changes, velocity_limits, strict=True
            )
        )
    )
    return {
        "response_audit_trace_present": bool(triggered),
        "response_eligible": any(eligible),
        "response_triggered": actual_trigger,
        "recovery_splice_recorded": splice_recorded,
        "recovery_splice_continuity_passed": continuity_passed,
        "failure_reasons": failure_reasons,
    }


def _response_coverage(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        audit = _response_episode_audit(episode)
        episode["candidate_response_audit"] = audit
        cell = str(episode["cell_key"])
        item = by_cell.setdefault(
            cell,
            {
                "episode_count": 0,
                "eligible_episode_count": 0,
                "triggered_episode_count": 0,
                "continuous_recovery_splice_count": 0,
                "failure_reasons": set(),
            },
        )
        item["episode_count"] += 1
        item["eligible_episode_count"] += int(audit["response_eligible"])
        item["triggered_episode_count"] += int(audit["response_triggered"])
        item["continuous_recovery_splice_count"] += int(
            audit["recovery_splice_continuity_passed"]
        )
        item["failure_reasons"].update(audit["failure_reasons"])
    serializable = {
        key: {
            **value,
            "failure_reasons": sorted(value["failure_reasons"]),
        }
        for key, value in sorted(by_cell.items())
    }
    challenge = {
        key: value
        for key, value in serializable.items()
        if PatientResponseBranch.CHALLENGE_RESPONSIVE.value in key
    }
    nonchallenge = {
        key: value
        for key, value in serializable.items()
        if PatientResponseBranch.CHALLENGE_RESPONSIVE.value not in key
    }
    return {
        "by_cell": serializable,
        "all_episode_traces_present": all(
            row["candidate_response_audit"]["response_audit_trace_present"]
            for row in episodes
        ),
        "each_challenge_ability_triggered_with_continuous_splice": (
            len(challenge) == 3
            and all(
                row["triggered_episode_count"] >= 1
                and row["continuous_recovery_splice_count"] >= 1
                for row in challenge.values()
            )
        ),
        "stable_and_persistent_have_no_false_trigger": all(
            row["triggered_episode_count"] == 0 for row in nonchallenge.values()
        ),
    }


def _train(config, normalized_grid):
    env = previous._env(
        config, training=True, record_paper_physical_trace=False
    )
    observation_dim = int(env.observation_space.shape[0])
    learner = TaskFirstDiscreteSAC(
        observation_dim,
        len(base.RESIDUAL_GRID),
        seed=previous.TRAIN_SEED,
        gamma=DECISION_DISCOUNT_GAMMA,
        hidden_dim=48,
        secondary_objective="maximum_therapeutic_return",
    )
    replay = TaskFirstHistoryTransitionReplay(
        observation_dim,
        len(base.RESIDUAL_GRID),
        previous.HISTORY_STEPS,
        capacity=previous.REPLAY_CAPACITY,
        seed=previous.TRAIN_SEED,
    )
    actor_before = base._snapshot(learner.actor)
    tracking_before = base._snapshot(learner.tracking_critics)
    therapeutic_before = base._snapshot(learner.force_critics)
    episodes: list[dict[str, Any]] = []
    updates = []
    forced_counts_by_cell: dict[str, np.ndarray] = {}
    forced_counts_by_regime = {
        "recovery": np.zeros(len(base.RESIDUAL_GRID), dtype=np.int64),
        "qualified": np.zeros(len(base.RESIDUAL_GRID), dtype=np.int64),
    }
    entropy_schedule = []
    reward_path_rows: list[dict[str, float]] = []
    try:
        for episode_index in range(previous.TRAIN_EPISODES):
            if episode_index >= previous.FIRST_UPDATE_EPISODE_INDEX:
                fraction = (
                    episode_index - previous.FIRST_UPDATE_EPISODE_INDEX
                ) / max(
                    previous.TRAIN_EPISODES
                    - previous.FIRST_UPDATE_EPISODE_INDEX
                    - 1,
                    1,
                )
                learner.target_entropy_fraction = float(
                    previous.ENTROPY_START
                    + fraction
                    * (previous.ENTROPY_END - previous.ENTROPY_START)
                )
            observation, reset_info = env.reset(
                seed=(
                    previous.TRAIN_SCHEDULER_SEED
                    if episode_index == 0
                    else None
                )
            )
            history = OrderedHistory(
                observation_dim,
                len(base.RESIDUAL_GRID),
                previous.HISTORY_STEPS,
            )
            history.append(observation, None)
            schedule = previous._exploration_schedule(episode_index)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            decision_trace: list[dict[str, Any]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            cell = previous._cell_key(
                float(reset_info["episode_initial_ability"]),
                str(reset_info["training_response_branch"]),
            )
            forced_counts_by_cell.setdefault(
                cell, np.zeros(len(base.RESIDUAL_GRID), dtype=np.int64)
            )
            for decision_index in range(decisions_per_episode(config)):
                state = history.snapshot()
                start_observation = np.asarray(
                    observation, dtype=np.float64
                ).copy()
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
                next_observation, environment_reward, terminated, truncated, info = (
                    env.step(normalized_grid[action_index])
                )
                next_history = copy.deepcopy(history)
                next_history.append(next_observation, action_index)
                block_errors = np.asarray(
                    info["macro_tracking_errors_m"], dtype=np.float64
                )
                block_forces = np.asarray(
                    info["macro_robot_forces_n"], dtype=np.float64
                )
                executed_delta_k = float(np.asarray(info["policy_action"])[0])
                previous_delta_k = (
                    float(decision_trace[-1]["executed_delta_k"])
                    if decision_trace
                    else 0.0
                )
                patient_impulse = float(
                    info["macro_patient_active_task_support_impulse_n_s"]
                )
                robot_impulse = float(
                    info["macro_robot_task_support_impulse_n_s"]
                )
                therapeutic_reward = compute_therapeutic_reward(
                    patient_task_support_impulse_n_s=patient_impulse,
                    robot_task_support_impulse_n_s=robot_impulse,
                    executed_delta_k=executed_delta_k,
                    previous_executed_delta_k=previous_delta_k,
                )
                trace_row = base._decision_trace_row(
                    config=config,
                    decision_index=decision_index,
                    start_observation=start_observation,
                    next_observation=next_observation,
                    action_index=action_index,
                    macro_reward=environment_reward,
                    info=info,
                    block_errors=block_errors,
                    block_forces=block_forces,
                    selection_mode=selection_mode,
                )
                trace_row["therapeutic_reward"] = therapeutic_reward
                trace_row["therapeutic_reward_components"] = _reward_components(
                    patient_impulse=patient_impulse,
                    robot_impulse=robot_impulse,
                    executed_delta_k=executed_delta_k,
                    previous_delta_k=previous_delta_k,
                )
                trace_row["previous_executed_delta_k"] = previous_delta_k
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
                    patient_task_support_impulse_n_s=patient_impulse,
                    robot_task_support_impulse_n_s=robot_impulse,
                    therapeutic_reward=therapeutic_reward,
                )
                reward_path_rows.append(
                    {
                        "patient_impulse": patient_impulse,
                        "robot_impulse": robot_impulse,
                        "executed_delta_k": executed_delta_k,
                        "previous_delta_k": previous_delta_k,
                        "therapeutic_reward": therapeutic_reward,
                    }
                )
                history = next_history
                observation = next_observation
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                residuals.append(executed_delta_k)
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
            episode["training_scenario_id"] = int(
                reset_info["training_scenario_id"]
            )
            episode["training_scenario_group_id"] = int(
                reset_info["training_scenario_group_id"]
            )
            episode["cell_key"] = cell
            episodes.append(episode)
            if episode_index >= previous.FIRST_UPDATE_EPISODE_INDEX:
                for _ in range(previous.UPDATES_PER_EPISODE):
                    update = learner.update(replay.sample(previous.BATCH_SIZE))
                    updates.append(update)
                    if not update.all_finite:
                        raise RuntimeError("joint learner update became non-finite")
            entropy_schedule.append(
                {
                    "episode_index": episode_index,
                    "target_entropy_fraction": float(
                        learner.target_entropy_fraction
                    ),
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
        phase_counts.setdefault(cell, {})[phase] = phase_counts.setdefault(
            cell, {}
        ).get(phase, 0) + 1

    rewards = np.asarray(
        [row["therapeutic_reward"] for row in reward_path_rows], dtype=np.float64
    )
    recomputed = np.asarray(
        [
            compute_therapeutic_reward(
                patient_task_support_impulse_n_s=row["patient_impulse"],
                robot_task_support_impulse_n_s=row["robot_impulse"],
                executed_delta_k=row["executed_delta_k"],
                previous_executed_delta_k=row["previous_delta_k"],
            )
            for row in reward_path_rows
        ],
        dtype=np.float64,
    )
    replay_alignment = bool(
        len(rewards) == len(replay)
        and np.allclose(
            replay.patient_task_support_impulses_n_s[: len(replay)],
            [row["patient_impulse"] for row in reward_path_rows],
            rtol=0.0,
            atol=1e-6,
        )
        and np.allclose(
            replay.robot_task_support_impulses_n_s[: len(replay)],
            [row["robot_impulse"] for row in reward_path_rows],
            rtol=0.0,
            atol=1e-6,
        )
        and np.allclose(
            replay.therapeutic_rewards[: len(replay)],
            rewards,
            rtol=0.0,
            atol=1e-6,
        )
    )
    response = _response_coverage(episodes)
    integrity = {
        "exact_36_complete_episodes": len(episodes)
        == previous.TRAIN_EPISODES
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
        "nine_cells_equal_two_hundred_transitions": len(
            cell_transition_counts
        )
        == 9
        and set(cell_transition_counts.values()) == {200},
        "four_phases_once_per_cell": all(
            len(counts) == 4 and set(counts.values()) == {1}
            for counts in phase_counts.values()
        ),
        "forced_exploration_four_per_action_per_episode": all(
            np.array_equal(
                counts, np.full(len(base.RESIDUAL_GRID), 16)
            )
            for counts in forced_counts_by_cell.values()
        ),
        "exact_875_joint_updates": learner.update_count
        == previous.EXPECTED_UPDATES,
        "therapeutic_reward_recomputed_exactly": bool(
            np.allclose(rewards, recomputed, rtol=0.0, atol=1e-12)
        ),
        "therapeutic_replay_trace_alignment": replay_alignment,
        "response_audit_trace_present_for_every_episode": response[
            "all_episode_traces_present"
        ],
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
        "actor_max_parameter_change": base._maximum_change(
            actor_before, learner.actor
        ),
        "tracking_critics_max_parameter_change": base._maximum_change(
            tracking_before, learner.tracking_critics
        ),
        "therapeutic_return_critics_max_parameter_change": base._maximum_change(
            therapeutic_before, learner.force_critics
        ),
        "therapeutic_reward_summary": {
            "minimum": float(np.min(rewards)),
            "mean": float(np.mean(rewards)),
            "maximum": float(np.max(rewards)),
        },
        "response_coverage": response,
        "integrity_gates": integrity,
        "episodes": episodes,
    }


def _add_action_total_variation(result: dict[str, Any]) -> None:
    values = []
    for episode in result["episodes"]:
        actions = np.asarray(
            [row["executed_delta_k"] for row in episode["decision_trace"]],
            dtype=np.float64,
        )
        total_variation = float(np.sum(np.abs(np.diff(actions))))
        episode["action_total_variation"] = total_variation
        values.append(total_variation)
    result["mean_action_total_variation"] = float(np.mean(values))


def run() -> dict[str, Any]:
    if REPORT.exists() or CHECKPOINT.exists():
        raise FileExistsError(
            "refusing to overwrite therapeutic-return pilot artifacts"
        )
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = k30._temporary_k30_config()
    normalized_grid = base._normalized_grid(config)
    if (
        len(previous._scenarios(training=True)) != previous.TRAIN_EPISODES
        or len(previous._scenarios(training=False))
        != previous.VALIDATION_EPISODES
    ):
        raise RuntimeError("scenario count differs from the approved contract")

    learner, training = _train(config, normalized_grid)
    if not all(training["integrity_gates"].values()):
        raise RuntimeError(
            "training integrity gate failed: "
            + ", ".join(
                name
                for name, passed in training["integrity_gates"].items()
                if not passed
            )
        )

    learned = previous._evaluate_controller(
        config, normalized_grid, name="learned", learner=learner
    )
    fixed = previous._evaluate_controller(
        config, normalized_grid, name="fixed_k30"
    )
    rule = previous._evaluate_controller(
        config, normalized_grid, name="rule_aan"
    )
    for result in (learned, fixed, rule):
        _add_action_total_variation(result)
        result["response_coverage"] = _response_coverage(result["episodes"])

    provenance_equal = (
        previous._provenance(learned)
        == previous._provenance(fixed)
        == previous._provenance(rule)
    )
    paired = previous._paired_cells(learned, fixed, rule)
    used_actions = sum(
        value > 0 for value in learned["executed_delta_k_counts"].values()
    )
    response_gates = {
        "each_challenge_ability_triggered_with_continuous_splice": training[
            "response_coverage"
        ]["each_challenge_ability_triggered_with_continuous_splice"],
        "stable_and_persistent_have_no_false_trigger": training[
            "response_coverage"
        ]["stable_and_persistent_have_no_false_trigger"],
    }
    primary_gates = {
        "all_nine_learned_sessions_recovered": learned["recovery_rate"] == 1.0,
        "learned_policy_used_at_least_two_actions": used_actions >= 2,
        "equal_weight_robot_task_impulse_lower_than_reference": learned[
            "equal_weight_mean_robot_task_support_impulse_n_s"
        ]
        < fixed["equal_weight_mean_robot_task_support_impulse_n_s"],
        "equal_weight_patient_task_impulse_not_lower_than_reference": learned[
            "equal_weight_mean_patient_task_support_impulse_n_s"
        ]
        >= fixed["equal_weight_mean_patient_task_support_impulse_n_s"],
        "no_patient_cell_simultaneously_worse_excess_and_robot": not any(
            row["learned_simultaneously_worse_excess_and_robot_than_k30"]
            for row in paired
        ),
        "policy_redecided_after_recovery": learned[
            "sessions_with_post_recovery_action_change"
        ]
        > 0,
        "mean_action_total_variation_below_previous_policy": learned[
            "mean_action_total_variation"
        ]
        < OLD_ACTION_TOTAL_VARIATION,
        **response_gates,
    }
    assert_patient_specific_primary_gates(primary_gates)
    integrity_gates = {
        **training["integrity_gates"],
        "validation_exact_27_sessions": sum(
            result["episode_count"] for result in (learned, fixed, rule)
        )
        == 27,
        "validation_provenance_exactly_paired": provenance_equal,
        "all_validation_sessions_complete_finite": all(
            result["all_complete_finite"] for result in (learned, fixed, rule)
        ),
        "all_validation_ordered_traces_complete": all(
            base._ordered_trace_complete(result["episodes"])
            for result in (learned, fixed, rule)
        ),
        "all_validation_response_traces_present": all(
            result["response_coverage"]["all_episode_traces_present"]
            for result in (learned, fixed, rule)
        ),
    }

    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "diagnostic therapeutic-return shared-policy checkpoint",
            "model_retained_for_deployment": False,
            "random_seeds": {
                "learner": previous.TRAIN_SEED,
                "training_scheduler": previous.TRAIN_SCHEDULER_SEED,
                "training_scenario_namespace": previous.TRAIN_SCENARIO_NAMESPACE,
                "validation_scheduler": previous.VALIDATION_SCHEDULER_SEED,
                "validation_scenario_namespace": previous.VALIDATION_SCENARIO_NAMESPACE,
            },
            "source_hashes": {
                "config_sha256": base._sha256(k30.CONFIG),
                "contract_sha256": base._sha256(CONTRACT),
                "runner_sha256": base._sha256(Path(__file__)),
            },
            "residual_grid": base.RESIDUAL_GRID,
            "history_steps": previous.HISTORY_STEPS,
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )

    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "approved therapeutic-return and response-coverage pilot; diagnostic only",
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": base._sha256(CONTRACT),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "random_seeds": {
            "learner": previous.TRAIN_SEED,
            "training_scheduler": previous.TRAIN_SCHEDULER_SEED,
            "training_scenario_namespace": previous.TRAIN_SCENARIO_NAMESPACE,
            "validation_scheduler": previous.VALIDATION_SCHEDULER_SEED,
            "validation_scenario_namespace": previous.VALIDATION_SCENARIO_NAMESPACE,
        },
        "source_hashes": {
            "config_sha256": base._sha256(k30.CONFIG),
            "contract_sha256": base._sha256(CONTRACT),
            "runner_sha256": base._sha256(Path(__file__)),
            "previous_report_sha256": base._sha256(PREVIOUS_REPORT),
        },
        "objective": "tracking feasibility then maximum therapeutic return",
        "runtime_seconds": float(time.perf_counter() - started),
        "configuration": {
            "base_k_n_per_m": config.base_k_n_per_m,
            "base_d_n_s_per_m": config.base_d_n_s_per_m,
            "base_m_kg": config.base_m_kg,
            "action_grid_delta_k": base.RESIDUAL_GRID.tolist(),
            "observation_dimension": int(learner.observation_dim),
            "history_steps": previous.HISTORY_STEPS,
            "history_seconds": 4.0,
            "decision_seconds": THERAPEUTIC_DECISION_SECONDS,
            "episode_seconds": 25.0,
            "initial_tracking_error_m": previous.INITIAL_ERROR_M,
            "trajectory_period_seconds": previous.PERIOD_SECONDS,
            "abilities": list(previous.ABILITIES),
            "response_branches": [
                branch.value for branch in previous.BRANCHES
            ],
            "training_gaze_sources": sorted(previous.TRAIN_GAZE),
            "validation_gaze_sources": sorted(previous.VALIDATION_GAZE),
            "learning_rate": 3e-4,
            "batch_size": previous.BATCH_SIZE,
            "tau": 0.005,
            "decision_discount_gamma": DECISION_DISCOUNT_GAMMA,
            "effective_time_horizon_seconds": float(
                THERAPEUTIC_DECISION_SECONDS
                / (1.0 - DECISION_DISCOUNT_GAMMA)
            ),
            "therapeutic_force_scale_n": THERAPEUTIC_FORCE_SCALE_N,
            "therapeutic_smoothness_weight": THERAPEUTIC_SMOOTHNESS_WEIGHT,
            "updates_per_eligible_episode": previous.UPDATES_PER_EPISODE,
            "first_update_after_episode_index": previous.FIRST_UPDATE_EPISODE_INDEX,
            "exploration_intervals": [
                list(value) for value in previous.EXPLORATION_INTERVALS
            ],
        },
        "reward_path": {
            "physical_inputs": [
                "patient active task-direction support impulse over 0.5 s",
                "robot task-direction support impulse over 0.5 s",
                "executed delta_k",
                "previous executed delta_k",
            ],
            "formula": "(I_patient-I_robot)/(15*0.5)-0.1*abs(delta_k_t-delta_k_t-1)",
            "replay_field": "therapeutic_rewards",
            "critic_objective": "same-objective twin discounted therapeutic return",
            "actor_rule": "maximize conservative therapeutic return only inside tracking-qualified action mask",
        },
        "training": training,
        "validation": {
            "learned": learned,
            "fixed_k30": fixed,
            "rule_aan": rule,
            "paired_cells": paired,
            "provenance_equal": provenance_equal,
            "previous_policy_report_read_only": str(PREVIOUS_REPORT.resolve()),
        },
        "integrity_gates": integrity_gates,
        "primary_gates": primary_gates,
        "all_integrity_gates_passed": all(integrity_gates.values()),
        "all_primary_gates_passed": all(primary_gates.values()),
        "all_gates_passed": all(integrity_gates.values())
        and all(primary_gates.values()),
        "model_retained_for_deployment": False,
        "checkpoint": str(CHECKPOINT.resolve()),
        "next_step_policy": "stop on scientific failure; no automatic tuning or altered rerun",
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
                    name
                    for name, value in report["integrity_gates"].items()
                    if not value
                ],
                "failed_primary_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "learned_recovery_rate": learned["recovery_rate"],
                "learned_actions": learned["executed_delta_k_counts"],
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
                "learned_action_total_variation": learned[
                    "mean_action_total_variation"
                ],
                "training_response_coverage": report["training"][
                    "response_coverage"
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
