"""Train and evaluate the approved balanced complete-episode SAC pilot."""

from __future__ import annotations

import copy
from dataclasses import replace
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

import audit_per_patient_closed_loop_reference_v10 as reference_audit  # noqa: E402
import diagnose_action_conditioned_recurrent_learner_v10 as learner_diag  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.balanced_recurrent_replay import (  # noqa: E402
    BalancedEpisodeSequenceReplay,
)
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONTRACT = ROOT / "docs" / "V10_BALANCED_COMPLETE_EPISODE_RECURRENT_SAC_DESIGN.md"
PHASE0_REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.json"
PHASE0_DATASET = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.npz"
PHASE0_STATE = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.initial_state.pt"
REFERENCE_REPORT = ROOT / "reports" / "E1_PER_PATIENT_CLOSED_LOOP_REFERENCE_CORRECTED_PROVENANCE.json"
HISTORICAL_PILOT = ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.json"
REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_RECURRENT_SAC.json"
MODEL = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_RECURRENT_SAC.model.pt"
UPDATES = 3250
BATCH_SIZE = 32
TRACE_UPDATES = (0, 250, 500, 1000, 2000, 3250)
CRITIC_CHECKPOINTS = (10, 30)
CRITIC_SCHEDULER_SEED = 2026080632


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_phase0(
    config: V10EnvConfig,
) -> tuple[Stage1SACLearner, BalancedEpisodeSequenceReplay, dict, dict[str, np.ndarray]]:
    phase0 = json.loads(PHASE0_REPORT.read_text(encoding="utf-8"))
    if not phase0["joint_training_authorized"]:
        raise RuntimeError("Phase 0 did not authorize joint training")
    if phase0["artifact_hashes"][str(PHASE0_DATASET.resolve())] != _sha256(PHASE0_DATASET):
        raise RuntimeError("Phase 0 dataset hash mismatch")
    if phase0["artifact_hashes"][str(PHASE0_STATE.resolve())] != _sha256(PHASE0_STATE):
        raise RuntimeError("Phase 0 initial-state hash mismatch")
    arrays = dict(np.load(PHASE0_DATASET, allow_pickle=False))
    state = torch.load(PHASE0_STATE, map_location="cpu", weights_only=False)
    learner = Stage1SACLearner(
        "recurrent",
        int(arrays["observations"].shape[-1]),
        int(arrays["commanded_actions"].shape[-1]),
        seed=pilot.TRAIN_SEED,
        macro_gamma=config.reward_discount_gamma ** decision_repeat_steps(config),
    )
    saved = state["learner"]
    learner.actor.load_state_dict(saved["actor"])
    learner.critics.load_state_dict(saved["critics"])
    learner.target_critics.load_state_dict(saved["target_critics"])
    learner.log_alpha.data.copy_(saved["log_alpha"])
    learner.update_count = int(saved["update_count"])
    torch.set_rng_state(state["torch_rng_state_after_collection"])

    replay = BalancedEpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        expected_episode_count=72,
        burn_in_steps=pilot.BURN_IN_STEPS,
        unroll_steps=pilot.UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=pilot.TRAIN_SEED,
    )
    for episode_index in range(72):
        replay.add_episode(
            session_id=str(arrays["session_ids"][episode_index]),
            scenario_group_id=str(arrays["scenario_group_ids"][episode_index]),
            observations=arrays["observations"][episode_index],
            commanded_actions=arrays["commanded_actions"][episode_index],
            executed_actions=arrays["executed_actions"][episode_index],
            rewards=arrays["rewards"][episode_index],
            reward_components=arrays["reward_components"][episode_index],
            terminated=arrays["terminated"][episode_index],
            truncated=arrays["truncated"][episode_index],
        )
    return learner, replay, phase0, arrays


def _trace(
    learner: Stage1SACLearner,
    observations: np.ndarray,
    previous_actions: np.ndarray,
    normalized_grid: np.ndarray,
    *,
    update_result: Any | None,
    replay: BalancedEpisodeSequenceReplay,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    q_values = learner.critic_action_values(
        observations, previous_actions, normalized_grid
    )
    audit = replay.sampling_audit()
    episode_counts = np.asarray(audit["episode_draw_counts"], dtype=np.int64)
    case_counts = {}
    for ability in pilot.ABILITIES:
        for branch in pilot.BRANCHES:
            mask = np.isclose(arrays["abilities"].astype(float), ability) & (
                arrays["response_branches"].astype(str) == branch
            )
            case_counts[f"ability_{ability:.2f}__{branch}"] = int(
                np.sum(episode_counts[mask])
            )
    task_counts = {
        str(int(group)): int(
            np.sum(episode_counts[arrays["task_group_ids"] == group])
        )
        for group in np.unique(arrays["task_group_ids"])
    }
    return {
        "update": int(learner.update_count),
        "critic_loss": None if update_result is None else update_result.critic_loss,
        "actor_loss": None if update_result is None else update_result.actor_loss,
        "alpha": float(learner.alpha.detach().cpu().item()),
        "actor_gradient_norm": (
            None
            if update_result is None
            else learner_diag._actor_gradient_norm(learner)
        ),
        "probe_actor": learner_diag._trace_actor(
            learner, observations, previous_actions
        ),
        "critic_grid_values": q_values.tolist(),
        "critic_action_span": float(np.ptp(q_values)),
        "episode_draw_count_min": audit["episode_draw_count_min"],
        "episode_draw_count_max": audit["episode_draw_count_max"],
        "episode_draw_count_span": audit["episode_draw_count_span"],
        "maximum_start_count_span": audit[
            "maximum_within_episode_start_count_span"
        ],
        "patient_case_draw_counts": case_counts,
        "task_group_draw_counts": task_counts,
    }


def _train(
    config: V10EnvConfig,
) -> tuple[Stage1SACLearner, dict[str, Any], dict[str, np.ndarray]]:
    learner, replay, phase0, arrays = _load_phase0(config)
    reward_mean = float(phase0["frozen_raw_reward_mean"])
    reward_std = float(phase0["frozen_raw_reward_std"])
    probe_observations = arrays["observations"][0, :12].astype(np.float32)
    probe_previous = learner_diag._aligned_previous_actions(
        probe_observations,
        arrays["commanded_actions"][0],
    )
    action_contract = ActionContract(config.action_profile)
    normalized_grid = np.stack(
        [
            action_contract.residual_to_normalized([value]).astype(np.float32)
            for value in pilot.FIXED_RESIDUAL_GRID
        ]
    )
    actor_before = pilot._parameter_snapshot(learner.actor)
    critics_before = pilot._parameter_snapshot(learner.critics)
    targets_before = pilot._parameter_snapshot(learner.target_critics)
    alpha_before = float(learner.alpha.detach().cpu().item())
    traces = [
        _trace(
            learner,
            probe_observations,
            probe_previous,
            normalized_grid,
            update_result=None,
            replay=replay,
            arrays=arrays,
        )
    ]
    updates = []
    for _ in range(UPDATES):
        raw_batch = replay.sample(BATCH_SIZE)
        normalized = replace(
            raw_batch,
            rewards=(raw_batch.rewards - reward_mean) / reward_std,
        )
        result = learner.update(normalized)
        updates.append(result)
        if not result.all_finite:
            raise RuntimeError("balanced joint update became non-finite")
        if learner.update_count in TRACE_UPDATES[1:]:
            traces.append(
                _trace(
                    learner,
                    probe_observations,
                    probe_previous,
                    normalized_grid,
                    update_result=result,
                    replay=replay,
                    arrays=arrays,
                )
            )
    sampling = replay.sampling_audit()
    training = {
        "episode_count": 72,
        "joint_update_count": learner.update_count,
        "batch_size": BATCH_SIZE,
        "sequence_draw_count": sampling["total_draw_count"],
        "frozen_raw_reward_sample_count": phase0[
            "frozen_raw_reward_sample_count"
        ],
        "frozen_raw_reward_mean": reward_mean,
        "frozen_raw_reward_std": reward_std,
        "normalization_source": "all_72_complete_phase0_episodes",
        "actor_max_parameter_change": pilot._maximum_parameter_change(
            actor_before, learner.actor
        ),
        "critics_max_parameter_change": pilot._maximum_parameter_change(
            critics_before, learner.critics
        ),
        "target_critics_max_parameter_change": pilot._maximum_parameter_change(
            targets_before, learner.target_critics
        ),
        "alpha_initial": alpha_before,
        "alpha_final": float(learner.alpha.detach().cpu().item()),
        "last_100_mean_critic_loss": float(
            np.mean([item.critic_loss for item in updates[-100:]])
        ),
        "last_100_mean_actor_loss": float(
            np.mean([item.actor_loss for item in updates[-100:]])
        ),
        "all_updates_finite": bool(all(item.all_finite for item in updates)),
        "sampling": sampling,
        "optimization_trace": traces,
    }
    return learner, training, arrays


def _heldout_patient_metrics(
    learned: dict[str, Any],
    fixed_results: list[dict[str, Any]],
) -> dict[str, Any]:
    learned_rows = learned["episodes"]
    residuals = np.asarray(pilot.FIXED_RESIDUAL_GRID, dtype=np.float64)
    fixed_returns = np.asarray(
        [
            [result["episodes"][index]["episode_return"] for result in fixed_results]
            for index in range(len(learned_rows))
        ],
        dtype=np.float64,
    )
    learned_returns = np.asarray(
        [row["episode_return"] for row in learned_rows], dtype=np.float64
    )
    reference_indices = np.argmax(fixed_returns, axis=1)
    reference_returns = np.max(fixed_returns, axis=1)
    learned_gaps = reference_returns - learned_returns
    shared_index = int(np.argmax(np.mean(fixed_returns, axis=0)))
    shared_returns = fixed_returns[:, shared_index]
    shared_gaps = reference_returns - shared_returns
    rows = []
    for index, learned_row in enumerate(learned_rows):
        rows.append(
            {
                "scenario_id": learned_row["scenario_id"],
                "ability": learned_row["ability"],
                "response_branch": learned_row["response_branch"],
                "patient_reference_residual": float(
                    residuals[reference_indices[index]]
                ),
                "patient_reference_return": float(reference_returns[index]),
                "learned_return": float(learned_returns[index]),
                "learned_gap": float(learned_gaps[index]),
                "shared_fixed_return": float(shared_returns[index]),
                "shared_fixed_gap": float(shared_gaps[index]),
            }
        )
    patient_types = []
    for ability in pilot.ABILITIES:
        for branch in pilot.BRANCHES:
            selected = np.asarray(
                [
                    index
                    for index, row in enumerate(learned_rows)
                    if np.isclose(row["ability"], ability)
                    and row["response_branch"] == branch
                ],
                dtype=np.int64,
            )
            patient_types.append(
                {
                    "patient_type": f"ability_{ability:.2f}__{branch}",
                    "case_count": int(len(selected)),
                    "learned_mean_gap": float(np.mean(learned_gaps[selected])),
                    "shared_fixed_mean_gap": float(
                        np.mean(shared_gaps[selected])
                    ),
                    "learned_mean_return": float(
                        np.mean(learned_returns[selected])
                    ),
                    "patient_reference_mean_return": float(
                        np.mean(reference_returns[selected])
                    ),
                }
            )
    learned_type_gaps = np.asarray(
        [row["learned_mean_gap"] for row in patient_types], dtype=np.float64
    )
    shared_type_gaps = np.asarray(
        [row["shared_fixed_mean_gap"] for row in patient_types], dtype=np.float64
    )
    return {
        "scenario_rows": rows,
        "patient_type_rows": patient_types,
        "patient_reference_residual_counts": {
            f"{value:+.2f}": int(np.sum(reference_indices == index))
            for index, value in enumerate(residuals)
        },
        "secondary_shared_fixed_residual": float(residuals[shared_index]),
        "learned_equal_weight_mean_patient_gap": float(
            np.mean(learned_type_gaps)
        ),
        "shared_fixed_equal_weight_mean_patient_gap": float(
            np.mean(shared_type_gaps)
        ),
        "learned_worst_patient_gap": float(np.max(learned_type_gaps)),
        "shared_fixed_worst_patient_gap": float(np.max(shared_type_gaps)),
    }


def _common_probe_policy_check(
    learner: Stage1SACLearner,
    config: V10EnvConfig,
) -> dict[str, Any]:
    references = json.loads(REFERENCE_REPORT.read_text(encoding="utf-8"))
    reference_by_key = {
        row["patient_key"]: row for row in references["patients"]
    }
    rows = []
    traces: dict[str, np.ndarray] = {}
    repeat_steps = decision_repeat_steps(config)
    for branch in reference_audit.BRANCHES:
        for ability in reference_audit.ABILITIES:
            env = ActionConditionedPatientEnv(
                config,
                response_branch=branch,
                ability=ability,
                low_participation_recruitment_fraction=reference_audit.LOW_RECRUITMENT,
                seed=reference_audit.ROOT_SEED,
            )
            observation, info = env.reset(
                seed=reference_audit.ROOT_SEED,
                options={
                    "trajectory_period_seconds": reference_audit.PERIOD_SECONDS,
                    "initial_phase_rad": reference_audit.PHASE_RAD,
                    "initial_joint_offset_rad": list(
                        reference_audit.INITIAL_JOINT_OFFSET
                    ),
                },
            )
            accumulator = reference_audit.EpisodeAccumulator()
            hidden = None
            previous_action = np.zeros(1, dtype=np.float32)
            diagnostic_actions = []
            try:
                for index, residual in enumerate(reference_audit.PREFIX_RESIDUALS):
                    ignored, hidden = learner.deterministic_action(
                        observation, previous_action, hidden
                    )
                    diagnostic_actions.append(float(ignored[0]))
                    action = reference_audit._normalized_action(env, residual)
                    observation, info, terminated, truncated = (
                        reference_audit._macro_step(
                            env,
                            action,
                            accumulator,
                            repeat_steps=repeat_steps,
                            micro_gamma=config.reward_discount_gamma,
                        )
                    )
                    previous_action = action
                    if terminated or truncated:
                        raise RuntimeError("common-probe prefix ended early")
                while accumulator.decision_count < decisions_per_episode(config):
                    action, hidden = learner.deterministic_action(
                        observation, previous_action, hidden
                    )
                    diagnostic_actions.append(float(action[0]))
                    observation, info, terminated, truncated = (
                        reference_audit._macro_step(
                            env,
                            action,
                            accumulator,
                            repeat_steps=repeat_steps,
                            micro_gamma=config.reward_discount_gamma,
                        )
                    )
                    previous_action = action
                    if terminated or truncated:
                        break
            finally:
                env.close()
            key = reference_audit._patient_key(ability, branch)
            reference = reference_by_key[key]
            rows.append(
                {
                    "patient_key": key,
                    "ability": ability,
                    "response_branch": branch.value,
                    "learned_complete_return": accumulator.episode_return,
                    "patient_fixed_continuation_reference_return": reference[
                        "patient_reference_return"
                    ],
                    "gap_to_patient_fixed_continuation_reference": float(
                        reference["patient_reference_return"]
                        - accumulator.episode_return
                    ),
                    "response_triggered": accumulator.response_triggered,
                    "complete": accumulator.decision_count == 50,
                    "finite": accumulator.all_finite,
                    "robot_force_limit_count": accumulator.robot_force_limit_count,
                }
            )
            traces[key] = np.asarray(diagnostic_actions, dtype=np.float64)
    paired = []
    for ability in reference_audit.ABILITIES:
        left = traces[
            reference_audit._patient_key(
                ability, PatientResponseBranch.CHALLENGE_RESPONSIVE
            )
        ]
        right = traces[
            reference_audit._patient_key(
                ability, PatientResponseBranch.PERSISTENT_LOW
            )
        ]
        difference = np.abs(left - right)
        first = np.flatnonzero(difference > 0.0)
        paired.append(
            {
                "ability": ability,
                "first_action_difference_decision": (
                    None if len(first) == 0 else int(first[0])
                ),
                "maximum_action_difference": float(np.max(difference)),
            }
        )
    return {"patients": rows, "paired_action_checks": paired}


def _heldout_critic_check(
    learner: Stage1SACLearner,
    config: V10EnvConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidates = np.asarray(pilot.FIXED_RESIDUAL_GRID, dtype=np.float64)
    rows = []
    totals = {
        "branch_count": 0,
        "complete_branch_count": 0,
        "finite_branch_count": 0,
        "numerical_failure_count": 0,
        "robot_force_limit_count": 0,
    }
    for scenario in pilot._validation_scenarios():
        for checkpoint in CRITIC_CHECKPOINTS:
            env = make_action_conditioned_complete_session_env(
                config,
                scheduler_seed=CRITIC_SCHEDULER_SEED,
                scenarios=(scenario,),
                allowed_gaze_trials=pilot.VALIDATION_GAZE_TRIALS,
            )
            try:
                observation, reset_info = env.reset(seed=CRITIC_SCHEDULER_SEED)
                observations = [np.asarray(observation, dtype=np.float32)]
                commands = []
                hidden = None
                previous = np.zeros(1, dtype=np.float32)
                for _ in range(checkpoint):
                    action, hidden = learner.deterministic_action(
                        observation, previous, hidden
                    )
                    observation, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        raise RuntimeError("held-out Critic prehistory ended early")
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
                        for value in candidates
                    ]
                )
                q_values = learner.critic_action_values(
                    observation_array, previous_array, normalized
                )
                measured = []
                integrities = []
                for candidate in normalized:
                    value, integrity = learner_diag._run_policy_branch(
                        learner,
                        env,
                        actor_hidden,
                        candidate,
                        remaining_decisions=50 - checkpoint,
                    )
                    measured.append(value)
                    integrities.append(integrity)
                    totals["branch_count"] += 1
                    totals["complete_branch_count"] += int(integrity["complete"])
                    totals["finite_branch_count"] += int(integrity["all_finite"])
                    totals["numerical_failure_count"] += int(
                        integrity["numerical_failure_count"]
                    )
                    totals["robot_force_limit_count"] += int(
                        integrity["robot_force_limit_count"]
                    )
                measured_array = np.asarray(measured, dtype=np.float64)
                selected = int(np.argmax(q_values))
                best = int(np.argmax(measured_array))
                rows.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "ability": scenario.ability,
                        "response_branch": scenario.response_branch,
                        "checkpoint_decision": checkpoint,
                        "critic_values": q_values.tolist(),
                        "measured_returns": measured_array.tolist(),
                        "rank_correlation": learner_diag._spearman(
                            q_values, measured_array
                        ),
                        "critic_selected_residual": float(candidates[selected]),
                        "measured_best_residual": float(candidates[best]),
                        "critic_selected_regret": float(
                            measured_array[best] - measured_array[selected]
                        ),
                        "uniform_random_expected_regret": float(
                            measured_array[best] - np.mean(measured_array)
                        ),
                    }
                )
            finally:
                env.close()
    summary = {
        "history_count": len(rows),
        "branch_integrity": totals,
        "mean_rank_correlation": float(
            np.mean([row["rank_correlation"] for row in rows])
        ),
        "median_rank_correlation": float(
            np.median([row["rank_correlation"] for row in rows])
        ),
        "mean_critic_selected_regret": float(
            np.mean([row["critic_selected_regret"] for row in rows])
        ),
        "mean_uniform_random_expected_regret": float(
            np.mean([row["uniform_random_expected_regret"] for row in rows])
        ),
    }
    return summary, rows


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists() or MODEL.exists():
        raise FileExistsError("balanced pilot artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, training, phase0_arrays = _train(config)

    learned = pilot._evaluate(
        config,
        learner,
        name="balanced_recurrent_sac",
        selector_factory=lambda _env: pilot._LearnedSelector(learner),
    )
    historical = json.loads(HISTORICAL_PILOT.read_text(encoding="utf-8"))
    fixed_results = historical["evaluation"]["fixed_residuals"]
    rule = historical["evaluation"]["rule"]
    provenance_exact = all(
        pilot._provenance(result["episodes"])
        == pilot._provenance(learned["episodes"])
        for result in (*fixed_results, rule)
    )
    patient_metrics = _heldout_patient_metrics(learned, fixed_results)
    common_probe = _common_probe_policy_check(learner, config)
    critic_summary, critic_rows = _heldout_critic_check(learner, config)

    learned_rows = learned["episodes"]
    persistent_rows = [
        row
        for row in learned_rows
        if row["response_branch"] == PatientResponseBranch.PERSISTENT_LOW.value
    ]
    all_common_rows = common_probe["patients"]
    sampling = training["sampling"]
    integrity = critic_summary["branch_integrity"]
    gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "phase0_and_budget_exact": (
            training["episode_count"] == 72
            and training["joint_update_count"] == UPDATES
            and training["sequence_draw_count"] == UPDATES * BATCH_SIZE
        ),
        "balanced_episode_and_window_exposure": (
            sampling["episode_draw_count_span"] <= 1
            and sampling["maximum_within_episode_start_count_span"] <= 1
        ),
        "normalization_frozen_from_all_phase0_rewards": (
            training["frozen_raw_reward_sample_count"] == 3600
            and training["normalization_source"]
            == "all_72_complete_phase0_episodes"
        ),
        "all_updates_finite_and_all_networks_changed": (
            training["all_updates_finite"]
            and training["actor_max_parameter_change"] > 0.0
            and training["critics_max_parameter_change"] > 0.0
            and training["target_critics_max_parameter_change"] > 0.0
        ),
        "heldout_policy_provenance_exact": provenance_exact,
        "heldout_policy_complete_finite_without_limits": (
            learned["summary"]["episode_count"] == 18
            and learned["summary"]["numerical_failure_count"] == 0
            and learned["summary"]["robot_force_limit_count"] == 0
        ),
        "learned_mean_patient_gap_below_shared_fixed": (
            patient_metrics["learned_equal_weight_mean_patient_gap"]
            < patient_metrics["shared_fixed_equal_weight_mean_patient_gap"]
        ),
        "learned_worst_patient_gap_not_above_shared_fixed": (
            patient_metrics["learned_worst_patient_gap"]
            <= patient_metrics["shared_fixed_worst_patient_gap"]
        ),
        "common_probe_sessions_complete_finite_without_limits": all(
            row["complete"]
            and row["finite"]
            and row["robot_force_limit_count"] == 0
            for row in all_common_rows
        ),
        "persistent_patients_never_recover": (
            not any(row["response_triggered"] for row in persistent_rows)
            and not any(
                row["response_triggered"]
                for row in all_common_rows
                if row["response_branch"]
                == PatientResponseBranch.PERSISTENT_LOW.value
            )
        ),
        "critic_branches_complete_finite_without_limits": (
            integrity["branch_count"] == 252
            and integrity["complete_branch_count"] == 252
            and integrity["finite_branch_count"] == 252
            and integrity["numerical_failure_count"] == 0
            and integrity["robot_force_limit_count"] == 0
        ),
        "critic_mean_ordering_positive": (
            critic_summary["mean_rank_correlation"] > 0.0
        ),
        "critic_selection_beats_uniform_random": (
            critic_summary["mean_critic_selected_regret"]
            < critic_summary["mean_uniform_random_expected_regret"]
        ),
    }
    passed = bool(all(gates.values()))
    source_paths = (
        config_path,
        CONTRACT,
        PHASE0_REPORT,
        PHASE0_DATASET,
        PHASE0_STATE,
        REFERENCE_REPORT,
        HISTORICAL_PILOT,
        ROOT / "src" / "v10_candidates" / "balanced_recurrent_replay.py",
        ROOT / "src" / "v10_candidates" / "stage1_sac.py",
        Path(__file__),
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
        "scope": "balanced complete-episode recurrent SAC pilot",
        "contract": str(CONTRACT.resolve()),
        "training": training,
        "heldout_evaluation": {
            "learned": learned,
            "reused_historical_rule": rule,
            "reused_historical_fixed_residuals": fixed_results,
            "policy_provenance_exact": provenance_exact,
            "patient_specific_metrics": patient_metrics,
        },
        "common_probe_policy_check": common_probe,
        "heldout_policy_consistent_critic_summary": critic_summary,
        "heldout_policy_consistent_critic_rows": critic_rows,
        "gates": gates,
        "all_gates_passed": passed,
        "model_retained": passed,
        "next_stage_authorized": passed,
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    if passed:
        torch.save(
            {
                "project": "V10",
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "learner": learner.state_dict(),
            },
            MODEL,
        )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_gates_passed": passed,
                "model_retained": passed,
                "learned_mean_patient_gap": patient_metrics[
                    "learned_equal_weight_mean_patient_gap"
                ],
                "shared_fixed_mean_patient_gap": patient_metrics[
                    "shared_fixed_equal_weight_mean_patient_gap"
                ],
                "learned_worst_patient_gap": patient_metrics[
                    "learned_worst_patient_gap"
                ],
                "shared_fixed_worst_patient_gap": patient_metrics[
                    "shared_fixed_worst_patient_gap"
                ],
                "critic_mean_rank_correlation": critic_summary[
                    "mean_rank_correlation"
                ],
                "critic_mean_selected_regret": critic_summary[
                    "mean_critic_selected_regret"
                ],
                "uniform_random_mean_regret": critic_summary[
                    "mean_uniform_random_expected_regret"
                ],
                "failed_gates": [name for name, value in gates.items() if not value],
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    report = run((ROOT / "configs" / "v10_default.yaml").resolve())
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
