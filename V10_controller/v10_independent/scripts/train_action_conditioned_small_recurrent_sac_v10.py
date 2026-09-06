"""Run the approved action-conditioned small recurrent SAC pilot."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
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

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedScenario,
    action_conditioned_training_scenarios,
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402
from v10_policy.controllers import RuleAANController  # noqa: E402


CONTRACT = (
    ROOT / "docs" / "V10_ACTION_CONDITIONED_SMALL_RECURRENT_SAC_CONTRACT.md"
)
REPORT = ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.json"
MODEL = ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.model.pt"
TRAIN_SEED = 2026080621
TRAIN_SCHEDULER_SEED = 2026080622
EVALUATION_SEED = 2026080623
TRAIN_SCENARIO_NAMESPACE = 2026080624
VALIDATION_SCENARIO_NAMESPACE = 2026080625
TRAIN_EPISODES = 72
WARMUP_EPISODES = 8
UPDATES_PER_EPISODE = 50
BATCH_SIZE = 32
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
TRAINING_GAZE_TRIALS = set(range(48))
VALIDATION_GAZE_TRIALS = set(range(48, 56))
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = tuple(branch.value for branch in PatientResponseBranch)
VALIDATION_PHASES = (np.pi / 4.0, 5.0 * np.pi / 4.0)
VALIDATION_PERIODS = (9.5,)
FIXED_RESIDUAL_GRID = (-0.80, -0.60, -0.40, -0.20, 0.00, 0.50, 1.00)
REWARD_COMPONENT_NAMES = (
    "r_tracking",
    "r_robot_contribution",
    "r_action_smoothness",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _training_scenarios() -> tuple[ActionConditionedScenario, ...]:
    return action_conditioned_training_scenarios(
        seed_namespace=TRAIN_SCENARIO_NAMESPACE
    )


def _validation_scenarios() -> tuple[ActionConditionedScenario, ...]:
    return action_conditioned_training_scenarios(
        phases_rad=VALIDATION_PHASES,
        periods_seconds=VALIDATION_PERIODS,
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
    )


def _maximum_parameter_change(
    before: list[torch.Tensor], module: torch.nn.Module
) -> float:
    return float(
        max(
            (
                torch.max(torch.abs(old - new.detach().cpu())).item()
                for old, new in zip(before, module.parameters(), strict=True)
            ),
            default=0.0,
        )
    )


def _parameter_snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [value.detach().cpu().clone() for value in module.parameters()]


TASK_PAIR_SHARED_FIELDS = (
    "declared_scenario_seed",
    "episode_seed",
    "initial_phase_rad",
    "trajectory_period_seconds",
)
GAZE_PAIR_SHARED_FIELDS = (
    "gaze_source_sequence_index",
    "gaze_source_start_index",
)


def _training_group_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["scenario_group_id"]), int(row["schedule_epoch"]))].append(
            row
        )
    failures = []
    expected_cases = {(ability, branch) for ability in ABILITIES for branch in BRANCHES}
    for (group_id, epoch), selected in sorted(grouped.items()):
        actual_cases = {(row["ability"], row["response_branch"]) for row in selected}
        mismatched_task_fields = [
            field
            for field in TASK_PAIR_SHARED_FIELDS
            if len({row[field] for row in selected}) != 1
        ]
        mismatched_gaze_groups = []
        for branch in BRANCHES:
            branch_rows = [
                row for row in selected if row["response_branch"] == branch
            ]
            branch_mismatch = [
                field
                for field in GAZE_PAIR_SHARED_FIELDS
                if len({row[field] for row in branch_rows}) != 1
            ]
            if branch_mismatch:
                mismatched_gaze_groups.append(
                    {"branch": branch, "fields": branch_mismatch}
                )
        abnormal_rows = [
            row
            for row in selected
            if row["response_branch"]
            in {
                PatientResponseBranch.CHALLENGE_RESPONSIVE.value,
                PatientResponseBranch.PERSISTENT_LOW.value,
            }
        ]
        abnormal_prefix_mismatch = [
            field
            for field in GAZE_PAIR_SHARED_FIELDS
            if len({row[field] for row in abnormal_rows}) != 1
        ]
        if (
            len(selected) != 9
            or actual_cases != expected_cases
            or mismatched_task_fields
            or mismatched_gaze_groups
            or abnormal_prefix_mismatch
        ):
            failures.append(
                {
                    "scenario_group_id": group_id,
                    "schedule_epoch": epoch,
                    "row_count": len(selected),
                    "cases": sorted([list(value) for value in actual_cases]),
                    "mismatched_task_fields": mismatched_task_fields,
                    "mismatched_gaze_groups": mismatched_gaze_groups,
                    "abnormal_prefix_mismatched_fields": abnormal_prefix_mismatch,
                }
            )
    return {
        "group_count": len(grouped),
        "failed_group_count": len(failures),
        "all_nine_case_groups_exact": not failures,
        "failures": failures,
    }


def _row_from_episode(
    reset_info: dict[str, Any],
    info: dict[str, Any],
    *,
    episode_index: int,
    rewards: list[float],
    tracking_errors: list[float],
    robot_forces: list[float],
    patient_forces: list[float],
    commanded_actions: list[float],
    executed_residuals: list[float],
    terminated_values: list[bool],
    truncated_values: list[bool],
    physical_step_count: int,
    robot_force_limit_count: int,
) -> dict[str, Any]:
    numeric = (
        rewards,
        tracking_errors,
        robot_forces,
        patient_forces,
        commanded_actions,
        executed_residuals,
    )
    return {
        "episode_index": episode_index,
        "scenario_id": int(reset_info["training_scenario_id"]),
        "scenario_group_id": int(reset_info["training_scenario_group_id"]),
        "schedule_epoch": int(reset_info["training_schedule_epoch"]),
        "declared_scenario_seed": int(
            reset_info["training_declared_scenario_seed"]
        ),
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
        "trajectory_period_seconds": float(
            reset_info["trajectory_period_seconds"]
        ),
        "decision_count": len(commanded_actions),
        "physical_step_count": physical_step_count,
        "episode_return": float(np.sum(rewards, dtype=np.float64)),
        "mean_tracking_error_m": float(np.mean(tracking_errors)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_force_n": float(np.mean(patient_forces)),
        "mean_commanded_action": float(np.mean(commanded_actions)),
        "commanded_action_min": float(np.min(commanded_actions)),
        "commanded_action_max": float(np.max(commanded_actions)),
        "commanded_boundary_fraction": float(
            np.mean(np.abs(commanded_actions) >= 0.99)
        ),
        "mean_executed_residual": float(np.mean(executed_residuals)),
        "numerical_failure": bool(any(terminated_values)),
        "completed_by_time_limit": bool(
            truncated_values and truncated_values[-1] and not any(terminated_values)
        ),
        "finite": bool(all(np.all(np.isfinite(values)) for values in numeric)),
        "robot_force_limit_count": robot_force_limit_count,
        "response_triggered": bool(info["candidate_response_triggered"]),
        "response_time_seconds": info["candidate_response_time_seconds"],
        "response_failure_reason": info["candidate_response_failure_reason"],
    }


def _collect_training_episode(
    env: Any,
    learner: Stage1SACLearner,
    *,
    episode_index: int,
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
    tracking_errors: list[float] = []
    robot_forces: list[float] = []
    patient_forces: list[float] = []
    executed_residuals: list[float] = []
    robot_force_limit_count = 0
    physical_step_count = 0
    hidden = None
    previous_action = np.zeros(learner.action_dim, dtype=np.float32)
    info = reset_info
    for _ in range(decisions_per_episode(env.cfg)):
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
            [float(info[name]) for name in REWARD_COMPONENT_NAMES]
        )
        terminated_values.append(bool(terminated))
        truncated_values.append(bool(truncated))
        tracking_errors.append(float(info["raw_observation"]["e_current_m"]))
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
    }
    row = _row_from_episode(
        reset_info,
        info,
        episode_index=episode_index,
        rewards=rewards,
        tracking_errors=tracking_errors,
        robot_forces=robot_forces,
        patient_forces=patient_forces,
        commanded_actions=[float(value[0]) for value in commanded_actions],
        executed_residuals=executed_residuals,
        terminated_values=terminated_values,
        truncated_values=truncated_values,
        physical_step_count=physical_step_count,
        robot_force_limit_count=robot_force_limit_count,
    )
    return arrays, row


def _train(config: V10EnvConfig) -> tuple[Stage1SACLearner, dict[str, Any]]:
    scenarios = _training_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=TRAINING_GAZE_TRIALS,
    )
    learner = Stage1SACLearner(
        "recurrent",
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
    )
    replay = EpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=TRAIN_SEED,
    )
    actor_before = _parameter_snapshot(learner.actor)
    critics_before = _parameter_snapshot(learner.critics)
    targets_before = _parameter_snapshot(learner.target_critics)
    alpha_before = float(learner.alpha.detach().cpu().item())
    updates = []
    rows = []
    try:
        for episode_index in range(TRAIN_EPISODES):
            arrays, row = _collect_training_episode(
                env, learner, episode_index=episode_index
            )
            if row["decision_count"] != decisions_per_episode(config):
                raise RuntimeError("training episode did not complete")
            if not row["finite"] or row["numerical_failure"]:
                raise RuntimeError("training episode became non-finite")
            if row["robot_force_limit_count"]:
                raise RuntimeError("training episode used the robot force limit")
            replay.add_episode(
                session_id=f"train-{episode_index}",
                scenario_group_id=f"group-{row['scenario_group_id']}",
                **arrays,
            )
            rows.append(row)
            if replay.episode_count >= WARMUP_EPISODES:
                for _ in range(UPDATES_PER_EPISODE):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    updates.append(result)
                    if not result.all_finite:
                        raise RuntimeError("joint SAC update became non-finite")
    finally:
        env.close()
    return learner, {
        "declared_scenario_count": len(scenarios),
        "coverage_epochs": TRAIN_EPISODES / len(scenarios),
        "episode_count": len(rows),
        "decision_count": int(sum(row["decision_count"] for row in rows)),
        "physical_step_count": int(
            sum(row["physical_step_count"] for row in rows)
        ),
        "replay_episode_count": replay.episode_count,
        "warmup_episodes": WARMUP_EPISODES,
        "updates_per_eligible_episode": UPDATES_PER_EPISODE,
        "joint_update_count": learner.update_count,
        "separate_actor_pretraining_updates": 0,
        "separate_critic_pretraining_updates": 0,
        "actor_max_parameter_change": _maximum_parameter_change(
            actor_before, learner.actor
        ),
        "critics_max_parameter_change": _maximum_parameter_change(
            critics_before, learner.critics
        ),
        "target_critics_max_parameter_change": _maximum_parameter_change(
            targets_before, learner.target_critics
        ),
        "alpha_initial": alpha_before,
        "alpha_final": float(learner.alpha.detach().cpu().item()),
        "all_updates_finite": bool(all(result.all_finite for result in updates)),
        "last_100_mean_critic_loss": float(
            np.mean([result.critic_loss for result in updates[-100:]])
        ),
        "last_100_mean_actor_loss": float(
            np.mean([result.actor_loss for result in updates[-100:]])
        ),
        "numerical_failure_count": int(
            sum(bool(row["numerical_failure"]) for row in rows)
        ),
        "robot_force_limit_count": int(
            sum(int(row["robot_force_limit_count"]) for row in rows)
        ),
        "pairing": _training_group_audit(rows),
        "episodes": rows,
    }


ActionSelector = Callable[[np.ndarray, dict[str, Any]], np.ndarray]


class _LearnedSelector:
    def __init__(self, learner: Stage1SACLearner) -> None:
        self.learner = learner
        self.reset()

    def reset(self) -> None:
        self.hidden = None
        self.previous_action = np.zeros(self.learner.action_dim, dtype=np.float32)

    def __call__(self, observation: np.ndarray, _info: dict[str, Any]) -> np.ndarray:
        action, self.hidden = self.learner.deterministic_action(
            observation, self.previous_action, self.hidden
        )
        self.previous_action = action
        return action


class _RuleSelector:
    def __init__(self, env: Any) -> None:
        self.controller = RuleAANController(env.action_contract)

    def reset(self) -> None:
        self.controller.reset()

    def __call__(self, observation: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return self.controller.predict(observation, info)


def _fixed_selector(env: Any, residual: float) -> ActionSelector:
    action = env.action_contract.residual_to_normalized([residual]).astype(np.float32)
    return lambda _observation, _info: action.copy()


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"episode_count": len(rows)}
    for field in (
        "episode_return",
        "mean_tracking_error_m",
        "mean_robot_force_n",
        "mean_patient_active_force_n",
        "mean_commanded_action",
        "mean_executed_residual",
        "commanded_boundary_fraction",
    ):
        summary[field] = float(np.mean([row[field] for row in rows]))
    summary["commanded_action_min"] = float(
        min(row["commanded_action_min"] for row in rows)
    )
    summary["commanded_action_max"] = float(
        max(row["commanded_action_max"] for row in rows)
    )
    summary["numerical_failure_count"] = int(
        sum(bool(row["numerical_failure"]) for row in rows)
    )
    summary["robot_force_limit_count"] = int(
        sum(int(row["robot_force_limit_count"]) for row in rows)
    )
    summary["response_trigger_count"] = int(
        sum(bool(row["response_triggered"]) for row in rows)
    )
    return summary


def _evaluate(
    config: V10EnvConfig,
    learner: Stage1SACLearner,
    *,
    name: str,
    selector_factory: Callable[[Any], ActionSelector],
) -> dict[str, Any]:
    scenarios = _validation_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=VALIDATION_GAZE_TRIALS,
    )
    selector = selector_factory(env)
    rows = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=EVALUATION_SEED if episode_index == 0 else None
            )
            if hasattr(selector, "reset"):
                selector.reset()  # type: ignore[attr-defined]
            rewards: list[float] = []
            tracking_errors: list[float] = []
            robot_forces: list[float] = []
            patient_forces: list[float] = []
            commanded_actions: list[float] = []
            executed_residuals: list[float] = []
            terminated_values: list[bool] = []
            truncated_values: list[bool] = []
            physical_step_count = 0
            robot_force_limit_count = 0
            info = reset_info
            for _ in range(decisions_per_episode(config)):
                action = np.asarray(selector(observation, info), dtype=np.float32)
                observation, reward, terminated, truncated, info = env.step(action)
                rewards.append(float(reward))
                tracking_errors.append(
                    float(info["raw_observation"]["e_current_m"])
                )
                robot_forces.append(
                    float(np.linalg.norm(info["robot_command_force_n"]))
                )
                patient_forces.append(
                    float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
                )
                commanded_actions.append(float(action[0]))
                executed_residuals.append(float(np.asarray(info["policy_action"])[0]))
                terminated_values.append(bool(terminated))
                truncated_values.append(bool(truncated))
                physical_step_count += int(info["macro_executed_outer_steps"])
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                if terminated or truncated:
                    break
            rows.append(
                _row_from_episode(
                    reset_info,
                    info,
                    episode_index=episode_index,
                    rewards=rewards,
                    tracking_errors=tracking_errors,
                    robot_forces=robot_forces,
                    patient_forces=patient_forces,
                    commanded_actions=commanded_actions,
                    executed_residuals=executed_residuals,
                    terminated_values=terminated_values,
                    truncated_values=truncated_values,
                    physical_step_count=physical_step_count,
                    robot_force_limit_count=robot_force_limit_count,
                )
            )
    finally:
        env.close()
    summary = _aggregate(rows)
    summary["by_ability"] = {
        f"{ability:.2f}": _aggregate(
            [row for row in rows if np.isclose(row["ability"], ability)]
        )
        for ability in ABILITIES
    }
    summary["by_branch"] = {
        branch: _aggregate(
            [row for row in rows if row["response_branch"] == branch]
        )
        for branch in BRANCHES
    }
    return {"name": name, "summary": summary, "episodes": rows}


def _provenance(rows: list[dict[str, Any]]) -> tuple[tuple[Any, ...], ...]:
    fields = (
        "scenario_id",
        "scenario_group_id",
        "schedule_epoch",
        *TASK_PAIR_SHARED_FIELDS,
        *GAZE_PAIR_SHARED_FIELDS,
        "ability",
        "response_branch",
    )
    return tuple(tuple(row[field] for field in fields) for row in rows)


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"pilot report already exists: {REPORT}")
    if MODEL.exists():
        raise FileExistsError(f"pilot model already exists: {MODEL}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, training = _train(config)
    learned = _evaluate(
        config,
        learner,
        name="learned_recurrent_sac",
        selector_factory=lambda _env: _LearnedSelector(learner),
    )
    rule = _evaluate(
        config,
        learner,
        name="rule_aan",
        selector_factory=lambda env: _RuleSelector(env),
    )
    fixed_results = []
    fixed_grid = FIXED_RESIDUAL_GRID
    for residual in fixed_grid:
        fixed_results.append(
            _evaluate(
                config,
                learner,
                name=f"fixed_delta_k_{residual:+.2f}",
                selector_factory=lambda env, value=residual: _fixed_selector(env, value),
            )
        )
    results = [learned, rule, *fixed_results]
    reference_provenance = _provenance(learned["episodes"])
    exact_policy_provenance = all(
        _provenance(result["episodes"]) == reference_provenance
        for result in results[1:]
    )
    best_fixed = max(
        fixed_results, key=lambda result: float(result["summary"]["episode_return"])
    )
    paired_gains = np.asarray(
        [
            left["episode_return"] - right["episode_return"]
            for left, right in zip(
                learned["episodes"], best_fixed["episodes"], strict=True
            )
        ],
        dtype=np.float64,
    )
    learned_rows = learned["episodes"]
    case_means = {
        f"ability_{ability:.2f}__{branch}": float(
            np.mean(
                [
                    row["mean_executed_residual"]
                    for row in learned_rows
                    if np.isclose(row["ability"], ability)
                    and row["response_branch"] == branch
                ]
            )
        )
        for ability in ABILITIES
        for branch in BRANCHES
    }
    ability_means = {
        f"{ability:.2f}": float(
            np.mean(
                [
                    row["mean_executed_residual"]
                    for row in learned_rows
                    if np.isclose(row["ability"], ability)
                ]
            )
        )
        for ability in ABILITIES
    }
    challenge_rows = [
        row
        for row in learned_rows
        if row["response_branch"] == PatientResponseBranch.CHALLENGE_RESPONSIVE.value
    ]
    persistent_rows = [
        row
        for row in learned_rows
        if row["response_branch"] == PatientResponseBranch.PERSISTENT_LOW.value
    ]
    expected_updates = (
        TRAIN_EPISODES - WARMUP_EPISODES + 1
    ) * UPDATES_PER_EPISODE
    all_rows = [row for result in results for row in result["episodes"]]
    learned_summary = learned["summary"]
    gates = {
        "configuration_and_contract_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and learner.observation_dim == 13
            and learner.action_dim == 1
            and fixed_grid == (-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0)
        ),
        "one_complete_training_coverage_epoch": (
            training["declared_scenario_count"] == 72
            and training["coverage_epochs"] == 1.0
            and training["episode_count"] == 72
            and training["decision_count"] == 72 * 50
            and training["physical_step_count"] == 72 * config.max_steps
            and training["pairing"]["all_nine_case_groups_exact"]
        ),
        "joint_update_budget_exact": (
            training["joint_update_count"] == expected_updates == 3250
            and training["separate_actor_pretraining_updates"] == 0
            and training["separate_critic_pretraining_updates"] == 0
        ),
        "actor_critics_targets_and_temperature_changed": (
            training["actor_max_parameter_change"] > 0.0
            and training["critics_max_parameter_change"] > 0.0
            and training["target_critics_max_parameter_change"] > 0.0
            and training["alpha_final"] != training["alpha_initial"]
        ),
        "all_updates_and_sessions_finite": (
            training["all_updates_finite"]
            and all(row["finite"] and row["completed_by_time_limit"] for row in all_rows)
        ),
        "validation_policy_provenance_exact": exact_policy_provenance,
        "zero_numerical_failures": all(
            not row["numerical_failure"] for row in all_rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in all_rows
        ),
        "learned_mean_return_above_best_shared_fixed": (
            float(learned_summary["episode_return"])
            > float(best_fixed["summary"]["episode_return"])
        ),
        "paired_median_nonnegative_and_majority_wins": (
            float(np.median(paired_gains)) >= 0.0
            and float(np.mean(paired_gains > 0.0)) > 0.5
        ),
        "patient_case_action_span_at_least_0p10": (
            max(case_means.values()) - min(case_means.values()) >= 0.10
        ),
        "low_ability_receives_more_assistance_than_high_ability": (
            ability_means["0.20"] > ability_means["0.80"]
        ),
        "learned_boundary_fraction_below_35_percent": (
            float(learned_summary["commanded_boundary_fraction"]) < 0.35
        ),
        "challenge_response_observed": any(
            row["response_triggered"] for row in challenge_rows
        ),
        "persistent_low_has_no_automatic_recovery": not any(
            row["response_triggered"] for row in persistent_rows
        ),
    }
    passed = bool(all(gates.values()))
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "action-conditioned small recurrent SAC pilot",
        "contract": str(CONTRACT.resolve()),
        "algorithm": {
            "actor": "continuous squashed-Gaussian recurrent Actor",
            "critics": "recurrent twin Critics",
            "joint_training": True,
            "decision_interval_seconds": 0.5,
            "episode_seconds": config.episode_seconds,
            "batch_size": BATCH_SIZE,
            "burn_in_steps": BURN_IN_STEPS,
            "unroll_steps": UNROLL_STEPS,
            "macro_discount_gamma": float(config.reward_discount_gamma**25),
        },
        "training": training,
        "evaluation": {
            "scenario_count": len(_validation_scenarios()),
            "controller_count": len(results),
            "physical_step_count": int(
                sum(row["physical_step_count"] for row in all_rows)
            ),
            "policy_provenance_exact": exact_policy_provenance,
            "learned": learned,
            "rule": rule,
            "fixed_residuals": fixed_results,
            "best_shared_fixed_name": best_fixed["name"],
            "best_shared_fixed_mean_return": best_fixed["summary"]["episode_return"],
            "learned_minus_best_fixed_mean_return": float(np.mean(paired_gains)),
            "learned_minus_best_fixed_median_return": float(np.median(paired_gains)),
            "learned_above_best_fixed_episode_fraction": float(
                np.mean(paired_gains > 0.0)
            ),
            "learned_patient_case_mean_residuals": case_means,
            "learned_patient_case_residual_span": float(
                max(case_means.values()) - min(case_means.values())
            ),
            "learned_ability_mean_residuals": ability_means,
            "learned_challenge_response_count": int(
                sum(bool(row["response_triggered"]) for row in challenge_rows)
            ),
            "learned_persistent_response_count": int(
                sum(bool(row["response_triggered"]) for row in persistent_rows)
            ),
        },
        "gates": gates,
        "all_gates_passed": passed,
        "model_retained": passed,
        "decision": (
            "eligible for a separately registered larger experiment"
            if passed
            else "stop; retain no model and do not rerun automatically"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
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
                "learned_mean_return": learned_summary["episode_return"],
                "best_shared_fixed": best_fixed["name"],
                "best_shared_fixed_mean_return": best_fixed["summary"]["episode_return"],
                "paired_mean_gain": float(np.mean(paired_gains)),
                "paired_median_gain": float(np.median(paired_gains)),
                "boundary_fraction": learned_summary["commanded_boundary_fraction"],
                "case_residual_span": max(case_means.values()) - min(case_means.values()),
                "model_retained": passed,
                "failed_gates": [name for name, value in gates.items() if not value],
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
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
