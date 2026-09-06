"""Train the approved small recurrent SAC on complete patient sessions."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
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
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.behavior import BEHAVIOR_PROFILE_NAMES  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decisions_per_episode,
    make_complete_session_env,
)
from v10_policy.controllers import RuleAANController  # noqa: E402
from v10_policy.replay_testbench import ReplayScenario  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_SMALL_RECURRENT_CLOSED_LOOP_SAC_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_SMALL_RECURRENT_CLOSED_LOOP_SAC.json"
MODEL = ROOT / "reports" / "E1_SMALL_RECURRENT_CLOSED_LOOP_SAC.model.pt"
TRAIN_SEED = 2026080611
TRAIN_SCHEDULER_SEED = 2026080612
EVALUATION_SEED = 2026080613
TRAIN_EPISODES = 96
WARMUP_EPISODES = 4
UPDATES_PER_EPISODE = 50
BATCH_SIZE = 32
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
ABILITIES = (0.20, 0.50, 0.80)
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


def _scenario_set(*, validation: bool) -> tuple[ReplayScenario, ...]:
    task_conditions = (
        ((np.pi / 4.0, 9.5),)
        if validation
        else ((0.0, 8.0), (np.pi / 2.0, 11.0))
    )
    group_namespace = 680_200 if validation else 680_100
    namespace = 680_200 if validation else 680_100
    scenarios: list[ReplayScenario] = []
    for task_index, (phase, period) in enumerate(task_conditions):
        for ability in ABILITIES:
            for profile_index, profile in enumerate(BEHAVIOR_PROFILE_NAMES):
                pair_group_id = (
                    group_namespace
                    + task_index * len(BEHAVIOR_PROFILE_NAMES)
                    + profile_index
                )
                scenarios.append(
                    ReplayScenario(
                        scenario_id=len(scenarios),
                        group_id=pair_group_id,
                        seed=(
                            namespace
                            + task_index * 1_000
                            + profile_index
                        ),
                        ability=ability,
                        behavior_profile=profile,
                        low_recruitment_fraction=0.50,
                        initial_phase_rad=float(phase),
                        trajectory_period_seconds=float(period),
                    )
                )
    return tuple(scenarios)


PAIR_SHARED_FIELDS = (
    "declared_scenario_seed",
    "episode_seed",
    "gaze_source_sequence_index",
    "gaze_source_start_index",
    "behavior_profile",
    "initial_phase_rad",
    "trajectory_period_seconds",
)


def _ability_pairing_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["scenario_group_id"]), int(row["schedule_epoch"]))
        groups.setdefault(key, []).append(row)

    failures = []
    for (group_id, epoch), selected in sorted(groups.items()):
        abilities = {float(row["ability"]) for row in selected}
        mismatched_fields = [
            field
            for field in PAIR_SHARED_FIELDS
            if len({row[field] for row in selected}) != 1
        ]
        if len(selected) != len(ABILITIES) or abilities != set(ABILITIES) or mismatched_fields:
            failures.append(
                {
                    "scenario_group_id": group_id,
                    "schedule_epoch": epoch,
                    "row_count": len(selected),
                    "abilities": sorted(abilities),
                    "mismatched_fields": mismatched_fields,
                }
            )
    return {
        "pair_group_count": len(groups),
        "failed_pair_group_count": len(failures),
        "all_ability_pairs_exact": not failures,
        "shared_fields": list(PAIR_SHARED_FIELDS),
        "failures": failures,
    }


def _evaluation_provenance(rows: list[dict[str, Any]]) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            int(row["scenario_id"]),
            int(row["scenario_group_id"]),
            int(row["schedule_epoch"]),
            *(row[field] for field in PAIR_SHARED_FIELDS),
        )
        for row in rows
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


def _collect_episode(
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
    executed_residuals: list[float] = []
    robot_force_limits = 0
    hidden = None
    previous_action = np.zeros(learner.action_dim, dtype=np.float32)
    info = reset_info

    for _ in range(decisions_per_episode(env.cfg)):
        action, hidden = learner.stochastic_action(
            observation,
            previous_action,
            hidden,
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
        executed_residuals.append(float(np.asarray(info["policy_action"])[0]))
        robot_force_limits += int(bool(info["robot_force_limited"]))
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
    row = {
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
        "behavior_profile": str(reset_info["episode_behavior_profile"]),
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "trajectory_period_seconds": float(
            reset_info["trajectory_period_seconds"]
        ),
        "decision_count": len(commanded_actions),
        "episode_return": float(np.sum(rewards)),
        "mean_tracking_error_m": float(np.mean(tracking_errors)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_executed_residual": float(np.mean(executed_residuals)),
        "commanded_boundary_fraction": float(
            np.mean(np.abs(np.asarray(commanded_actions)) >= 0.99)
        ),
        "numerical_failure": bool(np.any(terminated_values)),
        "robot_force_limit_count": robot_force_limits,
    }
    return arrays, row


def _train(config: V10EnvConfig) -> tuple[Stage1SACLearner, dict[str, Any]]:
    scenarios = _scenario_set(validation=False)
    env = make_complete_session_env(
        config,
        scheduler_seed=TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48)),
    )
    observation_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.shape[0])
    learner = Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
    )
    replay = EpisodeSequenceReplay(
        observation_dim,
        action_dim,
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=TRAIN_SEED,
    )
    actor_before = [value.detach().cpu().clone() for value in learner.actor.parameters()]
    first_before = [
        value.detach().cpu().clone() for value in learner.critics.first.parameters()
    ]
    second_before = [
        value.detach().cpu().clone() for value in learner.critics.second.parameters()
    ]
    updates = []
    episode_rows = []
    try:
        for episode_index in range(TRAIN_EPISODES):
            arrays, row = _collect_episode(
                env,
                learner,
                episode_index=episode_index,
            )
            if row["decision_count"] != decisions_per_episode(config):
                raise RuntimeError("training episode did not complete all decisions")
            replay.add_episode(
                session_id=f"train-{episode_index}",
                scenario_group_id=(
                    f"group-{row['scenario_group_id']}-scenario-{row['scenario_id']}"
                ),
                **arrays,
            )
            episode_rows.append(row)
            if replay.episode_count >= WARMUP_EPISODES:
                for _ in range(UPDATES_PER_EPISODE):
                    update = learner.update(replay.sample(BATCH_SIZE))
                    updates.append(update)
                    if not update.all_finite:
                        raise RuntimeError("recurrent SAC update became non-finite")
    finally:
        env.close()

    return learner, {
        "scenario_count": len(scenarios),
        "coverage_epochs": TRAIN_EPISODES / len(scenarios),
        "episode_count": len(episode_rows),
        "decision_count": int(sum(row["decision_count"] for row in episode_rows)),
        "replay_episode_count": replay.episode_count,
        "warmup_episodes": WARMUP_EPISODES,
        "joint_update_count": learner.update_count,
        "separate_actor_pretraining_updates": 0,
        "separate_critic_pretraining_updates": 0,
        "actor_max_parameter_change": _maximum_parameter_change(
            actor_before, learner.actor
        ),
        "first_critic_max_parameter_change": _maximum_parameter_change(
            first_before, learner.critics.first
        ),
        "second_critic_max_parameter_change": _maximum_parameter_change(
            second_before, learner.critics.second
        ),
        "all_updates_finite": all(update.all_finite for update in updates),
        "final_alpha": updates[-1].alpha,
        "last_100_mean_critic_loss": float(
            np.mean([update.critic_loss for update in updates[-100:]])
        ),
        "last_100_mean_actor_loss": float(
            np.mean([update.actor_loss for update in updates[-100:]])
        ),
        "numerical_failure_count": int(
            sum(bool(row["numerical_failure"]) for row in episode_rows)
        ),
        "robot_force_limit_count": int(
            sum(int(row["robot_force_limit_count"]) for row in episode_rows)
        ),
        "ability_pairing": _ability_pairing_audit(episode_rows),
        "episodes": episode_rows,
    }


ActionSelector = Callable[[np.ndarray, dict[str, Any]], np.ndarray]


def _evaluate(
    config: V10EnvConfig,
    *,
    name: str,
    selector_factory: Callable[[Any], ActionSelector],
) -> dict[str, Any]:
    scenarios = _scenario_set(validation=True)
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48, 56)),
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
            episode_return = 0.0
            tracking_errors = []
            robot_forces = []
            patient_forces = []
            executed_residuals = []
            commanded = []
            numerical_failure = False
            robot_force_limits = 0
            info = reset_info
            for _ in range(decisions_per_episode(config)):
                action = np.asarray(selector(observation, info), dtype=np.float32)
                next_observation, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                tracking_errors.append(
                    float(info["raw_observation"]["e_current_m"])
                )
                robot_forces.append(
                    float(np.linalg.norm(info["robot_command_force_n"]))
                )
                patient_forces.append(
                    float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
                )
                executed_residuals.append(float(np.asarray(info["policy_action"])[0]))
                commanded.append(float(action[0]))
                numerical_failure |= bool(terminated)
                robot_force_limits += int(bool(info["robot_force_limited"]))
                observation = next_observation
                if terminated or truncated:
                    break
            rows.append(
                {
                    "episode_index": episode_index,
                    "scenario_id": int(reset_info["training_scenario_id"]),
                    "scenario_group_id": int(
                        reset_info["training_scenario_group_id"]
                    ),
                    "schedule_epoch": int(
                        reset_info["training_schedule_epoch"]
                    ),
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
                    "behavior_profile": str(
                        reset_info["episode_behavior_profile"]
                    ),
                    "initial_phase_rad": float(reset_info["initial_phase_rad"]),
                    "trajectory_period_seconds": float(
                        reset_info["trajectory_period_seconds"]
                    ),
                    "episode_return": episode_return,
                    "mean_tracking_error_m": float(np.mean(tracking_errors)),
                    "mean_robot_force_n": float(np.mean(robot_forces)),
                    "mean_patient_active_force_n": float(np.mean(patient_forces)),
                    "mean_executed_residual": float(np.mean(executed_residuals)),
                    "commanded_action_min": float(np.min(commanded)),
                    "commanded_action_max": float(np.max(commanded)),
                    "commanded_boundary_fraction": float(
                        np.mean(np.abs(commanded) >= 0.99)
                    ),
                    "decision_count": len(commanded),
                    "numerical_failure": numerical_failure,
                    "robot_force_limit_count": robot_force_limits,
                }
            )
    finally:
        env.close()

    def aggregate(selected: list[dict[str, Any]]) -> dict[str, float | int]:
        return {
            "episode_count": len(selected),
            "mean_return": float(np.mean([row["episode_return"] for row in selected])),
            "mean_tracking_error_m": float(
                np.mean([row["mean_tracking_error_m"] for row in selected])
            ),
            "mean_robot_force_n": float(
                np.mean([row["mean_robot_force_n"] for row in selected])
            ),
            "mean_patient_active_force_n": float(
                np.mean([row["mean_patient_active_force_n"] for row in selected])
            ),
            "mean_executed_residual": float(
                np.mean([row["mean_executed_residual"] for row in selected])
            ),
            "commanded_boundary_fraction": float(
                np.mean([row["commanded_boundary_fraction"] for row in selected])
            ),
        }

    summary = aggregate(rows)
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
    summary["by_ability"] = {
        f"{ability:.2f}": aggregate(
            [row for row in rows if np.isclose(row["ability"], ability)]
        )
        for ability in ABILITIES
    }
    summary["by_behavior"] = {
        profile: aggregate(
            [row for row in rows if row["behavior_profile"] == profile]
        )
        for profile in BEHAVIOR_PROFILE_NAMES
    }
    return {
        "name": name,
        "summary": summary,
        "ability_pairing": _ability_pairing_audit(rows),
        "episodes": rows,
    }


class _LearnedSelector:
    def __init__(self, learner: Stage1SACLearner) -> None:
        self.learner = learner
        self.reset()

    def reset(self) -> None:
        self.hidden = None
        self.previous_action = np.zeros(self.learner.action_dim, dtype=np.float32)

    def __call__(self, observation: np.ndarray, _info: dict[str, Any]) -> np.ndarray:
        action, self.hidden = self.learner.deterministic_action(
            observation,
            self.previous_action,
            self.hidden,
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


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"small recurrent SAC report already exists: {REPORT}")
    if MODEL.exists():
        raise FileExistsError(f"small recurrent SAC model already exists: {MODEL}")
    torch.set_num_threads(1)
    config = V10EnvConfig.from_yaml(config_path)
    learner, training = _train(config)
    learned = _evaluate(
        config,
        name="learned_recurrent_sac",
        selector_factory=lambda _env: _LearnedSelector(learner),
    )
    rule = _evaluate(
        config,
        name="rule_aan",
        selector_factory=lambda env: _RuleSelector(env),
    )
    fixed_results = []
    for residual in learner_action_grid(config):
        fixed_results.append(
            _evaluate(
                config,
                name=f"fixed_delta_k_{residual:+.2f}",
                selector_factory=lambda env, value=residual: _fixed_selector(
                    env, value
                ),
            )
        )
    best_fixed = max(
        fixed_results,
        key=lambda result: float(result["summary"]["mean_return"]),
    )
    evaluation_results = [learned, rule, *fixed_results]
    reference_provenance = _evaluation_provenance(learned["episodes"])
    evaluation_provenance_exact = all(
        _evaluation_provenance(result["episodes"]) == reference_provenance
        for result in evaluation_results[1:]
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
    learned_summary = learned["summary"]
    gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "active_observation_dimension_is_13": (
            len(config.observation_profile) > 0
            and learner.observation_dim == 13
        ),
        "complete_training_coverage": (
            training["scenario_count"] == 24
            and training["coverage_epochs"] == 4.0
            and training["episode_count"] == TRAIN_EPISODES
            and training["decision_count"] == TRAIN_EPISODES * 50
        ),
        "training_ability_pairs_exact": bool(
            training["ability_pairing"]["all_ability_pairs_exact"]
        ),
        "validation_ability_pairs_exact": all(
            bool(result["ability_pairing"]["all_ability_pairs_exact"])
            for result in evaluation_results
        ),
        "evaluation_policy_provenance_exact": evaluation_provenance_exact,
        "joint_updates_only": (
            training["joint_update_count"]
            == (TRAIN_EPISODES - WARMUP_EPISODES + 1) * UPDATES_PER_EPISODE
            and training["separate_actor_pretraining_updates"] == 0
            and training["separate_critic_pretraining_updates"] == 0
        ),
        "actor_and_both_critics_changed": (
            training["actor_max_parameter_change"] > 0.0
            and training["first_critic_max_parameter_change"] > 0.0
            and training["second_critic_max_parameter_change"] > 0.0
        ),
        "all_updates_finite": bool(training["all_updates_finite"]),
        "no_numerical_failure": (
            training["numerical_failure_count"] == 0
            and learned_summary["numerical_failure_count"] == 0
        ),
        "no_robot_force_limit": (
            training["robot_force_limit_count"] == 0
            and learned_summary["robot_force_limit_count"] == 0
        ),
        "learned_action_not_constant": (
            float(learned_summary["commanded_action_max"])
            > float(learned_summary["commanded_action_min"])
        ),
        "learned_action_not_entirely_boundary": (
            float(learned_summary["commanded_boundary_fraction"]) < 1.0
        ),
        "learned_return_above_best_shared_fixed": (
            float(learned_summary["mean_return"])
            > float(best_fixed["summary"]["mean_return"])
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
        "scope": "small recurrent SAC on complete closed-loop patient sessions",
        "contract": str(CONTRACT.resolve()),
        "algorithm": {
            "actor": "continuous squashed-Gaussian recurrent Actor",
            "critics": "recurrent twin Critics",
            "decision_interval_seconds": 0.5,
            "episode_seconds": config.episode_seconds,
            "burn_in_steps": BURN_IN_STEPS,
            "unroll_steps": UNROLL_STEPS,
            "batch_size": BATCH_SIZE,
            "separate_actor_pretraining": False,
            "separate_critic_pretraining": False,
        },
        "training": training,
        "evaluation": {
            "scenario_count": len(_scenario_set(validation=True)),
            "policy_provenance_exact": evaluation_provenance_exact,
            "learned": learned,
            "rule": rule,
            "fixed_residuals": fixed_results,
            "best_shared_fixed_name": best_fixed["name"],
            "best_shared_fixed_mean_return": best_fixed["summary"]["mean_return"],
            "learned_minus_best_fixed_mean_return": float(np.mean(paired_gains)),
            "learned_minus_best_fixed_median_return": float(np.median(paired_gains)),
            "learned_above_best_fixed_episode_fraction": float(
                np.mean(paired_gains > 0.0)
            ),
        },
        "gates": gates,
        "all_gates_passed": passed,
        "model_retained": passed,
        "decision": (
            "eligible for a separately approved larger recurrent closed-loop run"
            if passed
            else "stop; diagnose this small complete-session result without enlarging training"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                Path(__file__),
            )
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
                "gates": gates,
                "learned_mean_return": learned_summary["mean_return"],
                "best_shared_fixed": best_fixed["name"],
                "best_shared_fixed_mean_return": best_fixed["summary"][
                    "mean_return"
                ],
                "learned_boundary_fraction": learned_summary[
                    "commanded_boundary_fraction"
                ],
                "model_retained": passed,
            },
            indent=2,
        )
    )
    return report


def learner_action_grid(config: V10EnvConfig) -> tuple[float, ...]:
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SEED,
        scenarios=_scenario_set(validation=True),
        allowed_gaze_trials=set(range(48, 56)),
    )
    try:
        return tuple(float(value) for value in env.action_contract.calibration_residual_grid)
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    args = parser.parse_args()
    report = run(args.config.resolve())
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
