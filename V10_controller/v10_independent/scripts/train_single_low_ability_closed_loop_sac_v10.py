"""Train one recurrent SAC policy on one low-ability virtual patient."""

from __future__ import annotations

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
    action_conditioned_training_scenarios,
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


REPORT = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CLOSED_LOOP_SAC.json"
MODEL = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CLOSED_LOOP_SAC.model.pt"
BRANCH_DATASET = ROOT / "reports" / "E1_DK120_FORMAL_PAIRED_BRANCH_DATASET.npz"
CONFIG = ROOT / "configs" / "v10_default.yaml"

ABILITY = 0.20
BRANCH = PatientResponseBranch.STABLE
TRAIN_EPISODES = 72
RANDOM_WARMUP_EPISODES = 8
UPDATES_PER_EPISODE = 50
BATCH_SIZE = 32
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
TRAIN_SEED = 2026080701
TRAIN_SCHEDULER_SEED = 2026080702
TRAIN_SCENARIO_NAMESPACE = 2026080703
VALIDATION_SEED = 2026080704
VALIDATION_SCENARIO_NAMESPACE = 2026080705
TRAIN_GAZE_SOURCES = set(range(48))
VALIDATION_GAZE_SOURCES = set(range(48, 56))
REWARD_COMPONENTS = (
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


def _training_scenarios():
    return action_conditioned_training_scenarios(
        abilities=(ABILITY,),
        response_branches=(BRANCH,),
        phases_rad=(0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
        periods_seconds=(8.0, 11.0),
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
    )


def _validation_scenarios():
    return action_conditioned_training_scenarios(
        abilities=(ABILITY,),
        response_branches=(BRANCH,),
        phases_rad=(np.pi / 4.0, 5.0 * np.pi / 4.0),
        periods_seconds=(9.5,),
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
    )


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [value.detach().cpu().clone() for value in module.parameters()]


def _maximum_change(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    return float(
        max(
            torch.max(torch.abs(old - new.detach().cpu())).item()
            for old, new in zip(before, module.parameters(), strict=True)
        )
    )


def _collect_episode(
    env: Any,
    learner: Stage1SACLearner,
    *,
    episode_index: int,
    scheduler_seed: int,
    random_rng: np.random.Generator | None = None,
    deterministic: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    observation, reset_info = env.reset(
        seed=scheduler_seed if episode_index == 0 else None
    )
    observations = [np.asarray(observation, dtype=np.float32)]
    commanded_actions = []
    executed_actions = []
    rewards = []
    reward_components = []
    terminated_values = []
    truncated_values = []
    errors = []
    robot_forces = []
    patient_forces = []
    executed_residuals = []
    robot_force_limit_count = 0
    physical_step_count = 0
    hidden = None
    previous_action = np.zeros(learner.action_dim, dtype=np.float32)
    info = reset_info

    for _ in range(decisions_per_episode(env.cfg)):
        if random_rng is not None:
            action = random_rng.uniform(-1.0, 1.0, learner.action_dim).astype(
                np.float32
            )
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
        reward_components.append([float(info[name]) for name in REWARD_COMPONENTS])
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
        "trajectory_period_seconds": float(
            reset_info["trajectory_period_seconds"]
        ),
        "decision_count": len(commanded_actions),
        "physical_step_count": int(physical_step_count),
        "episode_return": float(np.sum(rewards, dtype=np.float64)),
        "mean_tracking_error_m": float(np.mean(errors)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_force_n": float(np.mean(patient_forces)),
        "mean_commanded_action": float(np.mean(commanded_actions)),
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
    }
    return arrays, row


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "episode_count": len(rows),
        "mean_return": float(np.mean([row["episode_return"] for row in rows])),
        "median_return": float(np.median([row["episode_return"] for row in rows])),
        "mean_tracking_error_m": float(
            np.mean([row["mean_tracking_error_m"] for row in rows])
        ),
        "maximum_tracking_error_m": float(
            np.max([row["maximum_tracking_error_m"] for row in rows])
        ),
        "mean_robot_force_n": float(
            np.mean([row["mean_robot_force_n"] for row in rows])
        ),
        "mean_patient_active_force_n": float(
            np.mean([row["mean_patient_active_force_n"] for row in rows])
        ),
        "mean_executed_residual": float(
            np.mean([row["mean_executed_residual"] for row in rows])
        ),
        "commanded_boundary_fraction": float(
            np.mean([row["commanded_boundary_fraction"] for row in rows])
        ),
    }


def _evaluate(
    config: V10EnvConfig,
    learner: Stage1SACLearner,
) -> dict[str, Any]:
    scenarios = _validation_scenarios()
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
                scheduler_seed=VALIDATION_SEED,
                deterministic=True,
            )
            rows.append(row)
    finally:
        env.close()
    return {"summary": _summary(rows), "episodes": rows}


def _provenance(evaluation: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    fields = (
        "scenario_id",
        "scenario_group_id",
        "schedule_epoch",
        "episode_seed",
        "gaze_source_sequence_index",
        "gaze_source_start_index",
        "ability",
        "response_branch",
        "initial_phase_rad",
        "trajectory_period_seconds",
    )
    return tuple(
        tuple(row[field] for field in fields) for row in evaluation["episodes"]
    )


def _heldout_history_selection(
    learner: Stage1SACLearner,
    config: V10EnvConfig,
) -> dict[str, Any]:
    with np.load(BRANCH_DATASET, allow_pickle=False) as payload:
        matches = np.flatnonzero(
            (payload["splits"] == "test")
            & np.isclose(payload["abilities"], ABILITY)
            & (payload["response_branches"] == BRANCH.value)
        )
        if len(matches) != 1:
            raise RuntimeError("expected one held-out low-ability stable history")
        index = int(matches[0])
        observations = np.asarray(payload["history_observations"][index])
        previous_actions = np.asarray(payload["history_previous_actions"][index])
        residual_grid = np.asarray(payload["candidate_residuals"][index])
        measured_returns = np.asarray(payload["discounted_return"][index])

    actor = learner.actor
    observation_tensor = torch.as_tensor(observations).unsqueeze(0)
    previous_tensor = torch.as_tensor(previous_actions).unsqueeze(0)
    with torch.no_grad():
        normalized_actions, _ = actor.deterministic(
            observation_tensor, previous_tensor
        )
    normalized = float(normalized_actions[0, -1, 0].cpu().item())
    contract = ActionContract(config.action_profile)
    residual = float(contract.normalized_to_residual([normalized])[0])
    selected_index = int(np.argmin(np.abs(residual_grid - residual)))
    best_index = int(np.argmax(measured_returns))
    return {
        "scenario_index": index,
        "actor_normalized_action": normalized,
        "actor_residual_action": residual,
        "nearest_measured_residual": float(residual_grid[selected_index]),
        "measured_best_residual": float(residual_grid[best_index]),
        "selected_measured_return": float(measured_returns[selected_index]),
        "best_measured_return": float(measured_returns[best_index]),
        "per_history_regret": float(
            measured_returns[best_index] - measured_returns[selected_index]
        ),
        "exact_best_selection": bool(selected_index == best_index),
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists() or MODEL.exists():
        raise FileExistsError("single-patient training artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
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
    )
    replay = EpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=TRAIN_SEED,
    )
    initial_validation = _evaluate(config, learner)
    initial_history = _heldout_history_selection(learner, config)
    actor_before = _snapshot(learner.actor)
    critics_before = _snapshot(learner.critics)
    targets_before = _snapshot(learner.target_critics)
    alpha_before = float(learner.alpha.detach().cpu().item())
    random_rng = np.random.default_rng(TRAIN_SEED + 1)
    rows = []
    updates = []
    try:
        for episode_index in range(TRAIN_EPISODES):
            arrays, row = _collect_episode(
                env,
                learner,
                episode_index=episode_index,
                scheduler_seed=TRAIN_SCHEDULER_SEED,
                random_rng=(
                    random_rng
                    if episode_index < RANDOM_WARMUP_EPISODES
                    else None
                ),
            )
            if not row["completed"] or not row["finite"]:
                raise RuntimeError("single-patient episode was incomplete or non-finite")
            if row["robot_force_limit_count"]:
                raise RuntimeError("single-patient episode used robot force limiting")
            replay.add_episode(
                session_id=f"low-stable-{episode_index}",
                scenario_group_id="low-ability-stable",
                **arrays,
            )
            rows.append(row)
            if replay.episode_count >= RANDOM_WARMUP_EPISODES:
                for _ in range(UPDATES_PER_EPISODE):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    if not result.all_finite:
                        raise RuntimeError("single-patient SAC update became non-finite")
                    updates.append(result)
    finally:
        env.close()

    trained_validation = _evaluate(config, learner)
    trained_history = _heldout_history_selection(learner, config)
    paired_validation_gains = np.asarray(
        [
            trained["episode_return"] - initial["episode_return"]
            for trained, initial in zip(
                trained_validation["episodes"],
                initial_validation["episodes"],
                strict=True,
            )
        ],
        dtype=np.float64,
    )
    expected_updates = (
        TRAIN_EPISODES - RANDOM_WARMUP_EPISODES + 1
    ) * UPDATES_PER_EPISODE
    primary_gates = {
        "single_patient_training_contract_exact": (
            CONFIGURATION_REVISION == "V10-R20260807-03"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated"
            and len(scenarios) == 8
            and all(
                np.isclose(scenario.ability, ABILITY)
                and scenario.response_branch == BRANCH.value
                for scenario in scenarios
            )
        ),
        "complete_online_interaction_and_joint_updates": (
            len(rows) == TRAIN_EPISODES
            and all(row["completed"] for row in rows)
            and learner.update_count == expected_updates
            and len(updates) == expected_updates
        ),
        "actor_and_same_objective_twin_critics_changed": (
            _maximum_change(actor_before, learner.actor) > 0.0
            and _maximum_change(critics_before, learner.critics) > 0.0
            and _maximum_change(targets_before, learner.target_critics) > 0.0
            and float(learner.alpha.detach().cpu().item()) != alpha_before
        ),
        "all_sessions_and_updates_finite": (
            all(row["finite"] and not row["numerical_failure"] for row in rows)
            and all(result.all_finite for result in updates)
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in rows
        ),
        "paired_same_patient_validation_return_improved": float(
            np.mean(paired_validation_gains)
        )
        > 0.0,
        "heldout_same_patient_history_regret_not_worse": (
            trained_history["per_history_regret"]
            <= initial_history["per_history_regret"]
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
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "single low-ability stable-patient closed-loop recurrent SAC",
        "patient_identity_is_policy_input": False,
        "classification_or_action_labels_used": False,
        "training": {
            "ability": ABILITY,
            "response_branch": BRANCH.value,
            "scenario_count": len(scenarios),
            "episode_count": len(rows),
            "coverage_epochs": TRAIN_EPISODES / len(scenarios),
            "random_warmup_episode_count": RANDOM_WARMUP_EPISODES,
            "joint_update_count": learner.update_count,
            "separate_actor_pretraining_updates": 0,
            "separate_critic_pretraining_updates": 0,
            "early_eight_episode_summary": _summary(rows[:8]),
            "late_eight_episode_summary": _summary(rows[-8:]),
            "episodes": rows,
            "last_100_mean_critic_loss": float(
                np.mean([result.critic_loss for result in updates[-100:]])
            ),
            "last_100_mean_actor_loss": float(
                np.mean([result.actor_loss for result in updates[-100:]])
            ),
            "alpha_initial": alpha_before,
            "alpha_final": float(learner.alpha.detach().cpu().item()),
        },
        "same_patient_heldout_validation": {
            "initial_untrained": initial_validation,
            "trained": trained_validation,
            "exact_paired_provenance": (
                _provenance(initial_validation) == _provenance(trained_validation)
            ),
            "paired_return_gains": paired_validation_gains.tolist(),
            "mean_paired_return_gain": float(np.mean(paired_validation_gains)),
            "median_paired_return_gain": float(np.median(paired_validation_gains)),
        },
        "patient_specific_history_check": {
            "initial_untrained": initial_history,
            "trained": trained_history,
            "regret_change": float(
                trained_history["per_history_regret"]
                - initial_history["per_history_regret"]
            ),
        },
        "primary_gates": primary_gates,
        "all_gates_passed": passed,
        "model_retained": passed,
        "next_step": (
            "add a second patient to shared closed-loop training"
            if passed
            else "stop and diagnose this single-patient learning failure"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                BRANCH_DATASET,
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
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
                "mean_paired_return_gain": float(np.mean(paired_validation_gains)),
                "initial_history_regret": initial_history["per_history_regret"],
                "trained_history_regret": trained_history["per_history_regret"],
                "model_retained": passed,
                "failed_gates": [
                    name for name, value in primary_gates.items() if not value
                ],
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    report = run(CONFIG)
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
