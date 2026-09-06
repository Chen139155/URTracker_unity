"""Balanced closed-loop SAC training for ability-axis generalization."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import argparse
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
    action_conditioned_training_scenarios,
    make_action_conditioned_complete_session_env,
)
from v10_candidates.balanced_recurrent_replay import (  # noqa: E402
    FactorBalancedEpisodeReplay,
)
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
REPORT = ROOT / "reports" / "E1_DK120_BALANCED_ABILITY_GENERALIZATION_SAC.json"
FINAL_MODEL = ROOT / "reports" / "E1_DK120_BALANCED_ABILITY_GENERALIZATION_SAC.model.pt"
CHECKPOINT_PATTERN = "E1_DK120_BALANCED_ABILITY_GENERALIZATION_SAC.epoch{epoch}.pt"

TRAIN_ABILITIES = (0.20, 0.80)
TEST_ABILITIES = (0.50,)
BRANCHES = tuple(PatientResponseBranch)
TRAIN_PHASES = (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0)
TRAIN_PERIODS = (8.0, 11.0)
VALIDATION_PHASES = (np.pi / 4.0, 5.0 * np.pi / 4.0)
TEST_PHASES = (3.0 * np.pi / 4.0, 7.0 * np.pi / 4.0)
EVALUATION_PERIODS = (9.5,)
INITIAL_TRACKING_ERROR_M = 0.030
TRAIN_EPOCHS = 3
TRAIN_EPISODES_PER_FACTOR = 24
RANDOM_WARMUP_EPOCHS = 1
UPDATES_PER_EPISODE = 50
UPDATES_PER_EPOCH = 48 * UPDATES_PER_EPISODE
PER_FACTOR_BATCH_SIZE = 6
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
TRAIN_SEED = 2026080711
SCHEDULER_SEED = 2026080712
TRAIN_SCENARIO_NAMESPACE = 2026080713
VALIDATION_SEED = 2026080714
VALIDATION_SCENARIO_NAMESPACE = 2026080715
TEST_SEED = 2026080716
TEST_SCENARIO_NAMESPACE = 2026080717
TRAIN_GAZE_SOURCES = set(range(48))
VALIDATION_GAZE_SOURCES = set(range(48, 56))
TEST_GAZE_SOURCES = set(range(56, 64))
REWARD_COMPONENTS = (
    "r_tracking",
    "r_robot_contribution",
    "r_action_smoothness",
)


def factor_key(ability: float, branch: str | PatientResponseBranch) -> str:
    return f"ability={float(ability):.2f}__behavior={PatientResponseBranch(branch).value}"


TRAIN_FACTOR_KEYS = tuple(
    factor_key(ability, branch)
    for branch in BRANCHES
    for ability in TRAIN_ABILITIES
)
TEST_FACTOR_KEYS = tuple(
    factor_key(ability, branch)
    for branch in BRANCHES
    for ability in TEST_ABILITIES
)


def training_scenarios():
    return action_conditioned_training_scenarios(
        abilities=TRAIN_ABILITIES,
        response_branches=BRANCHES,
        phases_rad=TRAIN_PHASES,
        periods_seconds=TRAIN_PERIODS,
        initial_tracking_error_m=INITIAL_TRACKING_ERROR_M,
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
    )


def validation_scenarios():
    return action_conditioned_training_scenarios(
        abilities=TRAIN_ABILITIES,
        response_branches=BRANCHES,
        phases_rad=VALIDATION_PHASES,
        periods_seconds=EVALUATION_PERIODS,
        initial_tracking_error_m=INITIAL_TRACKING_ERROR_M,
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
    )


def test_scenarios():
    return action_conditioned_training_scenarios(
        abilities=TEST_ABILITIES,
        response_branches=BRANCHES,
        phases_rad=TEST_PHASES,
        periods_seconds=EVALUATION_PERIODS,
        initial_tracking_error_m=INITIAL_TRACKING_ERROR_M,
        seed_namespace=TEST_SCENARIO_NAMESPACE,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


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
    initial_target = np.asarray(env.unwrapped._trajectory(0.0)[0], dtype=np.float64)
    initial_endpoint = np.asarray(
        env.unwrapped.arm.endpoint_position(), dtype=np.float64
    )
    initial_error = float(np.linalg.norm(initial_target - initial_endpoint))
    observations = [np.asarray(observation, dtype=np.float32)]
    commanded_actions: list[np.ndarray] = []
    executed_actions: list[np.ndarray] = []
    rewards: list[float] = []
    reward_components: list[list[float]] = []
    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    errors: list[float] = []
    robot_forces: list[float] = []
    executed_residuals: list[float] = []
    robot_force_limit_count = 0
    physical_step_count = 0
    hidden = None
    previous_action = np.zeros(learner.action_dim, dtype=np.float32)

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
        reward_components.append(
            [float(info[name]) for name in REWARD_COMPONENTS]
        )
        terminated_values.append(bool(terminated))
        truncated_values.append(bool(truncated))
        errors.append(float(info["raw_observation"]["e_current_m"]))
        robot_forces.append(
            float(np.linalg.norm(info["robot_command_force_n"]))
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
    error_array = np.asarray(errors, dtype=np.float64)
    in_tolerance = error_array <= 0.020
    first_entry = np.flatnonzero(in_tolerance)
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
        "factor_key": factor_key(
            reset_info["episode_initial_ability"],
            reset_info["training_response_branch"],
        ),
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "trajectory_period_seconds": float(
            reset_info["trajectory_period_seconds"]
        ),
        "initial_tracking_error_m": initial_error,
        "decision_count": len(commanded_actions),
        "physical_step_count": int(physical_step_count),
        "episode_return": float(np.sum(rewards, dtype=np.float64)),
        "reward_component_sums": {
            name: float(np.sum(arrays["reward_components"][:, index]))
            for index, name in enumerate(REWARD_COMPONENTS)
        },
        "mean_tracking_error_m": float(np.mean(error_array)),
        "maximum_tracking_error_m": float(np.max(error_array)),
        "final_five_second_mean_error_m": float(np.mean(error_array[-10:])),
        "time_in_tolerance_fraction": float(np.mean(in_tolerance)),
        "time_to_first_tolerance_seconds": (
            None if not len(first_entry) else float((first_entry[0] + 1) * 0.5)
        ),
        "mean_robot_force_n": float(np.mean(robot_forces)),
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
        "finite": bool(
            all(
                np.all(np.isfinite(values))
                for values in (
                    arrays["observations"],
                    arrays["commanded_actions"],
                    arrays["executed_actions"],
                    arrays["rewards"],
                    arrays["reward_components"],
                    error_array,
                )
            )
        ),
        "numerical_failure": bool(any(terminated_values)),
        "robot_force_limit_count": int(robot_force_limit_count),
    }
    return arrays, row


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "episode_count": len(rows),
        "mean_return": float(np.mean([row["episode_return"] for row in rows])),
        "mean_tracking_error_m": float(
            np.mean([row["mean_tracking_error_m"] for row in rows])
        ),
        "maximum_tracking_error_m": float(
            np.max([row["maximum_tracking_error_m"] for row in rows])
        ),
        "final_five_second_mean_error_m": float(
            np.mean([row["final_five_second_mean_error_m"] for row in rows])
        ),
        "time_in_tolerance_fraction": float(
            np.mean([row["time_in_tolerance_fraction"] for row in rows])
        ),
        "mean_robot_force_n": float(
            np.mean([row["mean_robot_force_n"] for row in rows])
        ),
        "mean_executed_residual": float(
            np.mean([row["mean_executed_residual"] for row in rows])
        ),
    }


def _by_factor(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        key: _aggregate([row for row in rows if row["factor_key"] == key])
        for key in sorted({row["factor_key"] for row in rows})
    }


def _evaluate(
    config: V10EnvConfig,
    learner: Stage1SACLearner,
    *,
    scenarios: tuple,
    scheduler_seed: int,
    gaze_sources: set[int],
) -> dict[str, Any]:
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=scenarios,
        allowed_gaze_trials=gaze_sources,
    )
    rows = []
    try:
        for episode_index in range(len(scenarios)):
            _, row = _collect_episode(
                env,
                learner,
                episode_index=episode_index,
                scheduler_seed=scheduler_seed,
                deterministic=True,
            )
            rows.append(row)
    finally:
        env.close()
    return {"summary": _aggregate(rows), "by_factor": _by_factor(rows), "episodes": rows}


def _paired_factor_gains(
    initial: dict[str, Any], trained: dict[str, Any]
) -> dict[str, float]:
    return {
        key: float(
            trained["by_factor"][key]["mean_return"]
            - initial["by_factor"][key]["mean_return"]
        )
        for key in initial["by_factor"]
    }


def _checkpoint(
    path: Path,
    learner: Stage1SACLearner,
    *,
    epoch: int,
    replay_audit: dict[str, Any],
) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "action_contract": ACTION_CONTRACT_VERSION,
            "epoch": int(epoch),
            "macro_discount_gamma": learner.macro_gamma,
            "learner": learner.state_dict(),
            "actor_optimizer": learner.actor_optimizer.state_dict(),
            "critic_optimizer": learner.critic_optimizer.state_dict(),
            "alpha_optimizer": learner.alpha_optimizer.state_dict(),
            "replay_audit": replay_audit,
        },
        path,
    )


def run(config_path: Path = CONFIG) -> dict[str, Any]:
    checkpoint_paths = [
        ROOT / "reports" / CHECKPOINT_PATTERN.format(epoch=epoch)
        for epoch in range(1, TRAIN_EPOCHS + 1)
    ]
    existing = [path for path in (REPORT, FINAL_MODEL, *checkpoint_paths) if path.exists()]
    if existing:
        raise FileExistsError(f"ability-generalization artifact already exists: {existing}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    train_scenarios = training_scenarios()
    validation = validation_scenarios()
    test = test_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=SCHEDULER_SEED,
        scenarios=train_scenarios,
        allowed_gaze_trials=TRAIN_GAZE_SOURCES,
    )
    learner = Stage1SACLearner(
        "recurrent",
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
    )
    replay = FactorBalancedEpisodeReplay(
        TRAIN_FACTOR_KEYS,
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=TRAIN_SEED,
    )
    initial_validation = _evaluate(
        config,
        learner,
        scenarios=validation,
        scheduler_seed=VALIDATION_SEED,
        gaze_sources=VALIDATION_GAZE_SOURCES,
    )
    initial_test = _evaluate(
        config,
        learner,
        scenarios=test,
        scheduler_seed=TEST_SEED,
        gaze_sources=TEST_GAZE_SOURCES,
    )
    random_rng = np.random.default_rng(TRAIN_SEED + 1)
    rows: list[dict[str, Any]] = []
    update_summaries: list[dict[str, Any]] = []
    try:
        for epoch in range(TRAIN_EPOCHS):
            epoch_rows = []
            for _ in range(len(train_scenarios)):
                episode_index = len(rows)
                arrays, row = _collect_episode(
                    env,
                    learner,
                    episode_index=episode_index,
                    scheduler_seed=SCHEDULER_SEED,
                    random_rng=(
                        random_rng if epoch < RANDOM_WARMUP_EPOCHS else None
                    ),
                )
                if not row["completed"] or not row["finite"]:
                    raise RuntimeError("training episode was incomplete or non-finite")
                replay.add_episode(
                    row["factor_key"],
                    session_id=f"train-{episode_index}",
                    scenario_group_id=row["factor_key"],
                    **arrays,
                )
                rows.append(row)
                epoch_rows.append(row)
            expected_per_factor = (epoch + 1) * 8
            if set(Counter(row["factor_key"] for row in rows).values()) != {
                expected_per_factor
            }:
                raise RuntimeError("episode collection lost factor balance")
            epoch_updates = []
            for _ in range(UPDATES_PER_EPOCH):
                result = learner.update(replay.sample(PER_FACTOR_BATCH_SIZE))
                if not result.all_finite:
                    raise RuntimeError("balanced SAC update became non-finite")
                epoch_updates.append(result)
            update_summaries.append(
                {
                    "epoch": epoch + 1,
                    "training": _aggregate(epoch_rows),
                    "update_count": len(epoch_updates),
                    "mean_critic_loss": float(
                        np.mean([value.critic_loss for value in epoch_updates])
                    ),
                    "mean_actor_loss": float(
                        np.mean([value.actor_loss for value in epoch_updates])
                    ),
                    "alpha_final": float(epoch_updates[-1].alpha),
                }
            )
            _checkpoint(
                checkpoint_paths[epoch],
                learner,
                epoch=epoch + 1,
                replay_audit=replay.audit(),
            )
    finally:
        env.close()

    trained_validation = _evaluate(
        config,
        learner,
        scenarios=validation,
        scheduler_seed=VALIDATION_SEED,
        gaze_sources=VALIDATION_GAZE_SOURCES,
    )
    trained_test = _evaluate(
        config,
        learner,
        scenarios=test,
        scheduler_seed=TEST_SEED,
        gaze_sources=TEST_GAZE_SOURCES,
    )
    validation_gains = _paired_factor_gains(
        initial_validation, trained_validation
    )
    test_gains = _paired_factor_gains(initial_test, trained_test)
    replay_audit = replay.audit()
    training_counts = Counter(row["factor_key"] for row in rows)
    primary_gates = {
        "approved_training_contract_exact": (
            CONFIGURATION_REVISION == "V10-R20260807-04"
            and len(train_scenarios) == 48
            and len(validation) == 12
            and len(test) == 6
            and set(TRAIN_ABILITIES).isdisjoint(TEST_ABILITIES)
            and np.isclose(
                learner.macro_gamma,
                config.reward_discount_gamma_per_decision,
                rtol=0.0,
                atol=1e-12,
            )
        ),
        "training_patient_episode_counts_equal": (
            len(rows) == 144
            and set(training_counts) == set(TRAIN_FACTOR_KEYS)
            and set(training_counts.values()) == {TRAIN_EPISODES_PER_FACTOR}
            and replay_audit["episode_count_span"] == 0
        ),
        "replay_patient_sequence_weights_equal": (
            replay_audit["sequence_draw_count_span"] == 0
        ),
        "all_complete_sessions_and_updates_finite": (
            all(row["completed"] and row["finite"] for row in rows)
            and learner.update_count == TRAIN_EPOCHS * UPDATES_PER_EPOCH
        ),
        "all_training_patients_improve_complete_session_return": all(
            gain > 0.0 for gain in validation_gains.values()
        ),
        "all_training_patients_finish_within_twenty_mm": all(
            summary["final_five_second_mean_error_m"] <= 0.020
            for summary in trained_validation["by_factor"].values()
        ),
    }
    assert_patient_specific_primary_gates(primary_gates)
    primary_passed = bool(all(primary_gates.values()))
    ability_generalization = {
        "all_unseen_middle_ability_patients_improve_return": all(
            gain > 0.0 for gain in test_gains.values()
        ),
        "all_unseen_middle_ability_patients_finish_within_twenty_mm": all(
            summary["final_five_second_mean_error_m"] <= 0.020
            for summary in trained_test["by_factor"].values()
        ),
    }
    _checkpoint(
        FINAL_MODEL,
        learner,
        epoch=TRAIN_EPOCHS,
        replay_audit=replay_audit,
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
        "scope": "balanced six-patient ability-axis recurrent SAC",
        "patient_identity_is_policy_input": False,
        "classification_or_action_labels_used": False,
        "contract": {
            "train_abilities": list(TRAIN_ABILITIES),
            "test_abilities": list(TEST_ABILITIES),
            "response_branches": [branch.value for branch in BRANCHES],
            "initial_tracking_error_m": INITIAL_TRACKING_ERROR_M,
            "initial_error_direction": "behind target motion",
            "episode_seconds": config.episode_seconds,
            "decision_seconds": 0.5,
            "macro_discount_gamma": learner.macro_gamma,
            "train_gaze_sources": sorted(TRAIN_GAZE_SOURCES),
            "validation_gaze_sources": sorted(VALIDATION_GAZE_SOURCES),
            "test_gaze_sources": sorted(TEST_GAZE_SOURCES),
            "train_episode_count": len(rows),
            "episodes_per_train_factor": TRAIN_EPISODES_PER_FACTOR,
            "random_warmup_episode_count": len(train_scenarios),
            "joint_update_count": learner.update_count,
            "batch_size": len(TRAIN_FACTOR_KEYS) * PER_FACTOR_BATCH_SIZE,
            "per_factor_batch_size": PER_FACTOR_BATCH_SIZE,
        },
        "training": {
            "by_factor": _by_factor(rows),
            "episode_counts": dict(training_counts),
            "replay_audit": replay_audit,
            "epoch_summaries": update_summaries,
            "robot_force_limit_count": int(
                sum(row["robot_force_limit_count"] for row in rows)
            ),
            "episodes": rows,
        },
        "included_patient_validation": {
            "initial": initial_validation,
            "trained": trained_validation,
            "paired_return_gain_by_factor": validation_gains,
        },
        "unseen_middle_ability_test": {
            "initial": initial_test,
            "trained": trained_test,
            "paired_return_gain_by_factor": test_gains,
            "evidence": ability_generalization,
            "all_evidence_passed": bool(all(ability_generalization.values())),
        },
        "primary_gates": primary_gates,
        "all_primary_gates_passed": primary_passed,
        "model_saved": True,
        "model_qualified_for_next_stage": primary_passed,
        "next_step": (
            "stop and report ability-generalization result; do not auto-expand"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                ROOT / "src" / "v10_env" / "reward.py",
                ROOT / "src" / "v10_env" / "macro_action.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "balanced_recurrent_replay.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=True,
            indent=2,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


def _load_learner_from_checkpoint(
    config: V10EnvConfig,
    checkpoint: dict[str, Any],
) -> Stage1SACLearner:
    scenarios = validation_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=VALIDATION_GAZE_SOURCES,
    )
    try:
        learner = Stage1SACLearner(
            "recurrent",
            int(env.observation_space.shape[0]),
            int(env.action_space.shape[0]),
            seed=TRAIN_SEED,
            macro_gamma=env.macro_discount_gamma,
        )
    finally:
        env.close()
    state = checkpoint["learner"]
    learner.actor.load_state_dict(state["actor"])
    learner.critics.load_state_dict(state["critics"])
    learner.target_critics.load_state_dict(state["target_critics"])
    learner.log_alpha.data.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    return learner


def recover_report(config_path: Path = CONFIG) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"ability-generalization report already exists: {REPORT}")
    if not FINAL_MODEL.exists():
        raise FileNotFoundError("completed ability-generalization model is missing")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    checkpoint = torch.load(FINAL_MODEL, map_location="cpu", weights_only=False)
    trained_learner = _load_learner_from_checkpoint(config, checkpoint)
    initial_learner = Stage1SACLearner(
        "recurrent",
        trained_learner.observation_dim,
        trained_learner.action_dim,
        seed=TRAIN_SEED,
        macro_gamma=trained_learner.macro_gamma,
    )
    validation = validation_scenarios()
    test = test_scenarios()
    initial_validation = _evaluate(
        config,
        initial_learner,
        scenarios=validation,
        scheduler_seed=VALIDATION_SEED,
        gaze_sources=VALIDATION_GAZE_SOURCES,
    )
    trained_validation = _evaluate(
        config,
        trained_learner,
        scenarios=validation,
        scheduler_seed=VALIDATION_SEED,
        gaze_sources=VALIDATION_GAZE_SOURCES,
    )
    initial_test = _evaluate(
        config,
        initial_learner,
        scenarios=test,
        scheduler_seed=TEST_SEED,
        gaze_sources=TEST_GAZE_SOURCES,
    )
    trained_test = _evaluate(
        config,
        trained_learner,
        scenarios=test,
        scheduler_seed=TEST_SEED,
        gaze_sources=TEST_GAZE_SOURCES,
    )
    validation_gains = _paired_factor_gains(initial_validation, trained_validation)
    test_gains = _paired_factor_gains(initial_test, trained_test)
    replay_audit = checkpoint["replay_audit"]
    expected_counts = {key: TRAIN_EPISODES_PER_FACTOR for key in TRAIN_FACTOR_KEYS}
    primary_gates = {
        "approved_training_contract_exact": (
            checkpoint["configuration_revision"] == "V10-R20260807-04"
            and checkpoint["observation_contract"] == OBSERVATION_CONTRACT_VERSION
            and checkpoint["action_contract"] == ACTION_CONTRACT_VERSION
            and np.isclose(
                checkpoint["macro_discount_gamma"],
                config.reward_discount_gamma_per_decision,
                rtol=0.0,
                atol=1e-12,
            )
        ),
        "training_patient_episode_counts_equal": (
            replay_audit["episode_counts"] == expected_counts
            and replay_audit["episode_count_span"] == 0
        ),
        "replay_patient_sequence_weights_equal": (
            replay_audit["sequence_draw_count_span"] == 0
        ),
        "all_complete_sessions_and_updates_finite": (
            trained_learner.update_count == TRAIN_EPOCHS * UPDATES_PER_EPOCH
            and checkpoint["epoch"] == TRAIN_EPOCHS
        ),
        "all_training_patients_improve_complete_session_return": all(
            gain > 0.0 for gain in validation_gains.values()
        ),
        "all_training_patients_finish_within_twenty_mm": all(
            summary["final_five_second_mean_error_m"] <= 0.020
            for summary in trained_validation["by_factor"].values()
        ),
    }
    assert_patient_specific_primary_gates(primary_gates)
    ability_generalization = {
        "all_unseen_middle_ability_patients_improve_return": all(
            gain > 0.0 for gain in test_gains.values()
        ),
        "all_unseen_middle_ability_patients_finish_within_twenty_mm": all(
            summary["final_five_second_mean_error_m"] <= 0.020
            for summary in trained_test["by_factor"].values()
        ),
    }
    epoch_checkpoints = []
    for epoch in range(1, TRAIN_EPOCHS + 1):
        path = ROOT / "reports" / CHECKPOINT_PATTERN.format(epoch=epoch)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        epoch_checkpoints.append(
            {
                "epoch": epoch,
                "path": str(path),
                "update_count": int(payload["learner"]["update_count"]),
                "replay_audit": payload["replay_audit"],
            }
        )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "report_recovery_runtime_seconds": float(time.perf_counter() - started),
        "scope": "balanced six-patient ability-axis recurrent SAC",
        "report_recovered_without_retraining": True,
        "recovery_reason": (
            "training completed and all checkpoints were saved; original JSON "
            "serialization rejected a numpy boolean"
        ),
        "patient_identity_is_policy_input": False,
        "classification_or_action_labels_used": False,
        "contract": {
            "train_abilities": list(TRAIN_ABILITIES),
            "test_abilities": list(TEST_ABILITIES),
            "response_branches": [branch.value for branch in BRANCHES],
            "initial_tracking_error_m": INITIAL_TRACKING_ERROR_M,
            "initial_error_direction": "behind target motion",
            "episode_seconds": config.episode_seconds,
            "decision_seconds": 0.5,
            "macro_discount_gamma": trained_learner.macro_gamma,
            "train_episode_count": 144,
            "episodes_per_train_factor": TRAIN_EPISODES_PER_FACTOR,
            "random_warmup_episode_count": 48,
            "joint_update_count": trained_learner.update_count,
            "batch_size": len(TRAIN_FACTOR_KEYS) * PER_FACTOR_BATCH_SIZE,
            "per_factor_batch_size": PER_FACTOR_BATCH_SIZE,
            "train_gaze_sources": sorted(TRAIN_GAZE_SOURCES),
            "validation_gaze_sources": sorted(VALIDATION_GAZE_SOURCES),
            "test_gaze_sources": sorted(TEST_GAZE_SOURCES),
        },
        "training": {
            "replay_audit": replay_audit,
            "epoch_checkpoints": epoch_checkpoints,
            "completion_evidence": (
                "each checkpoint is written only after all episodes in that "
                "epoch pass the complete and finite guards"
            ),
            "unrecoverable_descriptive_fields": [
                "per-training-episode rows",
                "per-epoch mean actor and critic losses",
            ],
        },
        "included_patient_validation": {
            "initial": initial_validation,
            "trained": trained_validation,
            "paired_return_gain_by_factor": validation_gains,
        },
        "unseen_middle_ability_test": {
            "initial": initial_test,
            "trained": trained_test,
            "paired_return_gain_by_factor": test_gains,
            "evidence": ability_generalization,
            "all_evidence_passed": bool(all(ability_generalization.values())),
        },
        "primary_gates": primary_gates,
        "all_primary_gates_passed": bool(all(primary_gates.values())),
        "model_saved": True,
        "model_qualified_for_next_stage": bool(all(primary_gates.values())),
        "next_step": "stop and report ability-generalization result; do not auto-expand",
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                ROOT / "src" / "v10_env" / "reward.py",
                ROOT / "src" / "v10_env" / "macro_action.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "balanced_recurrent_replay.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=True, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover-report", action="store_true")
    args = parser.parse_args()
    report = recover_report() if args.recover_report else run()
    print(json.dumps({
        "report": str(REPORT),
        "model": str(FINAL_MODEL),
        "all_primary_gates_passed": report["all_primary_gates_passed"],
        "ability_generalization_passed": report["unseen_middle_ability_test"]["all_evidence_passed"],
    }, ensure_ascii=True))
    return 0 if report["all_primary_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
