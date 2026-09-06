"""Run the approved 24-session value-normalized recurrent SAC check."""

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
sys.path.insert(0, str(ROOT / "scripts"))

import train_single_low_ability_closed_loop_sac_v10 as baseline  # noqa: E402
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


REPORT = (
    ROOT
    / "reports"
    / "E1_DK120_SINGLE_LOW_ABILITY_VALUE_NORMALIZED_SAC.json"
)
MODEL = (
    ROOT
    / "reports"
    / "E1_DK120_SINGLE_LOW_ABILITY_VALUE_NORMALIZED_SAC.model.pt"
)
CONFIG = ROOT / "configs" / "v10_default.yaml"

ABILITY = 0.20
BRANCH = PatientResponseBranch.STABLE
INITIAL_TRACKING_ERROR_M = 0.030
TOTAL_EPISODES = 24
RANDOM_WARMUP_EPISODES = 8
LEARNING_EPISODES = 16
UPDATES_PER_LEARNING_EPISODE = 50
BATCH_SIZE = 32
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
TRAIN_SEED = 2026080711
TRAIN_SCHEDULER_SEED = 2026080712
TRAIN_SCENARIO_NAMESPACE = 2026080713
VALIDATION_SEED = 2026080714
VALIDATION_SCENARIO_NAMESPACE = 2026080715
TRAIN_GAZE_SOURCES = set(range(48))
VALIDATION_GAZE_SOURCES = set(range(48, 56))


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
        initial_tracking_error_m=INITIAL_TRACKING_ERROR_M,
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
    )


def _validation_scenarios():
    return action_conditioned_training_scenarios(
        abilities=(ABILITY,),
        response_branches=(BRANCH,),
        phases_rad=(np.pi / 4.0, 5.0 * np.pi / 4.0),
        periods_seconds=(9.5,),
        initial_tracking_error_m=INITIAL_TRACKING_ERROR_M,
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
    )


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 1 or not np.all(np.isfinite(rewards)):
        raise ValueError("rewards must be one finite sequence")
    if not np.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be finite and inside [0, 1]")
    returns = np.empty_like(rewards)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + gamma * running
        returns[index] = running
    return returns


def _value_normalization(
    warmup_episodes: list[dict[str, np.ndarray]], gamma: float
) -> tuple[float, float, np.ndarray]:
    if len(warmup_episodes) != RANDOM_WARMUP_EPISODES:
        raise ValueError("normalization requires the exact random warmup set")
    values = np.concatenate(
        [discounted_returns(episode["rewards"], gamma) for episode in warmup_episodes]
    )
    mean = float(np.mean(values))
    scale = float(np.std(values))
    if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("warmup value normalization is invalid")
    return mean, scale, values


def _evaluate(config: V10EnvConfig, learner: Stage1SACLearner) -> dict[str, Any]:
    scenarios = _validation_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=VALIDATION_GAZE_SOURCES,
    )
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            arrays, row = baseline._collect_episode(
                env,
                learner,
                episode_index=episode_index,
                scheduler_seed=VALIDATION_SEED,
                deterministic=True,
            )
            commanded = arrays["commanded_actions"][:, 0].astype(np.float64)
            row["commanded_action_std"] = float(np.std(commanded))
            row["commanded_action_minimum"] = float(np.min(commanded))
            row["commanded_action_maximum"] = float(np.max(commanded))
            rows.append(row)
    finally:
        env.close()
    return {"summary": baseline._summary(rows), "episodes": rows}


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists() or MODEL.exists():
        raise FileExistsError("value-normalized single-patient artifact already exists")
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
        critic_head_activation="silu",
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
    initial_history = baseline._heldout_history_selection(learner, config)
    actor_before = baseline._snapshot(learner.actor)
    critics_before = baseline._snapshot(learner.critics)
    targets_before = baseline._snapshot(learner.target_critics)
    alpha_before = float(learner.alpha.detach().cpu().item())
    random_rng = np.random.default_rng(TRAIN_SEED + 1)
    rows: list[dict[str, Any]] = []
    updates = []
    warmup_arrays: list[dict[str, np.ndarray]] = []
    value_mean = None
    value_scale = None
    warmup_values = None
    try:
        for episode_index in range(TOTAL_EPISODES):
            is_warmup = episode_index < RANDOM_WARMUP_EPISODES
            arrays, row = baseline._collect_episode(
                env,
                learner,
                episode_index=episode_index,
                scheduler_seed=TRAIN_SCHEDULER_SEED,
                random_rng=random_rng if is_warmup else None,
            )
            if not row["completed"] or not row["finite"]:
                raise RuntimeError("single-patient episode was incomplete or non-finite")
            if row["robot_force_limit_count"]:
                raise RuntimeError("single-patient episode used robot force limiting")
            row["collection_policy"] = "uniform_random" if is_warmup else "sac"
            replay.add_episode(
                session_id=f"low-stable-normalized-{episode_index}",
                scenario_group_id="low-ability-stable",
                **arrays,
            )
            rows.append(row)
            if is_warmup:
                warmup_arrays.append(arrays)
                if len(warmup_arrays) == RANDOM_WARMUP_EPISODES:
                    value_mean, value_scale, warmup_values = _value_normalization(
                        warmup_arrays, learner.macro_gamma
                    )
                    learner.set_critic_value_normalization(value_mean, value_scale)
            else:
                for _ in range(UPDATES_PER_LEARNING_EPISODE):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    if not result.all_finite:
                        raise RuntimeError("value-normalized SAC update became non-finite")
                    updates.append(result)
    finally:
        env.close()

    assert value_mean is not None
    assert value_scale is not None
    assert warmup_values is not None
    trained_validation = _evaluate(config, learner)
    trained_history = baseline._heldout_history_selection(learner, config)
    paired_gains = np.asarray(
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
    expected_updates = LEARNING_EPISODES * UPDATES_PER_LEARNING_EPISODE
    trained_tracking = float(
        trained_validation["summary"]["mean_tracking_error_m"]
    )
    all_maximum = all(
        row["commanded_action_minimum"] >= 0.99
        for row in trained_validation["episodes"]
    )
    primary_gates = {
        "single_patient_complete_session_contract_exact": bool(
            CONFIGURATION_REVISION == "V10-R20260807-04"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated"
            and TOTAL_EPISODES == RANDOM_WARMUP_EPISODES + LEARNING_EPISODES
            and len(scenarios) == 8
            and all(
                np.isclose(scenario.ability, ABILITY)
                and scenario.response_branch == BRANCH.value
                and np.isclose(
                    scenario.initial_tracking_error_m,
                    INITIAL_TRACKING_ERROR_M,
                )
                for scenario in scenarios
            )
        ),
        "exact_random_warmup_value_normalization_frozen": bool(
            len(warmup_arrays) == RANDOM_WARMUP_EPISODES
            and len(warmup_values) == RANDOM_WARMUP_EPISODES * 50
            and learner.critic_value_mean == value_mean
            and learner.critic_value_scale == value_scale
        ),
        "complete_online_interaction_and_one_update_per_learning_transition": bool(
            len(rows) == TOTAL_EPISODES
            and learner.update_count == expected_updates
            and len(updates) == expected_updates
            and all(row["completed"] for row in rows)
        ),
        "actor_and_same_objective_twin_critics_changed": bool(
            baseline._maximum_change(actor_before, learner.actor) > 0.0
            and baseline._maximum_change(critics_before, learner.critics) > 0.0
            and baseline._maximum_change(targets_before, learner.target_critics) > 0.0
            and float(learner.alpha.detach().cpu().item()) != alpha_before
        ),
        "all_sessions_and_updates_finite": bool(
            all(row["finite"] and not row["numerical_failure"] for row in rows)
            and all(result.all_finite for result in updates)
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in rows
        ),
        "paired_same_patient_complete_return_improved": float(np.mean(paired_gains))
        > 0.0,
        "trained_same_patient_mean_tracking_within_20mm": trained_tracking <= 0.020,
        "trained_policy_not_all_maximum_assistance": not all_maximum,
        "patient_history_metrics_finite": bool(
            np.isfinite(trained_history["per_history_regret"])
            and np.isfinite(trained_history["selected_measured_return"])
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
        "scope": "24-session single-patient value-normalized recurrent SAC",
        "patient_identity_is_policy_input": False,
        "classification_or_action_labels_used": False,
        "critic_value_contract": {
            "head_activation": learner.critic_head_activation,
            "warmup_value_sample_count": int(len(warmup_values)),
            "frozen_value_mean": value_mean,
            "frozen_value_scale": value_scale,
            "warmup_value_minimum": float(np.min(warmup_values)),
            "warmup_value_maximum": float(np.max(warmup_values)),
            "actor_uses_denormalized_q": True,
            "bellman_target_uses_denormalized_q": True,
            "reward_changed": False,
        },
        "training": {
            "ability": ABILITY,
            "response_branch": BRANCH.value,
            "initial_tracking_error_m": INITIAL_TRACKING_ERROR_M,
            "initial_error_direction": "behind target motion",
            "scenario_count": len(scenarios),
            "episode_count": len(rows),
            "random_warmup_episode_count": RANDOM_WARMUP_EPISODES,
            "learning_episode_count": LEARNING_EPISODES,
            "joint_update_count": learner.update_count,
            "updates_per_learning_episode": UPDATES_PER_LEARNING_EPISODE,
            "separate_actor_pretraining_updates": 0,
            "separate_critic_pretraining_updates": 0,
            "warmup_summary": baseline._summary(rows[:RANDOM_WARMUP_EPISODES]),
            "last_eight_summary": baseline._summary(rows[-8:]),
            "episodes": rows,
            "last_100_mean_critic_loss_normalized_units": float(
                np.mean([result.critic_loss for result in updates[-100:]])
            ),
            "last_100_mean_actor_loss_actual_q_units": float(
                np.mean([result.actor_loss for result in updates[-100:]])
            ),
            "last_100_mean_actual_q_target": float(
                np.mean([result.q_target_mean for result in updates[-100:]])
            ),
            "alpha_initial": alpha_before,
            "alpha_final": float(learner.alpha.detach().cpu().item()),
        },
        "same_patient_heldout_validation": {
            "initial_untrained": initial_validation,
            "trained": trained_validation,
            "exact_paired_provenance": (
                baseline._provenance(initial_validation)
                == baseline._provenance(trained_validation)
            ),
            "paired_return_gains": paired_gains.tolist(),
            "mean_paired_return_gain": float(np.mean(paired_gains)),
            "median_paired_return_gain": float(np.median(paired_gains)),
            "trained_all_maximum_assistance": all_maximum,
        },
        "patient_specific_history_diagnostic": {
            "initial_untrained": initial_history,
            "trained": trained_history,
            "regret_change": float(
                trained_history["per_history_regret"]
                - initial_history["per_history_regret"]
            ),
            "used_as_action_label_or_training_target": False,
        },
        "primary_gates": primary_gates,
        "all_gates_passed": passed,
        "model_retained_for_diagnosis": True,
        "eligible_for_continuation": passed,
        "next_step": (
            "propose balanced multi-patient expansion"
            if passed
            else "stop and diagnose this 24-session closed-loop failure"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                baseline.BRANCH_DATASET,
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                ROOT / "scripts" / "train_single_low_ability_closed_loop_sac_v10.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "eligible_for_continuation": passed,
            "learner": learner.state_dict(),
        },
        MODEL,
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "model": str(MODEL),
                "all_gates_passed": passed,
                "mean_paired_return_gain": float(np.mean(paired_gains)),
                "trained_mean_tracking_error_m": trained_tracking,
                "trained_history_regret": trained_history["per_history_regret"],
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
