"""Run the approved small median-constrained recurrent SAC pilot."""

from __future__ import annotations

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
from v10_candidates.task_constrained_sac import (  # noqa: E402
    TaskConstrainedSACLearner,
)
from v10_candidates.task_standard_replay import (  # noqa: E402
    TaskStandardEpisodeSequenceReplay,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.assist_as_needed_objective import session_outcome  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
CONTRACT = ROOT / "docs" / "V10_TASK_FIRST_MEDIAN_CONSTRAINED_SAC_PILOT_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_TASK_FIRST_MEDIAN_CONSTRAINED_SAC_PILOT.json"
MODEL = ROOT / "reports" / "E1_TASK_FIRST_MEDIAN_CONSTRAINED_SAC_PILOT.model.pt"
TRAIN_SEED = 2026080831
TRAIN_SCHEDULER_SEED = 2026080832
VALIDATION_SCHEDULER_SEED = 2026080833
TRAIN_SCENARIO_NAMESPACE = 2026080834
VALIDATION_SCENARIO_NAMESPACE = 2026080835
TRAIN_EPISODES = 16
WARMUP_EPISODES = 4
UPDATES_PER_EPISODE = 20
VALIDATION_EPISODES = 4
BATCH_SIZE = 16
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
TRAIN_GAZE_TRIALS = set(range(8))
VALIDATION_GAZE_TRIALS = set(range(48, 52))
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


def _scenario(seed_namespace: int):
    return action_conditioned_training_scenarios(
        abilities=(0.20,),
        response_branches=(PatientResponseBranch.CHALLENGE_RESPONSIVE,),
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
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


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().cpu().clone() for parameter in module.parameters()]


def _maximum_change(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    return float(
        max(
            torch.max(torch.abs(old - new.detach().cpu())).item()
            for old, new in zip(before, module.parameters(), strict=True)
        )
    )


def _episode_row(
    *,
    episode_index: int,
    reset_info: dict[str, Any],
    rewards: list[float],
    physical_errors: list[float],
    physical_forces: list[float],
    commanded_actions: list[float],
    executed_residuals: list[float],
    terminated: list[bool],
    truncated: list[bool],
    force_limit_count: int,
) -> dict[str, Any]:
    errors = np.asarray(physical_errors, dtype=np.float64)
    forces = np.asarray(physical_forces, dtype=np.float64)
    outcome = session_outcome(
        tracking_errors_m=errors,
        robot_forces_n=forces,
        dt_seconds=0.02,
    )
    return {
        "episode_index": episode_index,
        "scenario_id": int(reset_info["training_scenario_id"]),
        "scenario_group_id": int(reset_info["training_scenario_group_id"]),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "ability": float(reset_info["episode_initial_ability"]),
        "response_branch": str(reset_info["training_response_branch"]),
        "decision_count": len(commanded_actions),
        "physical_step_count": len(errors),
        "episode_return": float(np.sum(rewards, dtype=np.float64)),
        "mean_tracking_error_m": outcome.mean_tracking_error_m,
        "median_tracking_error_m": outcome.median_tracking_error_m,
        "tracking_error_p90_m": outcome.tracking_error_p90_m,
        "maximum_tracking_error_m": outcome.maximum_tracking_error_m,
        "fraction_above_20mm": outcome.time_above_tolerance_fraction,
        "fraction_above_50mm": outcome.time_above_recoverable_fraction,
        "mean_robot_force_n": outcome.mean_robot_force_n,
        "robot_force_impulse_n_s": outcome.robot_force_impulse_n_s,
        "mean_commanded_action": float(np.mean(commanded_actions)),
        "commanded_action_standard_deviation": float(np.std(commanded_actions)),
        "mean_executed_residual": float(np.mean(executed_residuals)),
        "task_qualified": outcome.task_qualified,
        "completed_by_time_limit": bool(
            truncated and truncated[-1] and not any(terminated)
        ),
        "numerical_failure": bool(any(terminated)),
        "robot_force_limit_count": force_limit_count,
        "finite": bool(
            np.all(np.isfinite(errors))
            and np.all(np.isfinite(forces))
            and np.all(np.isfinite(commanded_actions))
        ),
    }


ActionProvider = Callable[
    [np.ndarray, np.ndarray, torch.Tensor | None],
    tuple[np.ndarray, torch.Tensor | None],
]


def _collect_episode(
    env: Any,
    *,
    episode_index: int,
    reset_seed: int | None,
    action_provider: ActionProvider,
) -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray]:
    observation, reset_info = env.reset(seed=reset_seed)
    observations = [np.asarray(observation, dtype=np.float32)]
    commanded_actions: list[np.ndarray] = []
    executed_actions: list[np.ndarray] = []
    rewards: list[float] = []
    components: list[list[float]] = []
    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    violation_counts: list[int] = []
    sample_counts: list[int] = []
    physical_errors: list[float] = []
    physical_forces: list[float] = []
    executed_residuals: list[float] = []
    force_limit_count = 0
    previous_action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    hidden = None
    for _ in range(decisions_per_episode(env.cfg)):
        action, hidden = action_provider(observation, previous_action, hidden)
        next_observation, reward, terminated, truncated, info = env.step(action)
        executed = np.asarray(info["normalized_policy_action"], dtype=np.float32)
        observations.append(np.asarray(next_observation, dtype=np.float32))
        commanded_actions.append(np.asarray(action, dtype=np.float32).copy())
        executed_actions.append(executed.copy())
        rewards.append(float(reward))
        components.append([float(info[name]) for name in REWARD_COMPONENT_NAMES])
        terminated_values.append(bool(terminated))
        truncated_values.append(bool(truncated))
        violation_counts.append(int(info["macro_tracking_violation_count"]))
        sample_counts.append(int(info["macro_executed_outer_steps"]))
        physical_errors.extend(
            np.asarray(info["macro_tracking_errors_m"], dtype=np.float64).tolist()
        )
        physical_forces.extend(
            np.asarray(info["macro_robot_forces_n"], dtype=np.float64).tolist()
        )
        executed_residuals.append(float(np.asarray(info["policy_action"])[0]))
        force_limit_count += int(info["macro_robot_force_limit_count"])
        observation = next_observation
        previous_action = np.asarray(action, dtype=np.float32)
        if terminated or truncated:
            break
    arrays = {
        "observations": np.stack(observations),
        "commanded_actions": np.stack(commanded_actions),
        "executed_actions": np.stack(executed_actions),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "reward_components": np.asarray(components, dtype=np.float64),
        "terminated": np.asarray(terminated_values, dtype=bool),
        "truncated": np.asarray(truncated_values, dtype=bool),
        "tracking_violation_counts": np.asarray(violation_counts, dtype=np.int64),
        "tracking_sample_counts": np.asarray(sample_counts, dtype=np.int64),
    }
    row = _episode_row(
        episode_index=episode_index,
        reset_info=reset_info,
        rewards=rewards,
        physical_errors=physical_errors,
        physical_forces=physical_forces,
        commanded_actions=[float(value[0]) for value in commanded_actions],
        executed_residuals=executed_residuals,
        terminated=terminated_values,
        truncated=truncated_values,
        force_limit_count=force_limit_count,
    )
    return arrays, row, np.asarray(physical_errors, dtype=np.float64)


def _train(config: V10EnvConfig):
    env = _env(
        config,
        scheduler_seed=TRAIN_SCHEDULER_SEED,
        seed_namespace=TRAIN_SCENARIO_NAMESPACE,
        gaze_trials=TRAIN_GAZE_TRIALS,
    )
    learner = TaskConstrainedSACLearner(
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
    )
    replay = TaskStandardEpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        expected_physical_steps_per_decision=decision_repeat_steps(config),
        seed=TRAIN_SEED,
    )
    actor_before = _snapshot(learner.actor)
    reward_critics_before = _snapshot(learner.critics)
    tracking_critics_before = _snapshot(learner.tracking_critics)
    updates = []
    multiplier_updates = []
    rows = []
    try:
        for episode_index in range(TRAIN_EPISODES):
            arrays, row, physical_errors = _collect_episode(
                env,
                episode_index=episode_index,
                reset_seed=(TRAIN_SCHEDULER_SEED if episode_index == 0 else None),
                action_provider=lambda observation, previous, hidden: (
                    learner.stochastic_action(observation, previous, hidden)
                ),
            )
            if (
                row["decision_count"] != decisions_per_episode(config)
                or not row["completed_by_time_limit"]
                or not row["finite"]
                or row["numerical_failure"]
                or row["robot_force_limit_count"]
            ):
                raise RuntimeError("training episode failed its physical gates")
            replay.add_episode(
                session_id=f"train-{episode_index}",
                scenario_group_id=f"group-{row['scenario_group_id']}",
                **arrays,
            )
            multiplier_result = learner.update_constraint_multiplier(
                session_id=f"train-{episode_index}",
                complete_session_tracking_errors_m=physical_errors,
                session_ended=True,
            )
            if not multiplier_result.all_finite:
                raise RuntimeError("constraint multiplier update became non-finite")
            multiplier_updates.append(multiplier_result)
            rows.append(row)
            if episode_index >= WARMUP_EPISODES:
                for _ in range(UPDATES_PER_EPISODE):
                    result = learner.update(replay.sample(BATCH_SIZE))
                    updates.append(result)
                    if not result.all_finite:
                        raise RuntimeError("constrained SAC update became non-finite")
    finally:
        env.close()
    return learner, {
        "episode_count": len(rows),
        "decision_count": int(sum(row["decision_count"] for row in rows)),
        "physical_step_count": int(sum(row["physical_step_count"] for row in rows)),
        "warmup_episodes": WARMUP_EPISODES,
        "updates_per_eligible_episode": UPDATES_PER_EPISODE,
        "joint_update_count": learner.update_count,
        "constraint_multiplier_update_count": (
            learner.constraint_multiplier_update_count
        ),
        "actor_max_parameter_change": _maximum_change(actor_before, learner.actor),
        "reward_critics_max_parameter_change": _maximum_change(
            reward_critics_before, learner.critics
        ),
        "tracking_critics_max_parameter_change": _maximum_change(
            tracking_critics_before, learner.tracking_critics
        ),
        "lagrange_multiplier_initial": float(
            multiplier_updates[0].lagrange_multiplier_before
        ),
        "lagrange_multiplier_final": float(
            multiplier_updates[-1].lagrange_multiplier_after
        ),
        "all_updates_finite": bool(all(result.all_finite for result in updates)),
        "episodes": rows,
    }


def _evaluate(
    config: V10EnvConfig,
    learner: TaskConstrainedSACLearner,
    *,
    learned: bool,
) -> dict[str, Any]:
    env = _env(
        config,
        scheduler_seed=VALIDATION_SCHEDULER_SEED,
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials=VALIDATION_GAZE_TRIALS,
    )
    fixed_action = env.action_contract.residual_to_normalized([0.0]).astype(np.float32)
    rows = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            if learned:
                provider = lambda observation, previous, hidden: (
                    learner.deterministic_action(observation, previous, hidden)
                )
            else:
                provider = lambda _observation, _previous, hidden: (
                    fixed_action.copy(), hidden
                )
            _, row, _ = _collect_episode(
                env,
                episode_index=episode_index,
                reset_seed=(
                    VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
                ),
                action_provider=provider,
            )
            rows.append(row)
    finally:
        env.close()
    return {
        "name": "learned" if learned else "fixed_delta_k_0",
        "episode_count": len(rows),
        "mean_tracking_error_m": float(
            np.mean([row["mean_tracking_error_m"] for row in rows])
        ),
        "median_tracking_error_m": float(
            np.median(
                [row["median_tracking_error_m"] for row in rows]
            )
        ),
        "tracking_error_p90_m": float(
            np.mean([row["tracking_error_p90_m"] for row in rows])
        ),
        "maximum_tracking_error_m": float(
            np.max([row["maximum_tracking_error_m"] for row in rows])
        ),
        "fraction_above_20mm": float(
            np.mean([row["fraction_above_20mm"] for row in rows])
        ),
        "mean_robot_force_n": float(
            np.mean([row["mean_robot_force_n"] for row in rows])
        ),
        "robot_force_impulse_n_s": float(
            np.mean([row["robot_force_impulse_n_s"] for row in rows])
        ),
        "episodes": rows,
    }


def _provenance(result: dict[str, Any]) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (
            int(row["episode_seed"]),
            int(row["gaze_source_sequence_index"]),
            int(row["gaze_source_start_index"]),
        )
        for row in result["episodes"]
    )


def run(config_path: Path = CONFIG) -> dict[str, Any]:
    for path in (REPORT, MODEL):
        if path.exists():
            raise FileExistsError(f"pilot artifact already exists: {path}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, training = _train(config)
    learned = _evaluate(config, learner, learned=True)
    fixed = _evaluate(config, learner, learned=False)
    validation_rows = [*learned["episodes"], *fixed["episodes"]]
    expected_updates = (TRAIN_EPISODES - WARMUP_EPISODES) * UPDATES_PER_EPISODE
    gates = {
        "exact_training_budget": (
            training["episode_count"] == TRAIN_EPISODES
            and training["decision_count"]
            == TRAIN_EPISODES * decisions_per_episode(config)
            and training["joint_update_count"] == expected_updates == 240
            and training["constraint_multiplier_update_count"] == TRAIN_EPISODES
        ),
        "actor_and_both_critic_groups_changed": (
            training["actor_max_parameter_change"] > 0.0
            and training["reward_critics_max_parameter_change"] > 0.0
            and training["tracking_critics_max_parameter_change"] > 0.0
        ),
        "all_training_updates_finite": training["all_updates_finite"],
        "paired_validation_provenance_exact": _provenance(learned)
        == _provenance(fixed),
        "all_sessions_complete_finite_without_force_limit": all(
            row["completed_by_time_limit"]
            and row["finite"]
            and not row["numerical_failure"]
            and row["robot_force_limit_count"] == 0
            for row in validation_rows
        ),
        "learned_all_sessions_median_within_20mm": all(
            row["median_tracking_error_m"] <= 0.020
            for row in learned["episodes"]
        ),
        "learned_all_samples_within_50mm": all(
            row["maximum_tracking_error_m"] <= 0.050
            for row in learned["episodes"]
        ),
        "learned_mean_robot_force_below_fixed_reference": (
            learned["mean_robot_force_n"] < fixed["mean_robot_force_n"]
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
        "scope": "small single-patient median-constrained recurrent SAC pilot",
        "contract": str(CONTRACT.resolve()),
        "algorithm": {
            "name": "task-first recurrent constrained SAC",
            "decision_interval_seconds": 0.5,
            "tracking_constraint": "fraction above 20 mm <= 0.5",
            "complete_session_qualification": "median <= 20 mm and max <= 50 mm",
            "assistance_objective": "robot contribution plus action smoothness",
        },
        "training": training,
        "validation": {"learned": learned, "fixed_reference": fixed},
        "gates": gates,
        "all_gates_passed": passed,
        "model_retained": passed,
        "decision": (
            "eligible for a separately approved multi-patient pilot"
            if passed
            else "stop; do not expand patients or tune automatically"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "cost_bearing_replay.py",
                ROOT / "src" / "v10_candidates" / "task_standard_replay.py",
                ROOT / "src" / "v10_candidates" / "task_constrained_sac.py",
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
    return report


def main() -> int:
    report = run(CONFIG)
    learned = report["validation"]["learned"]
    fixed = report["validation"]["fixed_reference"]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name for name, value in report["gates"].items() if not value
                ],
                "learned": {
                    "median_tracking_error_m": learned["median_tracking_error_m"],
                    "maximum_tracking_error_m": learned["maximum_tracking_error_m"],
                    "mean_robot_force_n": learned["mean_robot_force_n"],
                },
                "fixed_reference": {
                    "median_tracking_error_m": fixed["median_tracking_error_m"],
                    "maximum_tracking_error_m": fixed["maximum_tracking_error_m"],
                    "mean_robot_force_n": fixed["mean_robot_force_n"],
                },
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
