"""Continuous SAC over complete behavior-tree patient sessions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from stable_baselines3 import SAC

from v10_env.behavior import BEHAVIOR_PROFILE_NAMES
from v10_env.config import V10EnvConfig

from .complete_session import decisions_per_episode, make_complete_session_env
from .controllers import FixedController, RuleAANController
from .replay_testbench import ReplayScenario, enumerate_replay_scenarios


TRAINING_GAZE_TRIALS = frozenset(range(48))
VALIDATION_GAZE_TRIALS = frozenset(range(48, 56))


@dataclass(frozen=True)
class CompleteSessionSACConfig:
    """One fixed, reproducible first closed-loop training budget."""

    total_timesteps: int = 100_000
    seed: int = 2026080511
    scheduler_seed: int = 2026080512
    learning_rate: float = 3e-4
    learning_starts: int = 1_000
    batch_size: int = 256
    buffer_size: int = 100_000
    tau: float = 0.005
    train_freq: int = 1
    gradient_steps: int = 1
    net_arch: tuple[int, ...] = (256, 256)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def complete_session_training_scenarios() -> tuple[ReplayScenario, ...]:
    """Return the full 240-case patient-owned gaze coverage epoch."""

    return enumerate_replay_scenarios(
        group_ids=(1_001, 1_002),
        periods_seconds=(8.0, 11.0),
        seed_namespace=20260806,
    )


def complete_session_validation_scenarios() -> tuple[ReplayScenario, ...]:
    """Return held-out task/gaze roots while preserving all behavior paths."""

    return enumerate_replay_scenarios(
        group_ids=(2_001,),
        low_recruitment_fractions=(0.50,),
        phases_rad=(
            np.pi / 4.0,
            3.0 * np.pi / 4.0,
            5.0 * np.pi / 4.0,
            7.0 * np.pi / 4.0,
        ),
        periods_seconds=(9.5,),
        seed_namespace=20260807,
    )


def build_complete_session_sac(
    env_config: V10EnvConfig,
    training_config: CompleteSessionSACConfig,
    *,
    verbose: int = 1,
) -> tuple[SAC, Any]:
    """Build mature continuous SAC on the existing 0.5 s session interface."""

    env = make_complete_session_env(
        env_config,
        scheduler_seed=training_config.scheduler_seed,
        scenarios=complete_session_training_scenarios(),
        allowed_gaze_trials=set(TRAINING_GAZE_TRIALS),
    )
    if env.observation_space.shape != (13,):
        env.close()
        raise ValueError("complete-session SAC requires the current 13-field observation")
    if env.action_space.shape != (1,):
        env.close()
        raise ValueError("complete-session SAC requires one continuous residual action")
    if training_config.total_timesteps <= training_config.learning_starts:
        env.close()
        raise ValueError("training must continue beyond learning_starts")

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=training_config.learning_rate,
        buffer_size=max(training_config.buffer_size, training_config.total_timesteps),
        learning_starts=training_config.learning_starts,
        batch_size=training_config.batch_size,
        tau=training_config.tau,
        gamma=env.macro_discount_gamma,
        train_freq=training_config.train_freq,
        gradient_steps=training_config.gradient_steps,
        ent_coef="auto",
        target_entropy="auto",
        policy_kwargs={"net_arch": list(training_config.net_arch)},
        seed=training_config.seed,
        device="cpu",
        verbose=verbose,
    )
    return model, env


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "episode_return",
        "mean_tracking_error_m",
        "tracking_within_20mm_fraction",
        "mean_robot_force_n",
        "mean_patient_active_force_n",
        "mean_commanded_action",
        "mean_executed_delta_k",
        "commanded_boundary_fraction",
        "executed_boundary_fraction",
    )

    def aggregate(selected: list[dict[str, Any]]) -> dict[str, float | int]:
        result: dict[str, float | int] = {"episode_count": len(selected)}
        for name in metric_names:
            values = np.asarray([row[name] for row in selected], dtype=np.float64)
            result[name] = float(np.mean(values))
        return result

    by_ability: dict[str, Any] = {}
    for ability in sorted({float(row["ability"]) for row in rows}):
        by_ability[f"{ability:.2f}"] = aggregate(
            [row for row in rows if np.isclose(row["ability"], ability)]
        )
    by_behavior = {
        profile: aggregate([row for row in rows if row["behavior_profile"] == profile])
        for profile in BEHAVIOR_PROFILE_NAMES
    }
    summary = aggregate(rows)
    summary["median_episode_return"] = float(
        np.median([row["episode_return"] for row in rows])
    )
    summary["numerical_failure_count"] = int(
        sum(bool(row["numerical_failure"]) for row in rows)
    )
    summary["robot_force_limit_count"] = int(
        sum(int(row["robot_force_limit_count"]) for row in rows)
    )
    summary["challenge_recovery_count"] = int(
        sum(int(row["challenge_recovery_count"]) for row in rows)
    )
    summary["by_ability"] = by_ability
    summary["by_behavior"] = by_behavior
    return summary


def evaluate_complete_session_controller(
    env_config: V10EnvConfig,
    *,
    name: str,
    action_factory: Callable[[Any], tuple[Callable[[np.ndarray, Mapping[str, Any]], np.ndarray], Callable[[], None]]],
    scheduler_seed: int,
    scenarios: Sequence[ReplayScenario] | None = None,
) -> dict[str, Any]:
    """Evaluate one fixed controller on complete, held-out patient sessions."""

    selected_scenarios = tuple(scenarios or complete_session_validation_scenarios())
    env = make_complete_session_env(
        env_config,
        scheduler_seed=scheduler_seed,
        scenarios=selected_scenarios,
        allowed_gaze_trials=set(VALIDATION_GAZE_TRIALS),
    )
    predict, reset_controller = action_factory(env)
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(selected_scenarios)):
            observation, reset_info = env.reset(
                seed=scheduler_seed if episode_index == 0 else None
            )
            reset_controller()
            episode_return = 0.0
            tracking_errors: list[float] = []
            robot_forces: list[float] = []
            patient_forces: list[float] = []
            commanded_actions: list[float] = []
            executed_actions: list[float] = []
            numerical_failure = False
            robot_force_limit_count = 0
            challenge_recovery_count = 0
            info = reset_info
            for _ in range(decisions_per_episode(env_config)):
                action = np.asarray(predict(observation, info), dtype=np.float32)
                next_observation, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                tracking_errors.append(float(info["raw_observation"]["e_current_m"]))
                robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
                patient_forces.append(
                    float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
                )
                commanded_actions.append(float(action[0]))
                executed_actions.append(float(np.asarray(info["policy_action"])[0]))
                numerical_failure |= bool(terminated)
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                challenge_recovery_count += int(
                    bool(info["patient_challenge_recovery_occurred"])
                )
                observation = next_observation
                if terminated or truncated:
                    break
            errors = np.asarray(tracking_errors, dtype=np.float64)
            commanded = np.asarray(commanded_actions, dtype=np.float64)
            executed_normalized = np.asarray(
                [
                    env.action_contract.residual_to_normalized([value])[0]
                    for value in executed_actions
                ],
                dtype=np.float64,
            )
            rows.append(
                {
                    "episode_index": episode_index,
                    "scenario_id": int(reset_info["training_scenario_id"]),
                    "ability": float(reset_info["episode_initial_ability"]),
                    "behavior_profile": str(reset_info["episode_behavior_profile"]),
                    "episode_return": episode_return,
                    "mean_tracking_error_m": float(np.mean(errors)),
                    "tracking_within_20mm_fraction": float(np.mean(errors <= 0.02)),
                    "mean_robot_force_n": float(np.mean(robot_forces)),
                    "mean_patient_active_force_n": float(np.mean(patient_forces)),
                    "mean_commanded_action": float(np.mean(commanded)),
                    "mean_executed_delta_k": float(np.mean(executed_actions)),
                    "commanded_boundary_fraction": float(np.mean(np.abs(commanded) >= 0.99)),
                    "executed_boundary_fraction": float(
                        np.mean(np.abs(executed_normalized) >= 0.99)
                    ),
                    "numerical_failure": numerical_failure,
                    "robot_force_limit_count": robot_force_limit_count,
                    "challenge_recovery_count": challenge_recovery_count,
                }
            )
    finally:
        env.close()
    return {"name": name, "summary": _summarize_rows(rows), "episodes": rows}


def learned_action_factory(model: SAC):
    def factory(_env):
        def predict(observation, _info):
            action, _ = model.predict(observation, deterministic=True)
            return np.asarray(action, dtype=np.float32)

        return predict, (lambda: None)

    return factory


def fixed_action_factory(env):
    controller = FixedController(env.action_contract.dimension)
    return controller.predict, controller.reset


def rule_action_factory(env):
    controller = RuleAANController(env.action_contract)
    return controller.predict, controller.reset


def paired_return_comparison(
    learned: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, float]:
    learned_rows = learned["episodes"]
    baseline_rows = baseline["episodes"]
    if len(learned_rows) != len(baseline_rows):
        raise ValueError("paired evaluations must contain the same episode count")
    gains = np.asarray(
        [
            float(left["episode_return"]) - float(right["episode_return"])
            for left, right in zip(learned_rows, baseline_rows, strict=True)
        ],
        dtype=np.float64,
    )
    return {
        "mean_return_gain": float(np.mean(gains)),
        "median_return_gain": float(np.median(gains)),
        "positive_episode_fraction": float(np.mean(gains > 0.0)),
    }
