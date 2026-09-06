"""SAC training with physically grounded supervisory action intervals."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_env.macro_action import DiscountedActionRepeatWrapper

from .model_metadata import ModelMetadata
from .scenarios import (
    ATTENTION_LEVELS,
    EvaluationScenario,
    ability_engagement_attention_factorial_scenarios,
)


@dataclass(frozen=True)
class MacroTrainingResult:
    model_path: Path
    metadata_path: Path
    training_path: Path
    replay_prefill_path: Path


def macro_prefill_scenarios() -> tuple[EvaluationScenario, ...]:
    """Cover mechanical need and attention-related challenge separately."""

    return ability_engagement_attention_factorial_scenarios()


def _macro_env(config: V10EnvConfig, *, seed: int):
    repeat_steps = int(round(1.5 / config.outer_dt))
    return DiscountedActionRepeatWrapper(
        V10AssistEnv(config, seed=seed),
        repeat_steps=repeat_steps,
        micro_discount_gamma=config.reward_discount_gamma,
    )


def prefill_paired_macro_replay_buffer(
    *,
    model: SAC,
    config: V10EnvConfig,
    groups_per_scenario: int,
    seed: int,
    warmup_seconds: float = 4.0,
) -> dict[str, Any]:
    if groups_per_scenario <= 0:
        raise ValueError("groups per scenario must be positive")
    if model.replay_buffer is None:
        raise ValueError("SAC replay buffer is not initialized")
    repeat_steps = int(round(1.5 / config.outer_dt))
    warmup_steps = int(round(warmup_seconds / config.outer_dt))
    action_contract = ActionContract(config.action_profile)
    if action_contract.dimension != 1:
        raise ValueError("macro prefill requires the one-dimensional K profile")
    residual_values = action_contract.calibration_residual_grid
    normalized_actions = tuple(
        action_contract.residual_to_normalized([value]).astype(np.float32)
        for value in residual_values
    )
    scenarios = macro_prefill_scenarios()
    scenario_counts = {scenario.name: 0 for scenario in scenarios}
    checkpoint_wait_steps = {scenario.name: [] for scenario in scenarios}
    action_counts = {f"{value:+.2f}": 0 for value in residual_values}
    rewards: list[float] = []

    for scenario_index, scenario in enumerate(scenarios):
        for group_index in range(groups_per_scenario):
            episode_seed = (
                int(seed) * 1_000_000
                + scenario_index * 10_000
                + group_index
            )
            base_env = V10AssistEnv(config, seed=episode_seed)
            observation, info = base_env.reset(
                seed=episode_seed,
                options=scenario.reset_options(),
            )
            zero_action = np.zeros(action_contract.dimension, dtype=np.float32)
            for _ in range(warmup_steps):
                observation, _, terminated, truncated, info = base_env.step(
                    zero_action
                )
                if terminated or truncated:
                    base_env.close()
                    raise RuntimeError("macro prefill warmup ended before checkpoint")
            wait_steps = 0
            if np.isclose(
                scenario.attention_level,
                ATTENTION_LEVELS["low"],
                atol=1e-12,
            ):
                while not bool(info["gaze_deviation_event_onset"]):
                    observation, _, terminated, truncated, info = base_env.step(
                        zero_action
                    )
                    wait_steps += 1
                    if terminated or truncated:
                        base_env.close()
                        raise RuntimeError(
                            "attention-low prefill ended before a gaze-event onset"
                        )
                    if base_env.cfg.max_steps - base_env.step_index < repeat_steps:
                        base_env.close()
                        raise RuntimeError(
                            "attention-low gaze event left no complete macro horizon"
                        )
            checkpoint_wait_steps[scenario.name].append(wait_steps)
            initial_observations: list[np.ndarray] = []
            for residual, action in zip(
                residual_values, normalized_actions, strict=True
            ):
                branch = DiscountedActionRepeatWrapper(
                    copy.deepcopy(base_env),
                    repeat_steps=repeat_steps,
                    micro_discount_gamma=config.reward_discount_gamma,
                )
                initial_observations.append(observation.copy())
                next_observation, reward, terminated, truncated, _ = branch.step(
                    action
                )
                done = bool(terminated or truncated)
                replay_info = {
                    "TimeLimit.truncated": bool(truncated and not terminated)
                }
                model.replay_buffer.add(
                    observation.reshape(1, -1),
                    next_observation.reshape(1, -1),
                    action.reshape(1, -1),
                    np.asarray([reward], dtype=np.float32),
                    np.asarray([done], dtype=np.float32),
                    [replay_info],
                )
                branch.close()
                scenario_counts[scenario.name] += 1
                action_counts[f"{residual:+.2f}"] += 1
                rewards.append(float(reward))
            base_env.close()
            if not all(
                np.array_equal(initial_observations[0], candidate)
                for candidate in initial_observations[1:]
            ):
                raise RuntimeError("macro branches did not share an initial state")

    return {
        "scope": "paired_macro_transition_prefill",
        "groups_per_scenario": groups_per_scenario,
        "scenario_count": len(scenarios),
        "action_residual_values": list(residual_values),
        "scenario_transition_counts": scenario_counts,
        "checkpoint_rule": {
            "all_low_attention_scenarios": (
                "first gaze-deviation onset after fixed warmup"
            ),
            "all_other_scenarios": "fixed warmup endpoint",
        },
        "mean_checkpoint_wait_seconds": {
            name: float(np.mean(values) * config.outer_dt)
            for name, values in checkpoint_wait_steps.items()
        },
        "action_transition_counts": action_counts,
        "transition_count": len(rewards),
        "physical_outer_steps_per_transition": repeat_steps,
        "action_horizon_seconds": repeat_steps * config.outer_dt,
        "warmup_seconds": warmup_seconds,
        "paired_initial_observations": True,
        "paired_exogenous_random_streams": True,
        "mean_macro_reward": float(np.mean(rewards)),
        "minimum_macro_reward": float(np.min(rewards)),
        "maximum_macro_reward": float(np.max(rewards)),
    }


def train_macro_sac(
    *,
    config: V10EnvConfig,
    total_macro_timesteps: int,
    groups_per_scenario: int,
    policy_seed: int,
    training_data_seed: int,
    output_directory: Path,
    model_name: str,
    verbose: int = 0,
) -> MacroTrainingResult:
    if total_macro_timesteps <= 0:
        raise ValueError("total macro timesteps must be positive")
    repeat_steps = int(round(1.5 / config.outer_dt))
    if not np.isclose(repeat_steps * config.outer_dt, 1.5, atol=1e-12):
        raise ValueError("1.5 second horizon must align with the outer loop")
    if config.max_steps % repeat_steps != 0:
        raise ValueError("episode must contain a whole number of macro actions")
    macro_gamma = config.reward_discount_gamma ** repeat_steps
    prefill_scenario_count = len(macro_prefill_scenarios())
    prefill_steps = groups_per_scenario * prefill_scenario_count * 5
    replay_capacity = prefill_steps + total_macro_timesteps
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)

    environment = Monitor(
        _macro_env(config, seed=training_data_seed),
        filename=str(output_directory / "monitor.csv"),
        info_keywords=(
            "r_tracking",
            "r_robot_contribution",
            "r_action_smoothness",
            "episode_initial_ability",
            "episode_initial_engagement_level",
            "episode_initial_attention_level",
            "trajectory_period_seconds",
            "initial_phase_rad",
        ),
    )
    model = SAC(
        "MlpPolicy",
        environment,
        learning_rate=1e-4,
        buffer_size=replay_capacity,
        learning_starts=0,
        batch_size=128,
        tau=0.005,
        gamma=macro_gamma,
        train_freq=1,
        gradient_steps=1,
        ent_coef=0.01,
        target_entropy=-1.0,
        policy_kwargs={"net_arch": [128, 128]},
        seed=policy_seed,
        device="cpu",
        verbose=verbose,
        tensorboard_log=None,
    )
    prefill_report = prefill_paired_macro_replay_buffer(
        model=model,
        config=config,
        groups_per_scenario=groups_per_scenario,
        seed=training_data_seed,
    )
    prefill_path = output_directory / f"{model_name}.replay_prefill.json"
    prefill_path.write_text(
        json.dumps(prefill_report, indent=2), encoding="utf-8"
    )
    checkpoints = output_directory / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    callback = CheckpointCallback(
        save_freq=max(500, total_macro_timesteps),
        save_path=str(checkpoints),
        name_prefix=model_name,
        save_replay_buffer=True,
        save_vecnormalize=False,
    )
    model.get_env().seed(training_data_seed)
    model.learn(
        total_timesteps=total_macro_timesteps,
        progress_bar=False,
        callback=callback,
    )

    base = output_directory / model_name
    model.save(str(base))
    model.save_replay_buffer(str(base.with_suffix(".replay_buffer.pkl")))
    model_path = base.with_suffix(".zip")
    config_mapping = asdict(config)
    config_path = base.with_suffix(".config.json")
    config_path.write_text(
        json.dumps(config_mapping, indent=2), encoding="utf-8"
    )
    metadata = ModelMetadata.create(
        model_path=model_path,
        config=config_mapping,
        observation_contract_version=OBSERVATION_CONTRACT_VERSION,
        observation_profile=config.observation_profile,
        action_contract_version=ACTION_CONTRACT_VERSION,
        action_profile=config.action_profile,
    )
    metadata_path = base.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata.to_dict(), indent=2), encoding="utf-8"
    )
    training = {
        "training_profile": "paired_macro_transition_sac_v1",
        "policy_seed": policy_seed,
        "training_data_seed": training_data_seed,
        "total_macro_timesteps": total_macro_timesteps,
        "action_horizon_seconds": 1.5,
        "physical_outer_steps_per_macro_transition": repeat_steps,
        "micro_discount_gamma": config.reward_discount_gamma,
        "macro_discount_gamma": macro_gamma,
        "episode_seconds": config.episode_seconds,
        "macro_steps_per_episode": config.max_steps // repeat_steps,
        "learning_rate": 1e-4,
        "batch_size": 128,
        "gradient_steps": 1,
        "ent_coef": 0.01,
        "target_entropy": -1.0,
        "replay_prefill_transitions": prefill_steps,
        "replay_prefill_scenario_count": prefill_scenario_count,
        "replay_buffer_capacity": replay_capacity,
        "reward_action_smoothness_weight": (
            config.reward_action_smoothness_weight
        ),
    }
    training_path = base.with_suffix(".training.json")
    training_path.write_text(json.dumps(training, indent=2), encoding="utf-8")
    environment.close()
    return MacroTrainingResult(
        model_path=model_path,
        metadata_path=metadata_path,
        training_path=training_path,
        replay_prefill_path=prefill_path,
    )
