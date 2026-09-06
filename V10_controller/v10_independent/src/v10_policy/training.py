"""Stable-Baselines3 SAC training entry point for V10."""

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

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)

from .controllers import (
    ConstantResidualController,
    FixedController,
)
from .behavior_training_env import BehaviorPatientScenarioEnv
from .model_metadata import ModelMetadata
from .scenarios import ability_engagement_factorial_scenarios


@dataclass(frozen=True)
class TrainingResult:
    model_path: Path
    metadata_path: Path
    monitor_path: Path
    total_timesteps: int
    seed: int
    training_data_seed: int
    replay_prefill_report_path: Path | None


@dataclass(frozen=True)
class ReplayPrefillResult:
    requested_steps: int
    added_steps: int
    source_counts: dict[str, int]
    scenario_counts: dict[str, int]
    constant_residual_counts: dict[str, int]
    constant_boundary_steps: int
    constant_boundary_fraction: float
    constant_settling_seconds: float
    constant_settling_steps_per_rollout: int
    constant_settling_transitions_discarded: int
    constant_max_post_settling_action_error: float
    constant_action_correlation: list[list[float]]
    constant_normalized_bin_counts: dict[str, list[int]]
    mean_reward: float
    minimum_reward: float
    maximum_reward: float
    action_minimum: list[float]
    action_maximum: list[float]
    replay_buffer_capacity: int
    replay_buffer_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedBranchReplayPrefillResult:
    requested_steps: int
    added_steps: int
    source_counts: dict[str, int]
    scenario_counts: dict[str, int]
    branch_residual_counts: dict[str, int]
    branch_error_bin_counts: dict[str, list[int]]
    branch_group_count: int
    branch_checkpoint_seconds: float
    branch_checkpoint_steps: int
    branch_horizon_seconds: float
    branch_horizon_steps: int
    paired_initial_observations: bool
    paired_exogenous_random_streams: bool
    mean_reward: float
    minimum_reward: float
    maximum_reward: float
    action_minimum: list[float]
    action_maximum: list[float]
    replay_buffer_capacity: int
    replay_buffer_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SACTrainingConfig:
    learning_rate: float = 3e-4
    batch_size: int = 128
    tau: float = 0.005
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1
    ent_coef: str | float = "auto"
    target_entropy: str | float = "auto"
    net_arch: tuple[int, ...] = (128, 128)
    replay_prefill_steps: int = 0
    replay_prefill_settling_seconds: float = 0.0
    replay_prefill_mode: str = "constant_rollout"
    replay_branch_checkpoint_seconds: float = 2.0
    replay_branch_horizon_seconds: float = 4.0

    @classmethod
    def from_profile(cls, profile: str) -> "SACTrainingConfig":
        if profile == "default":
            return cls()
        if profile == "faster_low_entropy":
            return cls(
                learning_rate=1e-3,
                gradient_steps=2,
                ent_coef="auto_0.1",
                target_entropy=-1.0,
            )
        if profile == "intensive_low_entropy":
            return cls(
                learning_rate=5e-4,
                gradient_steps=4,
                ent_coef="auto_0.1",
                target_entropy=-1.0,
            )
        if profile == "fixed_minimum_entropy":
            return cls(
                learning_rate=5e-4,
                gradient_steps=4,
                ent_coef=0.01,
                target_entropy=-1.0,
            )
        if profile == "structured_prefill_sac":
            return cls(
                learning_rate=1e-4,
                gradient_steps=1,
                ent_coef=0.01,
                target_entropy=-1.0,
                replay_prefill_steps=5_000,
                replay_prefill_settling_seconds=0.5,
            )
        if profile == "paired_branch_prefill_sac":
            return cls(
                learning_rate=1e-4,
                gradient_steps=1,
                ent_coef=0.01,
                target_entropy=-1.0,
                replay_prefill_steps=8_000,
                replay_prefill_mode="paired_branch",
                replay_branch_checkpoint_seconds=2.0,
                replay_branch_horizon_seconds=4.0,
            )
        raise ValueError(f"unknown SAC training profile: {profile}")


def _stratified_constant_residual_actions(
    action_contract: ActionContract,
    *,
    seed: int,
    interior_count: int = 12,
) -> tuple[tuple[np.ndarray, bool], ...]:
    """Create independent interior actions plus a small balanced boundary set."""

    if action_contract.dimension not in (1, 2, 3):
        raise ValueError(
            "structured replay supports K, K/D, and K/D/M actions"
        )
    if interior_count < 4:
        raise ValueError("interior_count must be at least four")

    if action_contract.dimension == 1:
        interior_residuals = tuple(
            np.asarray((delta_k,), dtype=np.float64)
            for delta_k in (-0.30, -0.10, 0.0, 0.20, 0.40, 0.60)
        )
        boundary_normalized = np.asarray([(-1.0,), (1.0,)], dtype=np.float64)
        return tuple((action, False) for action in interior_residuals) + tuple(
            (
                action_contract.normalized_to_residual(action),
                True,
            )
            for action in boundary_normalized
        )

    if action_contract.dimension == 2:
        # Fixed Cartesian coverage makes the identifiable K/D experiment
        # identical across policy seeds and includes the calibrated
        # moderate-assistance region (delta K=0.4, delta D=0.2).
        interior_residuals = tuple(
            np.asarray((delta_k, delta_d), dtype=np.float64)
            for delta_k in (-0.30, -0.10, 0.0, 0.40)
            for delta_d in (-0.10, -0.05, 0.0, 0.20)
        )
        boundary_normalized = np.asarray(
            [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)],
            dtype=np.float64,
        )
        return tuple((action, False) for action in interior_residuals) + tuple(
            (
                action_contract.normalized_to_residual(action),
                True,
            )
            for action in boundary_normalized
        )

    rng = np.random.default_rng(seed)
    strata = -0.8 + 1.6 * (
        (np.arange(interior_count, dtype=np.float64) + 0.5)
        / interior_count
    )
    best_normalized: np.ndarray | None = None
    best_score = np.inf
    for _ in range(2_000):
        candidate = np.column_stack(
            [
                rng.permutation(strata)
                for _ in range(action_contract.dimension)
            ]
        )
        correlation = np.corrcoef(candidate, rowvar=False)
        off_diagonal = correlation - np.eye(action_contract.dimension)
        score = float(np.max(np.abs(off_diagonal)))
        if score < best_score:
            best_normalized = candidate
            best_score = score
        if score <= 0.05:
            break
    if best_normalized is None:
        raise RuntimeError("failed to construct stratified residual actions")

    # A balanced corner subset exposes the critic to both limits without
    # making any pair of action dimensions move together systematically.
    boundary_normalized = np.asarray(
        [
            (-1.0, -1.0, 1.0),
            (-1.0, 1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, 1.0),
        ],
        dtype=np.float64,
    )

    interior = tuple(
        (action_contract.normalized_to_residual(action), False)
        for action in best_normalized
    )
    boundary = tuple(
        (action_contract.normalized_to_residual(action), True)
        for action in boundary_normalized
    )
    return interior + boundary


def _balanced_unit_counts(
    total: int,
    unit_count: int,
    *,
    offset: int = 0,
) -> list[int]:
    base, remainder = divmod(total, unit_count)
    counts = [base] * unit_count
    for index in range(remainder):
        counts[(offset + index) % unit_count] += 1
    return counts


def _required_replay_buffer_capacity(
    *,
    total_timesteps: int,
    replay_prefill_steps: int,
) -> int:
    """Retain all declared prefill and online transitions for one run."""

    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    if replay_prefill_steps < 0:
        raise ValueError("replay_prefill_steps must be non-negative")
    return max(10_000, total_timesteps + replay_prefill_steps)


def prefill_sac_replay_buffer(
    *,
    model: SAC,
    env_config: V10EnvConfig,
    steps: int,
    seed: int,
    settling_seconds: float = 0.5,
) -> ReplayPrefillResult:
    """Fill SAC replay with fixed and constant-residual transitions."""

    if steps <= 0:
        raise ValueError("replay prefill steps must be positive")
    if model.replay_buffer is None:
        raise ValueError("SAC replay buffer is not initialized")
    if not np.isfinite(settling_seconds) or settling_seconds < 0.0:
        raise ValueError("replay settling time must be finite and non-negative")
    settling_steps = int(round(settling_seconds / env_config.outer_dt))
    if settling_steps >= int(round(env_config.episode_seconds / env_config.outer_dt)):
        raise ValueError("replay settling time must be shorter than an episode")

    source_names = ("fixed", "constant_stratified")
    base_quota, remainder = divmod(steps, len(source_names))
    quotas = {
        name: base_quota + int(index < remainder)
        for index, name in enumerate(source_names)
    }
    source_counts = {name: 0 for name in source_names}
    scenarios = ability_engagement_factorial_scenarios()
    scenario_counts = {scenario.name: 0 for scenario in scenarios}
    rewards: list[float] = []
    actions: list[np.ndarray] = []
    action_contract = ActionContract(env_config.action_profile)
    residual_plan = _stratified_constant_residual_actions(
        action_contract,
        seed=seed,
    )
    residual_keys = {
        tuple(residual.tolist()): "/".join(
            f"{value:+.3f}" for value in residual
        )
        for residual, _ in residual_plan
    }
    constant_residual_counts = {
        key: 0 for key in residual_keys.values()
    }

    constant_actions: list[np.ndarray] = []
    constant_boundary_steps = 0
    constant_settling_transitions_discarded = 0
    constant_post_settling_action_errors: list[float] = []
    scenario_offset = 0
    for source_index, source_name in enumerate(source_names):
        units: list[tuple[Any, np.ndarray | None, bool, int]] = []
        if source_name == "constant_stratified":
            boundary_quota = int(round(0.08 * quotas[source_name]))
            interior_quota = quotas[source_name] - boundary_quota
            for boundary, group_quota in (
                (False, interior_quota),
                (True, boundary_quota),
            ):
                group_actions = [
                    residual
                    for residual, is_boundary in residual_plan
                    if is_boundary is boundary
                ]
                scenario_quotas = _balanced_unit_counts(
                    group_quota,
                    len(scenarios),
                    offset=scenario_offset,
                )
                scenario_offset = (
                    scenario_offset + group_quota % len(scenarios)
                ) % len(scenarios)
                for scenario_index, (scenario, scenario_quota) in enumerate(
                    zip(scenarios, scenario_quotas, strict=True)
                ):
                    action_counts = _balanced_unit_counts(
                        scenario_quota,
                        len(group_actions),
                        offset=scenario_index,
                    )
                    units.extend(
                        (scenario, residual, boundary, count)
                        for residual, count in zip(
                            group_actions, action_counts, strict=True
                        )
                    )
        else:
            counts = _balanced_unit_counts(
                quotas[source_name],
                len(scenarios),
                offset=scenario_offset,
            )
            scenario_offset = (
                scenario_offset + quotas[source_name] % len(scenarios)
            ) % len(scenarios)
            units = [
                (scenario, None, False, count)
                for scenario, count in zip(scenarios, counts, strict=True)
            ]
        for unit_index, (scenario, residual, is_boundary, target_count) in enumerate(units):
            if target_count == 0:
                continue
            collected = 0
            episode_index = 0
            while collected < target_count:
                episode_seed = (
                    int(seed) * 1_000_000
                    + source_index * 100_000
                    + unit_index * 100
                    + episode_index
                )
                env = V10AssistEnv(env_config, seed=episode_seed)
                if source_name == "fixed":
                    controller = FixedController(
                        env.action_contract.dimension
                    )
                else:
                    controller = ConstantResidualController(
                        env.action_contract,
                        residual,
                        name="constant_stratified",
                    )
                controller.reset()
                observation, info = env.reset(
                    seed=episode_seed,
                    options=scenario.reset_options(),
                )
                settling_completed = True
                if residual is not None:
                    for _ in range(settling_steps):
                        warmup_action = np.asarray(
                            controller.predict(observation, info),
                            dtype=np.float32,
                        )
                        (
                            observation,
                            _,
                            warmup_terminated,
                            warmup_truncated,
                            info,
                        ) = env.step(warmup_action)
                        constant_settling_transitions_discarded += 1
                        if warmup_terminated or warmup_truncated:
                            settling_completed = False
                            break
                    if settling_completed and settling_steps > 0:
                        applied_residual = np.asarray(
                            info["policy_action"], dtype=np.float64
                        )
                        constant_post_settling_action_errors.append(
                            float(np.max(np.abs(applied_residual - residual)))
                        )
                if not settling_completed:
                    env.close()
                    episode_index += 1
                    continue
                while collected < target_count:
                    action = np.asarray(
                        controller.predict(observation, info),
                        dtype=np.float32,
                    )
                    (
                        next_observation,
                        reward,
                        terminated,
                        truncated,
                        next_info,
                    ) = env.step(action)
                    done = bool(terminated or truncated)
                    replay_info = {
                        "TimeLimit.truncated": bool(
                            truncated and not terminated
                        )
                    }
                    model.replay_buffer.add(
                        observation.reshape(1, -1),
                        next_observation.reshape(1, -1),
                        action.reshape(1, -1),
                        np.asarray([reward], dtype=np.float32),
                        np.asarray([done], dtype=np.float32),
                        [replay_info],
                    )
                    source_counts[source_name] += 1
                    scenario_counts[scenario.name] += 1
                    if residual is not None:
                        residual_key = residual_keys[
                            tuple(residual.tolist())
                        ]
                        constant_residual_counts[residual_key] += 1
                        constant_actions.append(action.astype(np.float64))
                        constant_boundary_steps += int(is_boundary)
                    rewards.append(float(reward))
                    actions.append(action.astype(np.float64))
                    collected += 1
                    observation, info = next_observation, next_info
                    if done:
                        break
                env.close()
                episode_index += 1

    action_array = np.vstack(actions)
    constant_action_array = np.vstack(constant_actions)
    constant_correlation = (
        np.asarray([[1.0]], dtype=np.float64)
        if action_contract.dimension == 1
        else np.corrcoef(constant_action_array, rowvar=False)
    )
    bin_edges = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0])
    bin_counts = {
        name: np.histogram(
            constant_action_array[:, index], bins=bin_edges
        )[0].astype(int).tolist()
        for index, name in enumerate(action_contract.order)
    }
    return ReplayPrefillResult(
        requested_steps=steps,
        added_steps=sum(source_counts.values()),
        source_counts=source_counts,
        scenario_counts=scenario_counts,
        constant_residual_counts=constant_residual_counts,
        constant_boundary_steps=constant_boundary_steps,
        constant_boundary_fraction=(
            constant_boundary_steps / source_counts["constant_stratified"]
        ),
        constant_settling_seconds=settling_seconds,
        constant_settling_steps_per_rollout=settling_steps,
        constant_settling_transitions_discarded=(
            constant_settling_transitions_discarded
        ),
        constant_max_post_settling_action_error=max(
            constant_post_settling_action_errors,
            default=0.0,
        ),
        constant_action_correlation=constant_correlation.tolist(),
        constant_normalized_bin_counts=bin_counts,
        mean_reward=float(np.mean(rewards)),
        minimum_reward=float(np.min(rewards)),
        maximum_reward=float(np.max(rewards)),
        action_minimum=np.min(action_array, axis=0).tolist(),
        action_maximum=np.max(action_array, axis=0).tolist(),
        replay_buffer_capacity=int(model.replay_buffer.buffer_size),
        replay_buffer_size=int(model.replay_buffer.size()),
    )


def prefill_paired_branch_replay_buffer(
    *,
    model: SAC,
    env_config: V10EnvConfig,
    steps: int,
    seed: int,
    checkpoint_seconds: float = 2.0,
    branch_horizon_seconds: float = 4.0,
) -> PairedBranchReplayPrefillResult:
    """Collect matched action branches from identical simulated states.

    Each branch shares the patient, plant, task, observation history, and
    random-generator state at the intervention checkpoint. Only the commanded
    stiffness residual differs during the subsequent physical response.
    """

    if steps <= 0:
        raise ValueError("replay prefill steps must be positive")
    if model.replay_buffer is None:
        raise ValueError("SAC replay buffer is not initialized")
    if not np.isfinite(checkpoint_seconds) or checkpoint_seconds < 0.0:
        raise ValueError("branch checkpoint must be finite and non-negative")
    if not np.isfinite(branch_horizon_seconds) or branch_horizon_seconds <= 0.0:
        raise ValueError("branch horizon must be finite and positive")

    checkpoint_steps = int(round(checkpoint_seconds / env_config.outer_dt))
    horizon_steps = int(round(branch_horizon_seconds / env_config.outer_dt))
    episode_steps = int(round(env_config.episode_seconds / env_config.outer_dt))
    if checkpoint_steps + horizon_steps > episode_steps:
        raise ValueError("branch checkpoint plus horizon exceeds the episode")

    action_contract = ActionContract(env_config.action_profile)
    if action_contract.dimension != 1:
        raise ValueError(
            "paired branch replay currently requires the one-dimensional "
            "K action profile"
        )
    residual_grid = action_contract.calibration_residual_grid
    residuals = tuple(
        np.asarray((delta_k,), dtype=np.float64)
        for delta_k in residual_grid
    )
    residual_keys = tuple(f"{residual[0]:+.3f}" for residual in residuals)

    branch_unit_steps = len(residuals) * horizon_steps
    target_branch_steps = int(np.floor(0.90 * steps))
    branch_group_count = target_branch_steps // branch_unit_steps
    if branch_group_count <= 0:
        raise ValueError(
            "replay prefill is too small for one complete paired branch group"
        )
    branch_steps = branch_group_count * branch_unit_steps
    fixed_steps = steps - branch_steps

    source_counts = {"fixed": 0, "paired_branches": 0}
    scenarios = ability_engagement_factorial_scenarios()
    scenario_counts = {scenario.name: 0 for scenario in scenarios}
    branch_residual_counts = {key: 0 for key in residual_keys}
    branch_error_values = {key: [] for key in residual_keys}
    rewards: list[float] = []
    actions: list[np.ndarray] = []

    def add_transition(
        observation: np.ndarray,
        next_observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> None:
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
        rewards.append(float(reward))
        actions.append(action.astype(np.float64))

    fixed_counts = _balanced_unit_counts(fixed_steps, len(scenarios))
    for scenario_index, (scenario, target_count) in enumerate(
        zip(scenarios, fixed_counts, strict=True)
    ):
        collected = 0
        episode_index = 0
        while collected < target_count:
            episode_seed = (
                int(seed) * 1_000_000
                + 700_000
                + scenario_index * 1_000
                + episode_index
            )
            env = V10AssistEnv(env_config, seed=episode_seed)
            observation, info = env.reset(
                seed=episode_seed,
                options=scenario.reset_options(),
            )
            fixed_action = np.zeros(action_contract.dimension, dtype=np.float32)
            while collected < target_count:
                (
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    next_info,
                ) = env.step(fixed_action)
                add_transition(
                    observation,
                    next_observation,
                    fixed_action,
                    reward,
                    terminated,
                    truncated,
                )
                source_counts["fixed"] += 1
                scenario_counts[scenario.name] += 1
                collected += 1
                observation, info = next_observation, next_info
                if terminated or truncated:
                    break
            env.close()
            episode_index += 1

    probe_env = V10AssistEnv(env_config, seed=seed)
    error_index = probe_env.observation_contract.order.index("e_norm")
    probe_env.close()
    for group_index in range(branch_group_count):
        scenario = scenarios[group_index % len(scenarios)]
        episode_seed = int(seed) * 1_000_000 + 800_000 + group_index
        base_env = V10AssistEnv(env_config, seed=episode_seed)
        observation, info = base_env.reset(
            seed=episode_seed,
            options=scenario.reset_options(),
        )
        fixed_action = np.zeros(action_contract.dimension, dtype=np.float32)
        for _ in range(checkpoint_steps):
            observation, _, terminated, truncated, info = base_env.step(
                fixed_action
            )
            if terminated or truncated:
                base_env.close()
                raise RuntimeError("paired branch warmup ended before checkpoint")

        initial_observations: list[np.ndarray] = []
        for residual_key, residual in zip(
            residual_keys,
            residuals,
            strict=True,
        ):
            branch_env = copy.deepcopy(base_env)
            branch_observation = observation.copy()
            branch_info = copy.deepcopy(info)
            initial_observations.append(branch_observation.copy())
            controller = ConstantResidualController(
                branch_env.action_contract,
                residual,
                name="paired_branch",
            )
            controller.reset()
            for _ in range(horizon_steps):
                action = np.asarray(
                    controller.predict(branch_observation, branch_info),
                    dtype=np.float32,
                )
                branch_error_values[residual_key].append(
                    float(branch_observation[error_index])
                )
                (
                    next_observation,
                    reward,
                    terminated,
                    truncated,
                    next_info,
                ) = branch_env.step(action)
                add_transition(
                    branch_observation,
                    next_observation,
                    action,
                    reward,
                    terminated,
                    truncated,
                )
                source_counts["paired_branches"] += 1
                scenario_counts[scenario.name] += 1
                branch_residual_counts[residual_key] += 1
                branch_observation, branch_info = next_observation, next_info
                if terminated or truncated:
                    raise RuntimeError(
                        "paired branch ended before its declared horizon"
                    )
            branch_env.close()
        base_env.close()
        if not all(
            np.array_equal(initial_observations[0], candidate)
            for candidate in initial_observations[1:]
        ):
            raise RuntimeError("paired branches did not share an initial state")

    action_array = np.vstack(actions)
    error_bin_edges = np.asarray([0.0, 0.33, 0.66, 1.000001])
    branch_error_bin_counts = {
        key: np.histogram(values, bins=error_bin_edges)[0].astype(int).tolist()
        for key, values in branch_error_values.items()
    }
    return PairedBranchReplayPrefillResult(
        requested_steps=steps,
        added_steps=sum(source_counts.values()),
        source_counts=source_counts,
        scenario_counts=scenario_counts,
        branch_residual_counts=branch_residual_counts,
        branch_error_bin_counts=branch_error_bin_counts,
        branch_group_count=branch_group_count,
        branch_checkpoint_seconds=checkpoint_seconds,
        branch_checkpoint_steps=checkpoint_steps,
        branch_horizon_seconds=branch_horizon_seconds,
        branch_horizon_steps=horizon_steps,
        paired_initial_observations=True,
        paired_exogenous_random_streams=True,
        mean_reward=float(np.mean(rewards)),
        minimum_reward=float(np.min(rewards)),
        maximum_reward=float(np.max(rewards)),
        action_minimum=np.min(action_array, axis=0).tolist(),
        action_maximum=np.max(action_array, axis=0).tolist(),
        replay_buffer_capacity=int(model.replay_buffer.buffer_size),
        replay_buffer_size=int(model.replay_buffer.size()),
    )


def train_sac(
    *,
    env_config: V10EnvConfig,
    total_timesteps: int,
    seed: int,
    training_data_seed: int | None = None,
    output_directory: str | Path,
    model_name: str = "v10_sac",
    training_config: SACTrainingConfig | None = None,
    device: str = "cpu",
    verbose: int = 1,
) -> TrainingResult:
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    output = Path(output_directory)
    train_cfg = training_config or SACTrainingConfig()
    if not np.isclose(
            env_config.reward_discount_gamma,
            train_cfg.gamma,
            rtol=0.0,
            atol=1e-12,
        ):
        raise ValueError(
            "environment reward discount must equal the SAC discount gamma"
        )
    resolved_data_seed = (
        int(seed) if training_data_seed is None else int(training_data_seed)
    )
    if train_cfg.replay_prefill_steps < 0:
        raise ValueError("replay_prefill_steps must be non-negative")
    if train_cfg.replay_prefill_mode not in (
        "constant_rollout",
        "paired_branch",
    ):
        raise ValueError(
            f"unknown replay prefill mode: {train_cfg.replay_prefill_mode}"
        )
    if train_cfg.replay_prefill_settling_seconds < 0.0:
        raise ValueError(
            "replay_prefill_settling_seconds must be non-negative"
        )
    output.mkdir(parents=True, exist_ok=True)
    monitor_path = output / "monitor.csv"
    env = Monitor(
        BehaviorPatientScenarioEnv(
            env_config,
            scheduler_seed=resolved_data_seed,
            allowed_gaze_trials=set(range(48)),
        ),
        filename=str(monitor_path),
        info_keywords=(
            "r_tracking",
            "r_robot_contribution",
            "r_action_smoothness",
            "episode_initial_ability",
            "episode_behavior_profile",
            "low_participation_recruitment_fraction",
            "trajectory_period_seconds",
            "initial_phase_rad",
            "training_scenario_id",
            "training_scenario_group_id",
            "training_schedule_epoch",
            "training_episode_index",
            "training_gaze_source_sequence_index",
        ),
    )
    learning_starts = (
        0
        if train_cfg.replay_prefill_steps > 0
        else min(500, max(100, total_timesteps // 10))
    )
    replay_buffer_capacity = _required_replay_buffer_capacity(
        total_timesteps=total_timesteps,
        replay_prefill_steps=train_cfg.replay_prefill_steps,
    )
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=train_cfg.learning_rate,
        buffer_size=replay_buffer_capacity,
        learning_starts=learning_starts,
        batch_size=train_cfg.batch_size,
        tau=train_cfg.tau,
        gamma=train_cfg.gamma,
        train_freq=train_cfg.train_freq,
        gradient_steps=train_cfg.gradient_steps,
        ent_coef=train_cfg.ent_coef,
        target_entropy=train_cfg.target_entropy,
        policy_kwargs={"net_arch": list(train_cfg.net_arch)},
        seed=seed,
        device=device,
        verbose=verbose,
        tensorboard_log=None,
    )
    replay_prefill_report_path: Path | None = None
    if train_cfg.replay_prefill_steps > 0:
        if train_cfg.replay_prefill_mode == "paired_branch":
            replay_prefill_result = prefill_paired_branch_replay_buffer(
                model=model,
                env_config=env_config,
                steps=train_cfg.replay_prefill_steps,
                seed=resolved_data_seed,
                checkpoint_seconds=(
                    train_cfg.replay_branch_checkpoint_seconds
                ),
                branch_horizon_seconds=(
                    train_cfg.replay_branch_horizon_seconds
                ),
            )
        else:
            replay_prefill_result = prefill_sac_replay_buffer(
                model=model,
                env_config=env_config,
                steps=train_cfg.replay_prefill_steps,
                seed=resolved_data_seed,
                settling_seconds=train_cfg.replay_prefill_settling_seconds,
            )
        replay_prefill_report_path = output / (
            f"{model_name}.replay_prefill.json"
        )
        replay_prefill_report_path.write_text(
            json.dumps(
                replay_prefill_result.to_dict(),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    checkpoint_directory = output / "checkpoints"
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_callback = CheckpointCallback(
        save_freq=max(5_000, total_timesteps // 4),
        save_path=str(checkpoint_directory),
        name_prefix=model_name,
        save_replay_buffer=True,
        save_vecnormalize=False,
    )
    model.get_env().seed(resolved_data_seed)
    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=False,
        callback=checkpoint_callback,
    )
    model_base = output / model_name
    model.save(str(model_base))
    model.save_replay_buffer(
        str(output / f"{model_name}.replay_buffer.pkl")
    )
    model_path = model_base.with_suffix(".zip")
    config_mapping: dict[str, Any] = asdict(env_config)
    metadata = ModelMetadata.create(
        model_path=model_path,
        config=config_mapping,
        observation_contract_version=OBSERVATION_CONTRACT_VERSION,
        observation_profile=env_config.observation_profile,
        action_contract_version=ACTION_CONTRACT_VERSION,
        action_profile=env_config.action_profile,
    )
    metadata_path = output / f"{model_name}.metadata.json"
    metadata_path.write_text(
        json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / f"{model_name}.config.json").write_text(
        json.dumps(config_mapping, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    training_mapping = asdict(train_cfg)
    training_mapping["policy_seed"] = int(seed)
    training_mapping["training_data_seed"] = resolved_data_seed
    training_mapping["replay_buffer_capacity"] = replay_buffer_capacity
    (output / f"{model_name}.training.json").write_text(
        json.dumps(training_mapping, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    env.close()
    return TrainingResult(
        model_path=model_path,
        metadata_path=metadata_path,
        monitor_path=monitor_path,
        total_timesteps=total_timesteps,
        seed=seed,
        training_data_seed=resolved_data_seed,
        replay_prefill_report_path=replay_prefill_report_path,
    )
