"""Paired macro-response data and supervised SAC critic initialization."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import SAC

from v10_bridge.action_contract import ActionContract
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_env.macro_action import DiscountedActionRepeatWrapper

from .scenarios import (
    ATTENTION_LEVELS,
    ENGAGEMENT_LEVELS,
    ability_engagement_attention_factorial_scenarios,
)


@dataclass(frozen=True)
class PairedResponseDataset:
    observations: np.ndarray
    normalized_actions: np.ndarray
    macro_returns: np.ndarray
    scenario_names: tuple[str, ...]
    episode_seeds: np.ndarray
    simulation_seeds: np.ndarray
    group_indices: np.ndarray
    abilities: np.ndarray
    engagement_levels: np.ndarray
    attention_levels: np.ndarray
    residual_actions: np.ndarray
    checkpoint_wait_seconds: np.ndarray
    checkpoint_time_seconds: np.ndarray
    checkpoint_gaze_relative_error: np.ndarray
    checkpoint_gaze_deviated: np.ndarray

    @property
    def sample_count(self) -> int:
        return len(self.macro_returns)


def save_paired_response_dataset(
    dataset: PairedResponseDataset,
    path: str | Path,
) -> None:
    """Persist paired response data without pickle-backed object arrays."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        observations=dataset.observations,
        normalized_actions=dataset.normalized_actions,
        macro_returns=dataset.macro_returns,
        scenario_names=np.asarray(dataset.scenario_names, dtype=np.str_),
        episode_seeds=dataset.episode_seeds,
        simulation_seeds=dataset.simulation_seeds,
        group_indices=dataset.group_indices,
        abilities=dataset.abilities,
        engagement_levels=dataset.engagement_levels,
        attention_levels=dataset.attention_levels,
        residual_actions=dataset.residual_actions,
        checkpoint_wait_seconds=dataset.checkpoint_wait_seconds,
        checkpoint_time_seconds=dataset.checkpoint_time_seconds,
        checkpoint_gaze_relative_error=dataset.checkpoint_gaze_relative_error,
        checkpoint_gaze_deviated=dataset.checkpoint_gaze_deviated,
    )


def load_paired_response_dataset(
    path: str | Path,
) -> PairedResponseDataset:
    """Load a dataset written by :func:`save_paired_response_dataset`."""

    with np.load(Path(path), allow_pickle=False) as payload:
        simulation_seeds = (
            payload["simulation_seeds"].astype(np.int64)
            if "simulation_seeds" in payload.files
            else payload["episode_seeds"].astype(np.int64)
        )
        checkpoint_time_seconds = (
            payload["checkpoint_time_seconds"].astype(np.float32)
            if "checkpoint_time_seconds" in payload.files
            else payload["checkpoint_wait_seconds"].astype(np.float32)
        )
        checkpoint_gaze_relative_error = (
            payload["checkpoint_gaze_relative_error"].astype(np.float32)
            if "checkpoint_gaze_relative_error" in payload.files
            else np.full(
                payload["macro_returns"].shape,
                np.nan,
                dtype=np.float32,
            )
        )
        checkpoint_gaze_deviated = (
            payload["checkpoint_gaze_deviated"].astype(np.bool_)
            if "checkpoint_gaze_deviated" in payload.files
            else np.zeros(payload["macro_returns"].shape, dtype=np.bool_)
        )
        return PairedResponseDataset(
            observations=payload["observations"].astype(np.float32),
            normalized_actions=payload["normalized_actions"].astype(
                np.float32
            ),
            macro_returns=payload["macro_returns"].astype(np.float32),
            scenario_names=tuple(str(value) for value in payload["scenario_names"]),
            episode_seeds=payload["episode_seeds"].astype(np.int64),
            simulation_seeds=simulation_seeds,
            group_indices=payload["group_indices"].astype(np.int64),
            abilities=payload["abilities"].astype(np.float32),
            engagement_levels=payload["engagement_levels"].astype(np.float32),
            attention_levels=payload["attention_levels"].astype(np.float32),
            residual_actions=payload["residual_actions"].astype(np.float32),
            checkpoint_wait_seconds=payload[
                "checkpoint_wait_seconds"
            ].astype(np.float32),
            checkpoint_time_seconds=checkpoint_time_seconds,
            checkpoint_gaze_relative_error=checkpoint_gaze_relative_error,
            checkpoint_gaze_deviated=checkpoint_gaze_deviated,
        )


def concatenate_paired_response_datasets(
    *datasets: PairedResponseDataset,
) -> PairedResponseDataset:
    """Concatenate compatible paired datasets along their sample axis."""

    if not datasets:
        raise ValueError("at least one paired dataset is required")
    return PairedResponseDataset(
        observations=np.concatenate([d.observations for d in datasets]),
        normalized_actions=np.concatenate(
            [d.normalized_actions for d in datasets]
        ),
        macro_returns=np.concatenate([d.macro_returns for d in datasets]),
        scenario_names=tuple(
            name for dataset in datasets for name in dataset.scenario_names
        ),
        episode_seeds=np.concatenate([d.episode_seeds for d in datasets]),
        simulation_seeds=np.concatenate(
            [d.simulation_seeds for d in datasets]
        ),
        group_indices=np.concatenate([d.group_indices for d in datasets]),
        abilities=np.concatenate([d.abilities for d in datasets]),
        engagement_levels=np.concatenate(
            [d.engagement_levels for d in datasets]
        ),
        attention_levels=np.concatenate(
            [d.attention_levels for d in datasets]
        ),
        residual_actions=np.concatenate(
            [d.residual_actions for d in datasets]
        ),
        checkpoint_wait_seconds=np.concatenate(
            [d.checkpoint_wait_seconds for d in datasets]
        ),
        checkpoint_time_seconds=np.concatenate(
            [d.checkpoint_time_seconds for d in datasets]
        ),
        checkpoint_gaze_relative_error=np.concatenate(
            [d.checkpoint_gaze_relative_error for d in datasets]
        ),
        checkpoint_gaze_deviated=np.concatenate(
            [d.checkpoint_gaze_deviated for d in datasets]
        ),
    )


def collect_paired_response_dataset(
    *,
    config: V10EnvConfig,
    groups_per_scenario: int,
    seed: int,
    warmup_seconds: float = 4.0,
    warmup_jitter_seconds: float = 2.0,
    group_index_offset: int = 0,
) -> PairedResponseDataset:
    """Collect paired actions from each factorized patient state."""

    if groups_per_scenario <= 0:
        raise ValueError("groups_per_scenario must be positive")
    if group_index_offset < 0:
        raise ValueError("group_index_offset must be non-negative")
    if warmup_seconds < 0.0 or warmup_jitter_seconds < 0.0:
        raise ValueError("warmup durations must be non-negative")
    contract = ActionContract(config.action_profile)
    if contract.dimension != 1:
        raise ValueError("paired critic data require the one-dimensional K profile")
    repeat_steps = int(round(1.5 / config.outer_dt))
    warmup_steps = int(round(warmup_seconds / config.outer_dt))
    residual_values = contract.calibration_residual_grid
    normalized_actions = tuple(
        contract.residual_to_normalized([value]).astype(np.float32)
        for value in residual_values
    )
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    returns: list[float] = []
    names: list[str] = []
    seeds: list[int] = []
    simulation_seeds: list[int] = []
    group_indices: list[int] = []
    abilities: list[float] = []
    engagements: list[float] = []
    attentions: list[float] = []
    residuals: list[float] = []
    waits: list[float] = []
    checkpoint_times: list[float] = []
    gaze_relative_errors: list[float] = []
    gaze_deviated: list[bool] = []

    scenarios = ability_engagement_attention_factorial_scenarios()
    checkpoint_steps_by_group: dict[int, int] = {}
    zero_action = np.zeros(contract.dimension, dtype=np.float32)
    group_indices_to_collect = range(
        group_index_offset,
        group_index_offset + groups_per_scenario,
    )
    for group_index in group_indices_to_collect:
        checkpoint_rng = np.random.default_rng(
            int(seed) * 1_000_000 + 900_000 + group_index
        )
        jitter_steps = int(round(warmup_jitter_seconds / config.outer_dt))
        checkpoint_steps_by_group[group_index] = warmup_steps + int(
            checkpoint_rng.integers(0, jitter_steps + 1)
        )

    for scenario_index, scenario in enumerate(scenarios):
        for group_index in group_indices_to_collect:
            shared_seed = int(seed) * 1_000_000 + group_index
            episode_seed = shared_seed * 100 + scenario_index
            env = V10AssistEnv(config, seed=shared_seed)
            observation, info = env.reset(
                seed=shared_seed,
                options=scenario.reset_options(),
            )
            checkpoint_steps = checkpoint_steps_by_group[group_index]
            for _ in range(checkpoint_steps):
                observation, _, terminated, truncated, info = env.step(
                    zero_action
                )
                if terminated or truncated:
                    env.close()
                    raise RuntimeError("dataset warmup ended before checkpoint")
            wait_steps = checkpoint_steps - warmup_steps
            branch_observations: list[np.ndarray] = []
            for residual, action in zip(
                residual_values,
                normalized_actions,
                strict=True,
            ):
                branch = DiscountedActionRepeatWrapper(
                    copy.deepcopy(env),
                    repeat_steps=repeat_steps,
                    micro_discount_gamma=config.reward_discount_gamma,
                )
                branch_observations.append(observation.copy())
                _, macro_return, terminated, truncated, _ = branch.step(action)
                branch.close()
                if terminated or truncated:
                    env.close()
                    raise RuntimeError("paired response ended before full horizon")
                observations.append(observation.copy())
                actions.append(action.copy())
                returns.append(float(macro_return))
                names.append(scenario.name)
                seeds.append(episode_seed)
                simulation_seeds.append(shared_seed)
                group_indices.append(group_index)
                abilities.append(scenario.ability)
                engagements.append(scenario.engagement_level)
                attentions.append(scenario.attention_level)
                residuals.append(residual)
                waits.append(wait_steps * config.outer_dt)
                checkpoint_times.append(checkpoint_steps * config.outer_dt)
                gaze_relative_errors.append(
                    float(env.last_gaze_sample.relative_error)
                )
                gaze_deviated.append(
                    env.last_gaze_sample.attention_state == "deviated"
                )
            env.close()
            if not all(
                np.array_equal(branch_observations[0], candidate)
                for candidate in branch_observations[1:]
            ):
                raise RuntimeError("paired branches did not share an observation")

    return PairedResponseDataset(
        observations=np.asarray(observations, dtype=np.float32),
        normalized_actions=np.asarray(actions, dtype=np.float32),
        macro_returns=np.asarray(returns, dtype=np.float32),
        scenario_names=tuple(names),
        episode_seeds=np.asarray(seeds, dtype=np.int64),
        simulation_seeds=np.asarray(simulation_seeds, dtype=np.int64),
        group_indices=np.asarray(group_indices, dtype=np.int64),
        abilities=np.asarray(abilities, dtype=np.float32),
        engagement_levels=np.asarray(engagements, dtype=np.float32),
        attention_levels=np.asarray(attentions, dtype=np.float32),
        residual_actions=np.asarray(residuals, dtype=np.float32),
        checkpoint_wait_seconds=np.asarray(waits, dtype=np.float32),
        checkpoint_time_seconds=np.asarray(
            checkpoint_times,
            dtype=np.float32,
        ),
        checkpoint_gaze_relative_error=np.asarray(
            gaze_relative_errors,
            dtype=np.float32,
        ),
        checkpoint_gaze_deviated=np.asarray(
            gaze_deviated,
            dtype=np.bool_,
        ),
    )


def pretrain_sac_critic(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
    gradient_steps: int,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit both critics to paired macro returns with actor frozen."""

    if gradient_steps <= 0 or batch_size <= 0:
        raise ValueError("gradient_steps and batch_size must be positive")
    target_mean = float(np.mean(dataset.macro_returns))
    target_std = float(np.std(dataset.macro_returns))
    if target_std <= 1e-8:
        raise ValueError("macro returns need non-zero variance")
    observations = torch.as_tensor(
        dataset.observations,
        dtype=torch.float32,
        device=model.device,
    )
    actions = torch.as_tensor(
        dataset.normalized_actions,
        dtype=torch.float32,
        device=model.device,
    )
    standardized_targets = torch.as_tensor(
        (dataset.macro_returns - target_mean) / target_std,
        dtype=torch.float32,
        device=model.device,
    ).reshape(-1, 1)
    group_indices = []
    paired_action_count: int | None = None
    for episode_seed in np.unique(dataset.episode_seeds):
        indices = np.flatnonzero(dataset.episode_seeds == episode_seed)
        if paired_action_count is None:
            paired_action_count = len(indices)
        if len(indices) != paired_action_count:
            raise ValueError("all paired states must contain the same action count")
        order = np.argsort(dataset.residual_actions[indices])
        group_indices.append(indices[order])
    grouped_indices = np.asarray(group_indices, dtype=np.int64)
    groups_per_batch = max(1, batch_size // grouped_indices.shape[1])
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    regression_losses: list[float] = []
    contrast_losses: list[float] = []
    for _ in range(gradient_steps):
        selected_groups = rng.integers(
            0,
            len(grouped_indices),
            size=groups_per_batch,
        )
        indices = grouped_indices[selected_groups].reshape(-1)
        targets = standardized_targets[indices]
        grouped_targets = targets.reshape(groups_per_batch, grouped_indices.shape[1])
        centered_targets = grouped_targets - grouped_targets.mean(
            dim=1, keepdim=True
        )
        q_values = model.critic(observations[indices], actions[indices])
        regression_loss = torch.zeros((), device=model.device)
        contrast_loss = torch.zeros((), device=model.device)
        for prediction in q_values:
            regression_loss = regression_loss + torch.nn.functional.mse_loss(
                prediction,
                targets,
            )
            grouped_prediction = prediction.reshape(
                groups_per_batch,
                grouped_indices.shape[1],
            )
            centered_prediction = grouped_prediction - grouped_prediction.mean(
                dim=1, keepdim=True
            )
            contrast_loss = contrast_loss + (
                1.0
                - torch.nn.functional.cosine_similarity(
                    centered_prediction,
                    centered_targets,
                    dim=1,
                    eps=1e-8,
                ).mean()
            )
        loss = regression_loss + contrast_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
        regression_losses.append(
            float(regression_loss.detach().cpu().item())
        )
        contrast_losses.append(float(contrast_loss.detach().cpu().item()))

    with torch.no_grad():
        for q_network in model.critic.q_networks:
            final_layer = q_network[-1]
            if not isinstance(final_layer, torch.nn.Linear):
                raise TypeError("critic final layer must be linear")
            final_layer.weight.mul_(target_std)
            final_layer.bias.mul_(target_std).add_(target_mean)
    model.critic_target.load_state_dict(model.critic.state_dict())
    model.critic.optimizer = torch.optim.Adam(
        model.critic.parameters(), lr=learning_rate
    )
    return {
        "gradient_steps": gradient_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "target_mean": target_mean,
        "target_std": target_std,
        "paired_actions_per_state": grouped_indices.shape[1],
        "groups_per_batch": groups_per_batch,
        "objective": "absolute_return_mse_plus_centered_action_cosine",
        "initial_mean_loss": float(np.mean(losses[: min(100, len(losses))])),
        "final_mean_loss": float(np.mean(losses[-min(100, len(losses)) :])),
        "initial_mean_regression_loss": float(
            np.mean(regression_losses[: min(100, len(regression_losses))])
        ),
        "final_mean_regression_loss": float(
            np.mean(regression_losses[-min(100, len(regression_losses)) :])
        ),
        "initial_mean_contrast_loss": float(
            np.mean(contrast_losses[: min(100, len(contrast_losses))])
        ),
        "final_mean_contrast_loss": float(
            np.mean(contrast_losses[-min(100, len(contrast_losses)) :])
        ),
    }


def critic_values(
    model: SAC,
    observations: np.ndarray,
    normalized_actions: np.ndarray,
) -> np.ndarray:
    with torch.no_grad():
        obs = torch.as_tensor(
            observations, dtype=torch.float32, device=model.device
        )
        actions = torch.as_tensor(
            normalized_actions, dtype=torch.float32, device=model.device
        )
        q_values = model.critic(obs, actions)
        minimum = torch.minimum(q_values[0], q_values[1])
    return minimum.detach().cpu().numpy().reshape(-1)


def pretrain_sac_actor_from_frozen_critic(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
    gradient_steps: int,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    entropy_coefficient: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Initialize the actor against the validated critic without changing Q."""

    if gradient_steps <= 0 or batch_size <= 0:
        raise ValueError("gradient_steps and batch_size must be positive")
    unique_indices = np.asarray(
        [
            np.flatnonzero(dataset.episode_seeds == episode_seed)[0]
            for episode_seed in np.unique(dataset.episode_seeds)
        ],
        dtype=np.int64,
    )
    observations = torch.as_tensor(
        dataset.observations[unique_indices],
        dtype=torch.float32,
        device=model.device,
    )
    previous_requires_grad = [
        parameter.requires_grad for parameter in model.critic.parameters()
    ]
    for parameter in model.critic.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    mean_actions: list[float] = []
    try:
        for _ in range(gradient_steps):
            indices = rng.integers(0, len(observations), size=batch_size)
            actions, log_prob = model.actor.action_log_prob(
                observations[indices]
            )
            q_values = model.critic(observations[indices], actions)
            minimum_q = torch.minimum(q_values[0], q_values[1])
            loss = (
                entropy_coefficient * log_prob.reshape(-1, 1) - minimum_q
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
            mean_actions.append(float(actions.detach().mean().cpu().item()))
    finally:
        for parameter, requires_grad in zip(
            model.critic.parameters(),
            previous_requires_grad,
            strict=True,
        ):
            parameter.requires_grad_(requires_grad)
    model.actor.optimizer = torch.optim.Adam(
        model.actor.parameters(), lr=learning_rate
    )
    return {
        "gradient_steps": gradient_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "entropy_coefficient": entropy_coefficient,
        "unique_training_states": len(unique_indices),
        "initial_mean_loss": float(np.mean(losses[: min(100, len(losses))])),
        "final_mean_loss": float(np.mean(losses[-min(100, len(losses)) :])),
        "initial_mean_normalized_action": float(
            np.mean(mean_actions[: min(100, len(mean_actions))])
        ),
        "final_mean_normalized_action": float(
            np.mean(mean_actions[-min(100, len(mean_actions)) :])
        ),
    }


def summarize_actor_actions(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
    action_contract: ActionContract,
) -> dict[str, Any]:
    """Summarize deterministic actor actions on one observation per state."""

    records = []
    for episode_seed in np.unique(dataset.episode_seeds):
        index = int(np.flatnonzero(dataset.episode_seeds == episode_seed)[0])
        normalized_action, _ = model.predict(
            dataset.observations[index],
            deterministic=True,
        )
        normalized = np.asarray(normalized_action, dtype=np.float64).reshape(1)
        records.append(
            {
                "episode_seed": int(episode_seed),
                "scenario": dataset.scenario_names[index],
                "ability": float(dataset.abilities[index]),
                "engagement": float(dataset.engagement_levels[index]),
                "attention": float(dataset.attention_levels[index]),
                "normalized_action": float(normalized[0]),
                "residual_action": float(
                    action_contract.normalized_to_residual(normalized)[0]
                ),
            }
        )
    low_ability = float(np.min(dataset.abilities))
    low_attention = ATTENTION_LEVELS["low"]
    low_engagement = ENGAGEMENT_LEVELS["low"]
    strata = {
        "ability_low": lambda row: np.isclose(row["ability"], low_ability),
        "capable_attention_low": lambda row: (
            row["ability"] > low_ability
            and np.isclose(row["attention"], low_attention)
        ),
        "capable_engagement_low_attention_not_low": lambda row: (
            row["ability"] > low_ability
            and np.isclose(row["engagement"], low_engagement)
            and row["attention"] > low_attention
        ),
    }
    aggregate = {}
    for name, predicate in strata.items():
        selected = [row for row in records if predicate(row)]
        residual = np.asarray([row["residual_action"] for row in selected])
        normalized = np.asarray([row["normalized_action"] for row in selected])
        aggregate[name] = {
            "state_count": len(selected),
            "mean_residual_action": float(np.mean(residual)),
            "positive_action_fraction": float(np.mean(residual > 0.0)),
            "mean_absolute_normalized_action": float(
                np.mean(np.abs(normalized))
            ),
            "maximum_absolute_normalized_action": float(
                np.max(np.abs(normalized))
            ),
        }
    all_normalized = np.asarray(
        [row["normalized_action"] for row in records]
    )
    return {
        "aggregate": aggregate,
        "maximum_absolute_normalized_action": float(
            np.max(np.abs(all_normalized))
        ),
        "boundary_fraction_above_0_99": float(
            np.mean(np.abs(all_normalized) > 0.99)
        ),
        "records": records,
    }


def _empirical_best_action_targets(
    dataset: PairedResponseDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observation_indices = []
    target_actions = []
    best_sample_indices = []
    for episode_seed in np.unique(dataset.episode_seeds):
        indices = np.flatnonzero(dataset.episode_seeds == episode_seed)
        best_index = int(indices[np.argmax(dataset.macro_returns[indices])])
        observation_indices.append(int(indices[0]))
        target_actions.append(dataset.normalized_actions[best_index])
        best_sample_indices.append(best_index)
    return (
        np.asarray(observation_indices, dtype=np.int64),
        np.asarray(target_actions, dtype=np.float32),
        np.asarray(best_sample_indices, dtype=np.int64),
    )


def pretrain_sac_actor_from_empirical_best_actions(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
    gradient_steps: int,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Behavior-clone the highest-return paired action in each state."""

    if gradient_steps <= 0 or batch_size <= 0:
        raise ValueError("gradient_steps and batch_size must be positive")
    observation_indices, targets, _ = _empirical_best_action_targets(dataset)
    observations = torch.as_tensor(
        dataset.observations[observation_indices],
        dtype=torch.float32,
        device=model.device,
    )
    target_tensor = torch.as_tensor(
        targets,
        dtype=torch.float32,
        device=model.device,
    )
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    for _ in range(gradient_steps):
        indices = rng.integers(0, len(observations), size=batch_size)
        predicted_actions = model.actor(
            observations[indices],
            deterministic=True,
        )
        loss = torch.nn.functional.mse_loss(
            predicted_actions,
            target_tensor[indices],
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    model.actor.optimizer = torch.optim.Adam(
        model.actor.parameters(), lr=learning_rate
    )
    unique_targets, counts = np.unique(targets.reshape(-1), return_counts=True)
    return {
        "gradient_steps": gradient_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "unique_training_states": len(observation_indices),
        "target_action_counts": {
            f"{float(action):+.3f}": int(count)
            for action, count in zip(unique_targets, counts, strict=True)
        },
        "initial_mean_loss": float(np.mean(losses[: min(100, len(losses))])),
        "final_mean_loss": float(np.mean(losses[-min(100, len(losses)) :])),
    }


def summarize_actor_against_empirical_grid(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
    action_contract: ActionContract,
) -> dict[str, Any]:
    """Compare actor actions with held-out paired-action return optima."""

    _, _, best_indices = _empirical_best_action_targets(dataset)
    records = []
    for best_index in best_indices:
        episode_seed = int(dataset.episode_seeds[best_index])
        indices = np.flatnonzero(dataset.episode_seeds == episode_seed)
        observation_index = int(indices[0])
        normalized_action, _ = model.predict(
            dataset.observations[observation_index],
            deterministic=True,
        )
        normalized = float(np.asarray(normalized_action).reshape(1)[0])
        nearest_index = int(
            indices[
                np.argmin(
                    np.abs(
                        dataset.normalized_actions[indices, 0] - normalized
                    )
                )
            ]
        )
        best_normalized = float(dataset.normalized_actions[best_index, 0])
        residual = float(
            action_contract.normalized_to_residual([normalized])[0]
        )
        boundary_action = bool(abs(normalized) > 0.99)
        boundary_supported = bool(
            not boundary_action
            or (
                abs(best_normalized) > 0.99
                and np.sign(normalized) == np.sign(best_normalized)
            )
        )
        records.append(
            {
                "episode_seed": episode_seed,
                "scenario": dataset.scenario_names[observation_index],
                "ability": float(dataset.abilities[observation_index]),
                "engagement": float(dataset.engagement_levels[observation_index]),
                "attention": float(dataset.attention_levels[observation_index]),
                "actor_normalized_action": normalized,
                "actor_residual_action": residual,
                "empirical_best_normalized_action": best_normalized,
                "empirical_best_residual_action": float(
                    dataset.residual_actions[best_index]
                ),
                "nearest_grid_residual_action": float(
                    dataset.residual_actions[nearest_index]
                ),
                "empirical_regret": float(
                    dataset.macro_returns[best_index]
                    - dataset.macro_returns[nearest_index]
                ),
                "boundary_action": boundary_action,
                "boundary_supported_by_empirical_best": boundary_supported,
            }
        )
    low_ability = float(np.min(dataset.abilities))
    low_attention = ATTENTION_LEVELS["low"]
    low_engagement = ENGAGEMENT_LEVELS["low"]
    strata = {
        "ability_low": lambda row: np.isclose(row["ability"], low_ability),
        "capable_attention_low": lambda row: (
            row["ability"] > low_ability
            and np.isclose(row["attention"], low_attention)
        ),
        "capable_engagement_low_attention_not_low": lambda row: (
            row["ability"] > low_ability
            and np.isclose(row["engagement"], low_engagement)
            and row["attention"] > low_attention
        ),
    }
    aggregate = {}
    for name, predicate in strata.items():
        selected = [row for row in records if predicate(row)]
        residual = np.asarray(
            [row["actor_residual_action"] for row in selected]
        )
        regrets = np.asarray([row["empirical_regret"] for row in selected])
        aggregate[name] = {
            "state_count": len(selected),
            "mean_actor_residual_action": float(np.mean(residual)),
            "positive_action_fraction": float(np.mean(residual > 0.0)),
            "mean_empirical_regret": float(np.mean(regrets)),
            "maximum_empirical_regret": float(np.max(regrets)),
        }
    regrets = np.asarray([row["empirical_regret"] for row in records])
    return {
        "aggregate": aggregate,
        "mean_empirical_regret": float(np.mean(regrets)),
        "maximum_empirical_regret": float(np.max(regrets)),
        "boundary_action_fraction": float(
            np.mean([row["boundary_action"] for row in records])
        ),
        "unsupported_boundary_action_fraction": float(
            np.mean(
                [
                    row["boundary_action"]
                    and not row["boundary_supported_by_empirical_best"]
                    for row in records
                ]
            )
        ),
        "records": records,
    }


def pooled_bootstrap_action_targets(
    *,
    dataset: PairedResponseDataset,
    bootstrap_repetitions: int = 5_000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Estimate one uncertainty-aware action target per factor state."""

    if bootstrap_repetitions <= 0:
        raise ValueError("bootstrap_repetitions must be positive")
    rng = np.random.default_rng(seed)
    targets: dict[str, dict[str, Any]] = {}
    for scenario_name in sorted(set(dataset.scenario_names)):
        scenario_indices = np.asarray(
            [
                index
                for index, name in enumerate(dataset.scenario_names)
                if name == scenario_name
            ],
            dtype=np.int64,
        )
        episode_seeds = np.unique(dataset.episode_seeds[scenario_indices])
        residual_grid = np.sort(
            np.unique(dataset.residual_actions[scenario_indices])
        )
        normalized_grid = np.asarray(
            [
                dataset.normalized_actions[
                    scenario_indices[
                        np.flatnonzero(
                            np.isclose(
                                dataset.residual_actions[scenario_indices],
                                residual,
                            )
                        )[0]
                    ],
                    0,
                ]
                for residual in residual_grid
            ],
            dtype=np.float64,
        )
        returns = np.empty(
            (len(episode_seeds), len(residual_grid)),
            dtype=np.float64,
        )
        for row, episode_seed in enumerate(episode_seeds):
            episode_indices = scenario_indices[
                dataset.episode_seeds[scenario_indices] == episode_seed
            ]
            for column, residual in enumerate(residual_grid):
                match = episode_indices[
                    np.isclose(dataset.residual_actions[episode_indices], residual)
                ]
                if len(match) != 1:
                    raise ValueError("each state must contain one sample per action")
                returns[row, column] = dataset.macro_returns[match[0]]
        winners = np.empty(bootstrap_repetitions, dtype=np.int64)
        for draw in range(bootstrap_repetitions):
            sampled_rows = rng.integers(
                0,
                len(episode_seeds),
                size=len(episode_seeds),
            )
            winners[draw] = int(
                np.argmax(np.mean(returns[sampled_rows], axis=0))
            )
        winner_probabilities = np.bincount(
            winners,
            minlength=len(residual_grid),
        ).astype(np.float64)
        winner_probabilities /= bootstrap_repetitions
        target_normalized = float(
            np.dot(winner_probabilities, normalized_grid)
        )
        targets[scenario_name] = {
            "normalized_action": target_normalized,
            "residual_grid": residual_grid.tolist(),
            "normalized_grid": normalized_grid.tolist(),
            "winner_probabilities": winner_probabilities.tolist(),
            "mean_returns": np.mean(returns, axis=0).tolist(),
            "source_episode_count": len(episode_seeds),
            "boundary_winner_probability": float(
                np.sum(
                    winner_probabilities[np.abs(normalized_grid) > 0.99]
                )
            ),
        }
    return targets


def pretrain_sac_actor_from_pooled_targets(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
    scenario_targets: dict[str, dict[str, Any]],
    gradient_steps: int,
    batch_size: int = 128,
    learning_rate: float = 3e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit actor means to bootstrap expected-best actions by factor state."""

    if gradient_steps <= 0 or batch_size <= 0:
        raise ValueError("gradient_steps and batch_size must be positive")
    observation_indices = np.asarray(
        [
            np.flatnonzero(dataset.episode_seeds == episode_seed)[0]
            for episode_seed in np.unique(dataset.episode_seeds)
        ],
        dtype=np.int64,
    )
    targets = np.asarray(
        [
            [
                scenario_targets[dataset.scenario_names[index]][
                    "normalized_action"
                ]
            ]
            for index in observation_indices
        ],
        dtype=np.float32,
    )
    observations = torch.as_tensor(
        dataset.observations[observation_indices],
        dtype=torch.float32,
        device=model.device,
    )
    target_tensor = torch.as_tensor(
        targets,
        dtype=torch.float32,
        device=model.device,
    )
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    for _ in range(gradient_steps):
        indices = rng.integers(0, len(observations), size=batch_size)
        predicted = model.actor(observations[indices], deterministic=True)
        loss = torch.nn.functional.mse_loss(predicted, target_tensor[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    model.actor.optimizer = torch.optim.Adam(
        model.actor.parameters(), lr=learning_rate
    )
    return {
        "gradient_steps": gradient_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "unique_training_states": len(observation_indices),
        "initial_mean_loss": float(np.mean(losses[: min(100, len(losses))])),
        "final_mean_loss": float(np.mean(losses[-min(100, len(losses)) :])),
        "minimum_target_normalized_action": float(np.min(targets)),
        "maximum_target_normalized_action": float(np.max(targets)),
    }


def _bootstrap_mean_interval(
    values: np.ndarray,
    *,
    seed: int,
    repetitions: int = 5_000,
) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def summarize_actor_relative_effects(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
    action_contract: ActionContract,
) -> dict[str, Any]:
    """Test matched attention, engagement, and ability action differences."""

    rows = []
    for episode_seed in np.unique(dataset.episode_seeds):
        index = int(np.flatnonzero(dataset.episode_seeds == episode_seed)[0])
        normalized_action, _ = model.predict(
            dataset.observations[index], deterministic=True
        )
        normalized = float(np.asarray(normalized_action).reshape(1)[0])
        rows.append(
            {
                "ability": float(dataset.abilities[index]),
                "engagement": float(dataset.engagement_levels[index]),
                "attention": float(dataset.attention_levels[index]),
                "group_index": int(dataset.group_indices[index]),
                "normalized_action": normalized,
                "residual_action": float(
                    action_contract.normalized_to_residual([normalized])[0]
                ),
            }
        )
    abilities = sorted({row["ability"] for row in rows})
    engagements = sorted({row["engagement"] for row in rows})
    attentions = sorted({row["attention"] for row in rows})
    group_indices = sorted({row["group_index"] for row in rows})

    def action_for(
        *, ability: float, engagement: float, attention: float, group: int
    ) -> float:
        matches = [
            row["residual_action"]
            for row in rows
            if np.isclose(row["ability"], ability)
            and np.isclose(row["engagement"], engagement)
            and np.isclose(row["attention"], attention)
            and row["group_index"] == group
        ]
        if len(matches) != 1:
            raise ValueError("factorial actor rows are incomplete")
        return float(matches[0])

    attention_differences = np.asarray(
        [
            np.mean(
                [
                    action_for(
                        ability=ability,
                        engagement=engagement,
                        attention=attentions[0],
                        group=group,
                    )
                    - action_for(
                        ability=ability,
                        engagement=engagement,
                        attention=attentions[-1],
                        group=group,
                    )
                    for ability in abilities[1:]
                    for engagement in engagements
                ]
            )
            for group in group_indices
        ]
    )
    engagement_differences = np.asarray(
        [
            np.mean(
                [
                    action_for(
                        ability=ability,
                        engagement=engagements[0],
                        attention=attention,
                        group=group,
                    )
                    - action_for(
                        ability=ability,
                        engagement=engagements[-1],
                        attention=attention,
                        group=group,
                    )
                    for ability in abilities[1:]
                    for attention in attentions[1:]
                ]
            )
            for group in group_indices
        ]
    )
    ability_differences = np.asarray(
        [
            np.mean(
                [
                    action_for(
                        ability=abilities[0],
                        engagement=engagement,
                        attention=attention,
                        group=group,
                    )
                    - action_for(
                        ability=abilities[-1],
                        engagement=engagement,
                        attention=attention,
                        group=group,
                    )
                    for engagement in engagements
                    for attention in attentions
                ]
            )
            for group in group_indices
        ]
    )

    def effect(values: np.ndarray, seed: int) -> dict[str, Any]:
        return {
            "independent_group_count": len(values),
            "mean_residual_difference": float(np.mean(values)),
            "bootstrap_95_interval": _bootstrap_mean_interval(
                values, seed=seed
            ),
            "positive_fraction": float(np.mean(values > 0.0)),
        }

    normalized = np.asarray([row["normalized_action"] for row in rows])
    return {
        "attention_low_minus_high": effect(attention_differences, 20260811),
        "engagement_low_minus_high": effect(engagement_differences, 20260812),
        "ability_low_minus_high": effect(ability_differences, 20260813),
        "boundary_action_fraction_above_0_99": float(
            np.mean(np.abs(normalized) > 0.99)
        ),
        "maximum_absolute_normalized_action": float(
            np.max(np.abs(normalized))
        ),
        "rows": rows,
    }


def summarize_action_contrasts(
    *,
    model: SAC,
    dataset: PairedResponseDataset,
) -> dict[str, Any]:
    """Compare held-out critic and empirical high-minus-low directions."""

    q_values = critic_values(
        model,
        dataset.observations,
        dataset.normalized_actions,
    )
    records = []
    for episode_seed in np.unique(dataset.episode_seeds):
        indices = np.flatnonzero(dataset.episode_seeds == episode_seed)
        low_index = indices[np.argmin(dataset.residual_actions[indices])]
        high_index = indices[np.argmax(dataset.residual_actions[indices])]
        ability = float(dataset.abilities[low_index])
        engagement = float(dataset.engagement_levels[low_index])
        attention = float(dataset.attention_levels[low_index])
        records.append(
            {
                "episode_seed": int(episode_seed),
                "scenario": dataset.scenario_names[low_index],
                "ability": ability,
                "engagement": engagement,
                "attention": attention,
                "empirical_high_minus_low": float(
                    dataset.macro_returns[high_index]
                    - dataset.macro_returns[low_index]
                ),
                "critic_high_minus_low": float(
                    q_values[high_index] - q_values[low_index]
                ),
            }
        )

    low_ability = float(np.min(dataset.abilities))
    low_attention = ATTENTION_LEVELS["low"]
    low_engagement = ENGAGEMENT_LEVELS["low"]
    strata = {
        "ability_low": lambda row: np.isclose(row["ability"], low_ability),
        "capable_attention_low": lambda row: (
            row["ability"] > low_ability
            and np.isclose(row["attention"], low_attention)
        ),
        "capable_engagement_low_attention_not_low": lambda row: (
            row["ability"] > low_ability
            and np.isclose(row["engagement"], low_engagement)
            and row["attention"] > low_attention
        ),
    }
    aggregate: dict[str, Any] = {}
    for name, predicate in strata.items():
        selected = [row for row in records if predicate(row)]
        empirical = np.asarray(
            [row["empirical_high_minus_low"] for row in selected]
        )
        predicted = np.asarray(
            [row["critic_high_minus_low"] for row in selected]
        )
        aggregate[name] = {
            "state_count": len(selected),
            "mean_empirical_high_minus_low": float(np.mean(empirical)),
            "mean_critic_high_minus_low": float(np.mean(predicted)),
            "sign_agreement_fraction": float(
                np.mean(np.sign(empirical) == np.sign(predicted))
            ),
            "empirical_high_better_fraction": float(np.mean(empirical > 0.0)),
            "critic_high_better_fraction": float(np.mean(predicted > 0.0)),
        }
    empirical_all = np.asarray(
        [row["empirical_high_minus_low"] for row in records]
    )
    predicted_all = np.asarray(
        [row["critic_high_minus_low"] for row in records]
    )
    return {
        "aggregate": aggregate,
        "overall_sign_agreement_fraction": float(
            np.mean(np.sign(empirical_all) == np.sign(predicted_all))
        ),
        "overall_correlation": float(
            np.corrcoef(empirical_all, predicted_all)[0, 1]
        ),
        "records": records,
    }
