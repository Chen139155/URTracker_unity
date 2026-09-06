"""Isolated recurrent SAC interfaces for the Stage 0 zero-update audit."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0
REWARD_COMPONENT_COUNT = 3
CriticHeadActivation = Literal["tanh", "silu", "relu"]


def _critic_head_activation(name: CriticHeadActivation) -> nn.Module:
    if name == "tanh":
        return nn.Tanh()
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"unknown Critic head activation: {name}")


def _validate_sequence_inputs(
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    *,
    observation_dim: int,
    action_dim: int,
) -> None:
    if observations.ndim != 3 or previous_actions.ndim != 3:
        raise ValueError("sequence inputs must have batch, time, and feature axes")
    if observations.shape[:2] != previous_actions.shape[:2]:
        raise ValueError("observation and previous-action sequences must align")
    if observations.shape[-1] != observation_dim:
        raise ValueError("unexpected observation dimension")
    if previous_actions.shape[-1] != action_dim:
        raise ValueError("unexpected action dimension")


class RecurrentGaussianActor(nn.Module):
    """Squashed-Gaussian Actor driven by observable ordered history."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 32,
        head_dim: int = 32,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.recurrent = nn.GRU(
            input_size=self.observation_dim + self.action_dim,
            hidden_size=self.hidden_dim,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, head_dim),
            nn.Tanh(),
        )
        self.mean = nn.Linear(head_dim, self.action_dim)
        self.log_std = nn.Linear(head_dim, self.action_dim)

    def encode(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_sequence_inputs(
            observations,
            previous_actions,
            observation_dim=self.observation_dim,
            action_dim=self.action_dim,
        )
        encoded, next_hidden = self.recurrent(
            torch.cat((observations, previous_actions), dim=-1),
            hidden,
        )
        return encoded, next_hidden

    def distribution_parameters(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded, next_hidden = self.encode(observations, previous_actions, hidden)
        features = self.head(encoded)
        mean = self.mean(features)
        log_std = torch.clamp(self.log_std(features), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std, next_hidden

    def sample(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, next_hidden = self.distribution_parameters(
            observations,
            previous_actions,
            hidden,
        )
        distribution = Normal(mean, log_std.exp())
        pre_tanh = distribution.rsample()
        action = torch.tanh(pre_tanh)
        log_probability = (
            distribution.log_prob(pre_tanh)
            - torch.log(1.0 - action.square() + 1e-6)
        ).sum(dim=-1, keepdim=True)
        return action, log_probability, next_hidden

    def sample_from_encoded(
        self,
        encoded_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if encoded_states.ndim != 3 or encoded_states.shape[-1] != self.hidden_dim:
            raise ValueError("encoded Actor states must have batch, time, and hidden axes")
        features = self.head(encoded_states)
        mean = self.mean(features)
        log_std = torch.clamp(self.log_std(features), LOG_STD_MIN, LOG_STD_MAX)
        distribution = Normal(mean, log_std.exp())
        pre_tanh = distribution.rsample()
        action = torch.tanh(pre_tanh)
        log_probability = (
            distribution.log_prob(pre_tanh)
            - torch.log(1.0 - action.square() + 1e-6)
        ).sum(dim=-1, keepdim=True)
        return action, log_probability

    def deterministic(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, _, next_hidden = self.distribution_parameters(
            observations,
            previous_actions,
            hidden,
        )
        return torch.tanh(mean), next_hidden

    def step(
        self,
        observation: torch.Tensor,
        previous_action: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if observation.ndim != 2 or previous_action.ndim != 2:
            raise ValueError("step inputs must have batch and feature axes")
        actions, next_hidden = self.deterministic(
            observation.unsqueeze(1),
            previous_action.unsqueeze(1),
            hidden,
        )
        return actions[:, 0], next_hidden

    def sample_step(
        self,
        observation: torch.Tensor,
        previous_action: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if observation.ndim != 2 or previous_action.ndim != 2:
            raise ValueError("step inputs must have batch and feature axes")
        actions, log_probability, next_hidden = self.sample(
            observation.unsqueeze(1),
            previous_action.unsqueeze(1),
            hidden,
        )
        return actions[:, 0], log_probability[:, 0], next_hidden


class RecurrentQCritic(nn.Module):
    """One recurrent state-action value estimator."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 32,
        head_dim: int = 32,
        head_activation: CriticHeadActivation = "tanh",
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.head_activation = head_activation
        self.recurrent = nn.GRU(
            input_size=self.observation_dim + self.action_dim,
            hidden_size=self.hidden_dim,
            batch_first=True,
        )
        self.value = nn.Sequential(
            nn.Linear(self.hidden_dim + self.action_dim, head_dim),
            _critic_head_activation(head_activation),
            nn.Linear(head_dim, 1),
        )

    def encode(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_sequence_inputs(
            observations,
            previous_actions,
            observation_dim=self.observation_dim,
            action_dim=self.action_dim,
        )
        return self.recurrent(
            torch.cat((observations, previous_actions), dim=-1),
            hidden,
        )

    def values_from_encoded(
        self,
        encoded_states: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        if encoded_states.shape[:2] != actions.shape[:2]:
            raise ValueError("encoded states and actions must align")
        if encoded_states.shape[-1] != self.hidden_dim:
            raise ValueError("unexpected encoded-state dimension")
        if actions.shape[-1] != self.action_dim:
            raise ValueError("unexpected action dimension")
        return self.value(torch.cat((encoded_states, actions), dim=-1))

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded, next_hidden = self.encode(observations, previous_actions, hidden)
        return self.values_from_encoded(encoded, actions), next_hidden


class RecurrentTwinCritic(nn.Module):
    """Independent twin recurrent reward Critics."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 32,
        head_dim: int = 32,
        head_activation: CriticHeadActivation = "tanh",
    ) -> None:
        super().__init__()
        self.head_activation = head_activation
        self.first = RecurrentQCritic(
            observation_dim,
            action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
            head_activation=head_activation,
        )
        self.second = RecurrentQCritic(
            observation_dim,
            action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
            head_activation=head_activation,
        )

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first, _ = self.first(observations, previous_actions, actions)
        second, _ = self.second(observations, previous_actions, actions)
        return first, second


def frozen_target_copy(critic: RecurrentTwinCritic) -> RecurrentTwinCritic:
    target = copy.deepcopy(critic)
    target.eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    return target


@dataclass(frozen=True)
class EpisodeRecord:
    session_id: str
    scenario_group_id: str
    observations: np.ndarray
    commanded_actions: np.ndarray
    executed_actions: np.ndarray
    rewards: np.ndarray
    reward_components: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray

    @property
    def transition_count(self) -> int:
        return int(len(self.commanded_actions))


@dataclass(frozen=True)
class RecurrentSequenceBatch:
    observations: np.ndarray
    previous_actions: np.ndarray
    commanded_actions: np.ndarray
    executed_actions: np.ndarray
    rewards: np.ndarray
    reward_components: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    bootstrap_mask: np.ndarray
    loss_mask: np.ndarray
    decision_indices: np.ndarray
    session_ids: tuple[str, ...]
    scenario_group_ids: tuple[str, ...]

    def tensors(self, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        float_names = (
            "observations",
            "previous_actions",
            "commanded_actions",
            "executed_actions",
            "rewards",
            "reward_components",
            "bootstrap_mask",
        )
        bool_names = ("terminated", "truncated", "loss_mask")
        tensors = {
            name: torch.as_tensor(getattr(self, name), dtype=torch.float32, device=device)
            for name in float_names
        }
        tensors.update(
            {
                name: torch.as_tensor(getattr(self, name), dtype=torch.bool, device=device)
                for name in bool_names
            }
        )
        return tensors


class EpisodeSequenceReplay:
    """Episode-owned replay that samples contiguous burn-in/unroll sequences."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        burn_in_steps: int = 4,
        unroll_steps: int = 8,
        expected_episode_steps: int = 50,
        bootstrap_time_limits: bool = True,
        seed: int = 0,
    ) -> None:
        if min(observation_dim, action_dim, burn_in_steps, unroll_steps) <= 0:
            raise ValueError("dimensions and sequence lengths must be positive")
        if expected_episode_steps < burn_in_steps + unroll_steps:
            raise ValueError("episode is shorter than one recurrent sequence")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.burn_in_steps = int(burn_in_steps)
        self.unroll_steps = int(unroll_steps)
        self.expected_episode_steps = int(expected_episode_steps)
        self.bootstrap_time_limits = bool(bootstrap_time_limits)
        self._episodes: list[EpisodeRecord] = []
        self._rng = np.random.default_rng(seed)

    @property
    def sequence_steps(self) -> int:
        return self.burn_in_steps + self.unroll_steps

    @property
    def episode_count(self) -> int:
        return len(self._episodes)

    def add_episode(
        self,
        *,
        session_id: str,
        scenario_group_id: str,
        observations: np.ndarray,
        commanded_actions: np.ndarray,
        executed_actions: np.ndarray,
        rewards: np.ndarray,
        reward_components: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
    ) -> None:
        if not session_id or not scenario_group_id:
            raise ValueError("session and scenario-group identifiers are required")
        if any(episode.session_id == session_id for episode in self._episodes):
            raise ValueError("session_id must be unique")

        observations = np.asarray(observations, dtype=np.float32)
        commanded_actions = np.asarray(commanded_actions, dtype=np.float32)
        executed_actions = np.asarray(executed_actions, dtype=np.float32)
        # Keep the audited decomposition in float64. Casting the total and its
        # components independently to float32 can introduce a one-ULP mismatch
        # before batches are converted to float32 tensors for learning.
        rewards = np.asarray(rewards, dtype=np.float64)
        reward_components = np.asarray(reward_components, dtype=np.float64)
        terminated = np.asarray(terminated, dtype=bool)
        truncated = np.asarray(truncated, dtype=bool)
        steps = self.expected_episode_steps
        expected_shapes = {
            "observations": (steps + 1, self.observation_dim),
            "commanded_actions": (steps, self.action_dim),
            "executed_actions": (steps, self.action_dim),
            "rewards": (steps,),
            "reward_components": (steps, REWARD_COMPONENT_COUNT),
            "terminated": (steps,),
            "truncated": (steps,),
        }
        arrays = {
            "observations": observations,
            "commanded_actions": commanded_actions,
            "executed_actions": executed_actions,
            "rewards": rewards,
            "reward_components": reward_components,
            "terminated": terminated,
            "truncated": truncated,
        }
        for name, expected in expected_shapes.items():
            if arrays[name].shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
        numeric = (
            observations,
            commanded_actions,
            executed_actions,
            rewards,
            reward_components,
        )
        if not all(bool(np.isfinite(array).all()) for array in numeric):
            raise ValueError("episode arrays must be finite")
        if np.any(np.abs(commanded_actions) > 1.0) or np.any(np.abs(executed_actions) > 1.0):
            raise ValueError("normalized actions must lie in [-1, 1]")
        if not np.allclose(
            rewards,
            np.sum(reward_components, axis=1),
            rtol=0.0,
            atol=1e-5,
        ):
            raise ValueError("reward must equal the sum of its three components")
        if np.any(terminated[:-1]) or np.any(truncated[:-1]):
            raise ValueError("a complete episode cannot end before its final transition")
        if not bool(terminated[-1] or truncated[-1]):
            raise ValueError("the final transition must close the episode")

        self._episodes.append(
            EpisodeRecord(
                session_id=session_id,
                scenario_group_id=scenario_group_id,
                observations=observations.copy(),
                commanded_actions=commanded_actions.copy(),
                executed_actions=executed_actions.copy(),
                rewards=rewards.copy(),
                reward_components=reward_components.copy(),
                terminated=terminated.copy(),
                truncated=truncated.copy(),
            )
        )

    def sample(self, batch_size: int) -> RecurrentSequenceBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self._episodes:
            raise ValueError("cannot sample an empty replay")
        length = self.sequence_steps
        eligible = [
            (episode_index, start)
            for episode_index, episode in enumerate(self._episodes)
            for start in range(episode.transition_count - length + 1)
        ]
        choices = self._rng.integers(0, len(eligible), size=batch_size)

        observations = []
        previous_actions = []
        commanded_actions = []
        executed_actions = []
        rewards = []
        reward_components = []
        terminated = []
        truncated = []
        decision_indices = []
        session_ids = []
        scenario_group_ids = []
        for choice in choices:
            episode_index, start = eligible[int(choice)]
            episode = self._episodes[episode_index]
            stop = start + length
            episode_previous = np.vstack(
                (
                    np.zeros((1, self.action_dim), dtype=np.float32),
                    episode.commanded_actions,
                )
            )
            observations.append(episode.observations[start : stop + 1])
            previous_actions.append(episode_previous[start : stop + 1])
            commanded_actions.append(episode.commanded_actions[start:stop])
            executed_actions.append(episode.executed_actions[start:stop])
            rewards.append(episode.rewards[start:stop])
            reward_components.append(episode.reward_components[start:stop])
            terminated.append(episode.terminated[start:stop])
            truncated.append(episode.truncated[start:stop])
            decision_indices.append(np.arange(start, stop, dtype=np.int64))
            session_ids.append(episode.session_id)
            scenario_group_ids.append(episode.scenario_group_id)

        terminated_array = np.stack(terminated)
        truncated_array = np.stack(truncated)
        bellman_terminal = terminated_array.copy()
        if not self.bootstrap_time_limits:
            bellman_terminal |= truncated_array
        loss_mask = np.zeros((batch_size, length), dtype=bool)
        loss_mask[:, self.burn_in_steps :] = True
        return RecurrentSequenceBatch(
            observations=np.stack(observations),
            previous_actions=np.stack(previous_actions),
            commanded_actions=np.stack(commanded_actions),
            executed_actions=np.stack(executed_actions),
            rewards=np.stack(rewards),
            reward_components=np.stack(reward_components),
            terminated=terminated_array,
            truncated=truncated_array,
            bootstrap_mask=(~bellman_terminal).astype(np.float32),
            loss_mask=loss_mask,
            decision_indices=np.stack(decision_indices),
            session_ids=tuple(session_ids),
            scenario_group_ids=tuple(scenario_group_ids),
        )


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def gradient_summary(module: nn.Module) -> dict[str, Any]:
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    present = [gradient for gradient in gradients if gradient is not None]
    squared_norm = sum(
        float(torch.sum(gradient.detach().square()).cpu().item())
        for gradient in present
    )
    return {
        "trainable_parameter_tensors": len(gradients),
        "gradient_parameter_tensors": len(present),
        "all_trainable_parameters_received_gradients": len(present) == len(gradients),
        "all_gradients_finite": all(bool(torch.isfinite(value).all()) for value in present),
        "gradient_l2_norm": float(np.sqrt(squared_norm)),
    }
