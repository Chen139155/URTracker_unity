"""Isolated dueling recurrent Critic candidate for the action-conditioned pilot."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .recurrent_sac import (
    RecurrentGaussianActor,
    RecurrentQCritic,
    RecurrentTwinCritic,
)
from .stage1_sac import Stage1SACLearner


class DuelingRecurrentQCritic(RecurrentQCritic):
    """Separate recurrent state value from centered continuous-action advantage."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        action_grid: np.ndarray,
        *,
        hidden_dim: int = 32,
        head_dim: int = 32,
    ) -> None:
        nn.Module.__init__(self)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        branch_dim = int(head_dim) // 2
        if branch_dim <= 0:
            raise ValueError("head_dim must allow two non-empty branches")
        grid = torch.as_tensor(action_grid, dtype=torch.float32)
        if grid.ndim != 2 or grid.shape[1] != self.action_dim or len(grid) < 2:
            raise ValueError("action_grid must contain at least two action rows")
        if not bool(torch.isfinite(grid).all()):
            raise ValueError("action_grid must be finite")
        self.register_buffer("action_grid", grid.clone())
        self.recurrent = nn.GRU(
            input_size=self.observation_dim + self.action_dim,
            hidden_size=self.hidden_dim,
            batch_first=True,
        )
        self.state_value = nn.Sequential(
            nn.Linear(self.hidden_dim, branch_dim),
            nn.Tanh(),
            nn.Linear(branch_dim, 1),
        )
        self.action_advantage = nn.Sequential(
            nn.Linear(self.hidden_dim + self.action_dim, branch_dim),
            nn.Tanh(),
            nn.Linear(branch_dim, 1),
        )

    def advantages_from_encoded(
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
        return self.action_advantage(torch.cat((encoded_states, actions), dim=-1))

    def centered_advantages_on_grid(
        self,
        encoded_states: torch.Tensor,
    ) -> torch.Tensor:
        if encoded_states.ndim != 3 or encoded_states.shape[-1] != self.hidden_dim:
            raise ValueError("encoded states must have batch, time, and hidden axes")
        batch, steps, _ = encoded_states.shape
        count = int(self.action_grid.shape[0])
        expanded_states = encoded_states.unsqueeze(2).expand(
            batch, steps, count, self.hidden_dim
        )
        expanded_grid = self.action_grid.reshape(1, 1, count, self.action_dim).expand(
            batch, steps, count, self.action_dim
        )
        raw = self.action_advantage(
            torch.cat((expanded_states, expanded_grid), dim=-1)
        )
        return raw - raw.mean(dim=2, keepdim=True)

    def values_from_encoded(
        self,
        encoded_states: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        raw_advantage = self.advantages_from_encoded(encoded_states, actions)
        return (
            self.state_value(encoded_states)
            + raw_advantage
            - self._raw_grid_mean(encoded_states)
        )

    def _raw_grid_mean(self, encoded_states: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = encoded_states.shape
        count = int(self.action_grid.shape[0])
        expanded_states = encoded_states.unsqueeze(2).expand(
            batch, steps, count, self.hidden_dim
        )
        expanded_grid = self.action_grid.reshape(1, 1, count, self.action_dim).expand(
            batch, steps, count, self.action_dim
        )
        raw = self.action_advantage(
            torch.cat((expanded_states, expanded_grid), dim=-1)
        )
        return raw.mean(dim=2)


class DuelingRecurrentTwinCritic(RecurrentTwinCritic):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        action_grid: np.ndarray,
        *,
        hidden_dim: int = 32,
        head_dim: int = 32,
    ) -> None:
        nn.Module.__init__(self)
        self.first = DuelingRecurrentQCritic(
            observation_dim,
            action_dim,
            action_grid,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )
        self.second = DuelingRecurrentQCritic(
            observation_dim,
            action_dim,
            action_grid,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )


def frozen_dueling_target_copy(
    critic: DuelingRecurrentTwinCritic,
) -> DuelingRecurrentTwinCritic:
    target = copy.deepcopy(critic)
    target.eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    return target


class DuelingRecurrentSACLearner(Stage1SACLearner):
    """Stage-1 SAC update logic with only the recurrent Critic replaced."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        action_grid: np.ndarray,
        seed: int,
        learning_rate: float = 3e-4,
        tau: float = 0.005,
        macro_gamma: float = 0.99**25,
        target_entropy: float = -1.0,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.architecture = "recurrent"
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.state_dim = self.observation_dim + self.action_dim
        self.tau = float(tau)
        self.macro_gamma = float(macro_gamma)
        self.target_entropy = float(target_entropy)
        self.actor = RecurrentGaussianActor(self.observation_dim, self.action_dim)
        self.critics = DuelingRecurrentTwinCritic(
            self.observation_dim,
            self.action_dim,
            action_grid,
        )
        self.target_critics = frozen_dueling_target_copy(self.critics)
        self.log_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=learning_rate
        )
        self.alpha_optimizer = torch.optim.Adam(
            (self.log_alpha,), lr=learning_rate
        )
        self.update_count = 0

    def maximum_centered_grid_mean(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> float:
        values = []
        with torch.no_grad():
            for critic in (self.critics.first, self.critics.second):
                encoded_states, _ = critic.encode(observations, previous_actions)
                centered = critic.centered_advantages_on_grid(encoded_states)
                values.append(float(centered.mean(dim=2).abs().max().cpu()))
        return max(values)
