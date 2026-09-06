"""Recurrent value--advantage Critics for same-history action branches."""

from __future__ import annotations

import torch
from torch import nn


class RecurrentValueAdvantageCritic(nn.Module):
    """Separate state value from centered action advantage."""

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
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_dim, head_dim),
            nn.Tanh(),
            nn.Linear(head_dim, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(self.hidden_dim + self.action_dim, head_dim),
            nn.Tanh(),
            nn.Linear(head_dim, 1),
        )

    def encode(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> torch.Tensor:
        if observations.ndim != 3 or previous_actions.ndim != 3:
            raise ValueError("history inputs must have batch, time and feature axes")
        if observations.shape[:2] != previous_actions.shape[:2]:
            raise ValueError("observation and previous-action histories must align")
        if observations.shape[-1] != self.observation_dim:
            raise ValueError("unexpected observation dimension")
        if previous_actions.shape[-1] != self.action_dim:
            raise ValueError("unexpected previous-action dimension")
        encoded, _ = self.recurrent(
            torch.cat((observations, previous_actions), dim=-1)
        )
        return encoded[:, -1]

    def decompose(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        candidate_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = self.encode(observations, previous_actions)
        if candidate_actions.ndim != 3:
            raise ValueError("candidate actions must have batch, action and feature axes")
        if candidate_actions.shape[0] != state.shape[0]:
            raise ValueError("candidate actions and histories must share a batch axis")
        if candidate_actions.shape[-1] != self.action_dim:
            raise ValueError("unexpected candidate-action dimension")
        value = self.value_head(state).squeeze(-1)
        expanded = state[:, None, :].expand(-1, candidate_actions.shape[1], -1)
        raw_advantage = self.advantage_head(
            torch.cat((expanded, candidate_actions), dim=-1)
        ).squeeze(-1)
        advantage = raw_advantage - raw_advantage.mean(dim=1, keepdim=True)
        q_value = value[:, None] + advantage
        return value, advantage, q_value


class RecurrentTwinValueAdvantageCritic(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int) -> None:
        super().__init__()
        self.first = RecurrentValueAdvantageCritic(observation_dim, action_dim)
        self.second = RecurrentValueAdvantageCritic(observation_dim, action_dim)
