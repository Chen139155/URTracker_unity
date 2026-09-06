"""Small discrete-action Critic used for staged learnability checks."""

from __future__ import annotations

import torch
from torch import nn


class DiscreteHistoryCritic(nn.Module):
    """Map deployable observation/action history to one value per action."""

    def __init__(
        self,
        observation_dim: int,
        action_count: int,
        *,
        hidden_dim: int = 24,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        self.recurrent = nn.GRU(
            input_size=self.observation_dim + 1,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, self.action_count),
        )

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> torch.Tensor:
        if observations.ndim != 3 or observations.shape[-1] != self.observation_dim:
            raise ValueError("observations must be [batch, history, observation_dim]")
        if previous_actions.shape != (*observations.shape[:2], 1):
            raise ValueError("previous actions must align with observation history")
        _, hidden = self.recurrent(
            torch.cat((observations, previous_actions), dim=-1)
        )
        return self.output(hidden[-1])


def centered_action_returns(returns: torch.Tensor) -> torch.Tensor:
    """Remove state-wide return level while preserving seven-action differences."""

    if returns.ndim != 2:
        raise ValueError("returns must be [state, action]")
    return returns - returns.mean(dim=1, keepdim=True)
