"""Action-conditioned task-response/value estimators for paired validation."""

from __future__ import annotations

import torch
from torch import nn


TASK_VALUE_TARGET_NAMES = (
    "mean_tracking_error_m",
    "final_error_x_m",
    "final_error_y_m",
    "mean_motion_force_n",
    "mean_correction_force_n",
    "mean_robot_force_n",
    "discounted_run_return",
)


class LatestTaskValueEstimator(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int = 1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dim + action_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, len(TASK_VALUE_TARGET_NAMES)),
        )

    def forward(self, latest_observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((latest_observation, action), dim=-1))


class SequentialTaskValueEstimator(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int = 1) -> None:
        super().__init__()
        self.recurrent = nn.GRU(
            input_size=observation_dim + action_dim,
            hidden_size=16,
            batch_first=True,
        )
        self.output = nn.Linear(16, len(TASK_VALUE_TARGET_NAMES))

    def forward(self, history: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        repeated_action = action.unsqueeze(1).expand(-1, history.shape[1], -1)
        _, hidden = self.recurrent(torch.cat((history, repeated_action), dim=-1))
        return self.output(hidden[-1])


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
