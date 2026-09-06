"""Auxiliary estimators for the isolated patient-context sequence audit."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


CALIBRATION_RESIDUALS = (-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.00)
ACTION_RUN_COUNT = 10
ACTION_RUN_BLOCKS = 5
SETTLING_BLOCKS = 1
RESPONSE_BLOCKS = 4


def cyclic_residual_schedule(root_index: int) -> tuple[float, ...]:
    """Return a root-matched ten-run schedule covering the full action grid."""

    if root_index < 0:
        raise ValueError("root_index must be non-negative")
    grid = CALIBRATION_RESIDUALS
    offset = root_index % len(grid)
    return tuple(grid[(offset + index) % len(grid)] for index in range(ACTION_RUN_COUNT))


class FeedForwardCapacityEstimator(nn.Module):
    """Estimate two joint capacities from the latest deployable observation."""

    def __init__(self, observation_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dim, 18),
            nn.Tanh(),
            nn.Linear(18, 32),
            nn.Tanh(),
            nn.Linear(32, 24),
            nn.Tanh(),
            nn.Linear(24, 2),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.network(observations)


class SequentialCapacityEstimator(nn.Module):
    """Estimate two joint capacities from four ordered observations."""

    def __init__(self, observation_dim: int) -> None:
        super().__init__()
        self.recurrent = nn.GRU(
            input_size=observation_dim,
            hidden_size=16,
            batch_first=True,
        )
        self.output = nn.Linear(16, 2)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        _, hidden = self.recurrent(observations)
        return self.output(hidden[-1])


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def regression_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    *,
    joint_names: Sequence[str] = ("shoulder", "elbow"),
) -> dict[str, object]:
    """Return overall and jointwise RMSE/MAE without fitted thresholds."""

    actual = np.asarray(targets, dtype=np.float64)
    estimate = np.asarray(predictions, dtype=np.float64)
    if actual.shape != estimate.shape or actual.ndim != 2:
        raise ValueError("targets and predictions must be equal two-dimensional arrays")
    if actual.shape[1] != len(joint_names):
        raise ValueError("joint_names must match the target dimension")
    difference = estimate - actual
    result: dict[str, object] = {
        "overall": {
            "rmse": float(np.sqrt(np.mean(np.square(difference)))),
            "mae": float(np.mean(np.abs(difference))),
        },
        "joints": {},
    }
    joint_metrics = result["joints"]
    assert isinstance(joint_metrics, dict)
    for index, name in enumerate(joint_names):
        joint_error = difference[:, index]
        joint_metrics[name] = {
            "rmse": float(np.sqrt(np.mean(np.square(joint_error)))),
            "mae": float(np.mean(np.abs(joint_error))),
        }
    return result
