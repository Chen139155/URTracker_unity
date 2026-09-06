"""Sequential twin Critic utilities for matched patient-task branches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
import torch.nn.functional as F


ACTION_COUNT = 7


def center_action_returns(returns: np.ndarray) -> np.ndarray:
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != ACTION_COUNT:
        raise ValueError("returns must contain seven actions per state")
    if not np.all(np.isfinite(values)):
        raise ValueError("returns must be finite")
    return values - np.mean(values, axis=1, keepdims=True)


def pairwise_action_ranking_loss(
    scores: torch.Tensor,
    measured_returns: torch.Tensor,
) -> torch.Tensor:
    """Rank every non-tied action pair within each matched state."""

    if scores.ndim != 2 or scores.shape[1] != ACTION_COUNT:
        raise ValueError("scores must contain seven actions per state")
    if measured_returns.shape != scores.shape:
        raise ValueError("measured returns must align with scores")
    score_difference = scores.unsqueeze(2) - scores.unsqueeze(1)
    return_difference = measured_returns.unsqueeze(2) - measured_returns.unsqueeze(1)
    upper_triangle = torch.triu(
        torch.ones(
            ACTION_COUNT,
            ACTION_COUNT,
            dtype=torch.bool,
            device=scores.device,
        ),
        diagonal=1,
    )
    mask = upper_triangle.unsqueeze(0) & (return_difference != 0.0)
    if not bool(torch.any(mask)):
        return torch.sum(scores) * 0.0
    direction = torch.sign(return_difference[mask])
    return torch.mean(F.softplus(-direction * score_difference[mask]))


def branch_action_schedule(
    original_schedule: Sequence[float],
    candidate_residual: float,
    *,
    candidate_index: int = 4,
) -> tuple[float, ...]:
    """Replace one scheduled action while preserving the full continuation."""

    schedule = tuple(float(value) for value in original_schedule)
    if len(schedule) != 10:
        raise ValueError("a complete session requires ten stable action runs")
    if not 0 <= candidate_index < len(schedule):
        raise ValueError("candidate_index is outside the action schedule")
    return schedule[:candidate_index] + (float(candidate_residual),) + schedule[candidate_index + 1 :]


class SequentialTaskCritic(nn.Module):
    """Estimate one centered action value from deployable ordered history."""

    def __init__(self, observation_dim: int, action_dim: int = 1) -> None:
        super().__init__()
        self.recurrent = nn.GRU(
            input_size=observation_dim + action_dim,
            hidden_size=16,
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, history: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        repeated_action = action.unsqueeze(1).expand(-1, history.shape[1], -1)
        _, hidden = self.recurrent(torch.cat((history, repeated_action), dim=-1))
        return self.output(hidden[-1])


class SequentialTwinTaskCritic(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int = 1) -> None:
        super().__init__()
        self.first = SequentialTaskCritic(observation_dim, action_dim)
        self.second = SequentialTaskCritic(observation_dim, action_dim)

    def forward(
        self, history: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.first(history, action), self.second(history, action)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _rank_correlation(actual: np.ndarray, predicted: np.ndarray) -> float:
    left = rankdata(np.asarray(actual, dtype=np.float64))
    right = rankdata(np.asarray(predicted, dtype=np.float64))
    left -= np.mean(left)
    right -= np.mean(right)
    denominator = float(np.sqrt(np.sum(left**2) * np.sum(right**2)))
    if denominator == 0.0:
        return 0.0
    return float(np.sum(left * right) / denominator)


@dataclass(frozen=True)
class ActionSelectionResult:
    summary: dict[str, Any]
    selected_indices: np.ndarray


def action_selection_summary(
    returns: np.ndarray,
    predicted_values: np.ndarray,
    residual_grid: np.ndarray,
    phenotype_names: np.ndarray,
) -> ActionSelectionResult:
    measured = np.asarray(returns, dtype=np.float64)
    predicted = np.asarray(predicted_values, dtype=np.float64)
    residuals = np.asarray(residual_grid, dtype=np.float64).reshape(-1)
    phenotypes = np.asarray(phenotype_names).astype(str)
    if measured.shape != predicted.shape or measured.shape[1] != len(residuals):
        raise ValueError("measured and predicted action matrices must align")
    if len(phenotypes) != len(measured):
        raise ValueError("phenotype_names must share the state axis")

    mean_by_action = np.mean(measured, axis=0)
    shared_index = int(np.argmax(mean_by_action))
    selected_indices = np.argmax(predicted, axis=1)
    selected_returns = measured[np.arange(len(measured)), selected_indices]
    shared_returns = measured[:, shared_index]
    oracle_returns = np.max(measured, axis=1)
    optimal = np.isclose(measured, oracle_returns[:, None], rtol=0.0, atol=1e-9)
    selected_optimal = optimal[np.arange(len(measured)), selected_indices]
    selected_boundary = (selected_indices == 0) | (selected_indices == len(residuals) - 1)
    unsupported_boundary = selected_boundary & ~selected_optimal
    boundary_columns = np.zeros(len(residuals), dtype=bool)
    boundary_columns[[0, -1]] = True
    boundary_required = np.all(~optimal | boundary_columns[None, :], axis=1)
    gains = selected_returns - shared_returns
    correlations = np.asarray(
        [_rank_correlation(row, estimate) for row, estimate in zip(measured, predicted, strict=True)]
    )

    by_phenotype: dict[str, Any] = {}
    for name in sorted(set(phenotypes.tolist())):
        mask = phenotypes == name
        by_phenotype[name] = {
            "state_count": int(np.sum(mask)),
            "mean_gain_over_best_shared": float(np.mean(gains[mask])),
            "median_gain_over_best_shared": float(np.median(gains[mask])),
            "mean_within_state_spearman": float(np.mean(correlations[mask])),
            "unsupported_boundary_fraction": float(np.mean(unsupported_boundary[mask])),
        }

    summary = {
        "state_count": int(len(measured)),
        "mean_return_by_delta_k": {
            f"{residual:+.2f}": float(value)
            for residual, value in zip(residuals, mean_by_action, strict=True)
        },
        "best_shared_index": shared_index,
        "best_shared_delta_k": float(residuals[shared_index]),
        "oracle_mean_gain_over_shared": float(np.mean(oracle_returns - shared_returns)),
        "oracle_positive_gain_fraction": float(np.mean(oracle_returns > shared_returns + 1e-9)),
        "oracle_unique_action_count": int(np.sum(np.any(optimal, axis=0))),
        "oracle_boundary_required_fraction": float(np.mean(boundary_required)),
        "mean_selected_return": float(np.mean(selected_returns)),
        "mean_gain_over_best_shared": float(np.mean(gains)),
        "median_gain_over_best_shared": float(np.median(gains)),
        "positive_gain_fraction": float(np.mean(gains > 1e-9)),
        "mean_oracle_regret": float(np.mean(oracle_returns - selected_returns)),
        "mean_within_state_spearman": float(np.mean(correlations)),
        "exact_empirical_optimum_fraction": float(np.mean(selected_optimal)),
        "selected_boundary_fraction": float(np.mean(selected_boundary)),
        "unsupported_boundary_fraction": float(np.mean(unsupported_boundary)),
        "selected_action_counts": {
            f"{residual:+.2f}": int(np.sum(selected_indices == index))
            for index, residual in enumerate(residuals)
        },
        "by_phenotype": by_phenotype,
    }
    return ActionSelectionResult(summary=summary, selected_indices=selected_indices)
