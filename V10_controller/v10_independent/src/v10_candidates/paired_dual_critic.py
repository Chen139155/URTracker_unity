"""Supervised recurrent Critics for paired closed-loop action branches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .recurrent_sac import RecurrentQCritic


class PairedRecurrentTwinCritic(nn.Module):
    """Twin action-value estimators sharing only their input contract."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 32,
        head_dim: int = 32,
    ) -> None:
        super().__init__()
        self.first = RecurrentQCritic(
            observation_dim,
            action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )
        self.second = RecurrentQCritic(
            observation_dim,
            action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )


@dataclass(frozen=True)
class PairedCriticFit:
    model: PairedRecurrentTwinCritic
    target_scale: float
    initial_loss: float
    final_loss: float
    maximum_parameter_change: float
    all_finite: bool


def centered_action_targets(
    outcomes: np.ndarray,
    *,
    higher_is_better: bool,
    scale: float | None = None,
) -> tuple[np.ndarray, float]:
    """Remove state value so training focuses on within-history action choice."""

    values = np.asarray(outcomes, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or not np.all(np.isfinite(values)):
        raise ValueError("outcomes must be a finite history-by-action matrix")
    objective = values if higher_is_better else -values
    centered = objective - np.mean(objective, axis=1, keepdims=True)
    if scale is None:
        scale = float(np.std(centered))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("paired action targets have no usable variation")
    return (centered / scale).astype(np.float32), float(scale)


def _history_predictions(
    critic: RecurrentQCritic,
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    history_lengths: np.ndarray,
    candidate_actions: torch.Tensor,
    indices: Sequence[int],
) -> torch.Tensor:
    rows = []
    for raw_index in indices:
        index = int(raw_index)
        length = int(history_lengths[index])
        encoded, _ = critic.encode(
            observations[index : index + 1, :length],
            previous_actions[index : index + 1, :length],
        )
        actions = candidate_actions[index : index + 1]
        state = encoded[:, -1:].expand(-1, actions.shape[1], -1)
        rows.append(critic.values_from_encoded(state, actions).squeeze(-1))
    return torch.cat(rows, dim=0)


def predict_twin_values(
    model: PairedRecurrentTwinCritic,
    observations: np.ndarray,
    previous_actions: np.ndarray,
    history_lengths: np.ndarray,
    candidate_actions: np.ndarray,
    *,
    indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observations_t = torch.as_tensor(observations, dtype=torch.float32)
    previous_t = torch.as_tensor(previous_actions, dtype=torch.float32)
    actions_t = torch.as_tensor(candidate_actions, dtype=torch.float32)
    selected = tuple(range(len(history_lengths))) if indices is None else tuple(indices)
    model.eval()
    with torch.no_grad():
        first = _history_predictions(
            model.first,
            observations_t,
            previous_t,
            history_lengths,
            actions_t,
            selected,
        )
        second = _history_predictions(
            model.second,
            observations_t,
            previous_t,
            history_lengths,
            actions_t,
            selected,
        )
        conservative = torch.minimum(first, second)
    return (
        first.cpu().numpy().astype(np.float64),
        second.cpu().numpy().astype(np.float64),
        conservative.cpu().numpy().astype(np.float64),
    )


def fit_paired_recurrent_twin_critic(
    observations: np.ndarray,
    previous_actions: np.ndarray,
    history_lengths: np.ndarray,
    candidate_actions: np.ndarray,
    targets: np.ndarray,
    *,
    train_indices: Sequence[int],
    seed: int,
    updates: int = 1500,
    learning_rate: float = 3e-4,
) -> PairedCriticFit:
    observations = np.asarray(observations, dtype=np.float32)
    previous_actions = np.asarray(previous_actions, dtype=np.float32)
    history_lengths = np.asarray(history_lengths, dtype=np.int64)
    candidate_actions = np.asarray(candidate_actions, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    selected = tuple(int(index) for index in train_indices)
    if not selected or updates <= 0 or learning_rate <= 0.0:
        raise ValueError("training indices, updates and learning rate are required")
    if observations.ndim != 3 or previous_actions.ndim != 3:
        raise ValueError("histories must have batch, time and feature axes")
    if observations.shape[:2] != previous_actions.shape[:2]:
        raise ValueError("observation and previous-action histories must align")
    if candidate_actions.ndim != 3 or targets.shape != candidate_actions.shape[:2]:
        raise ValueError("candidate actions and targets must align")
    if len(history_lengths) != len(observations) or len(candidate_actions) != len(observations):
        raise ValueError("all paired-Critic arrays must share the history axis")
    if np.any(history_lengths <= 0) or np.any(history_lengths > observations.shape[1]):
        raise ValueError("history lengths exceed the padded history array")
    if not all(
        np.all(np.isfinite(value))
        for value in (observations, previous_actions, candidate_actions, targets)
    ):
        raise ValueError("paired-Critic arrays must be finite")

    torch.manual_seed(int(seed))
    model = PairedRecurrentTwinCritic(
        observations.shape[2], candidate_actions.shape[2]
    )
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    observations_t = torch.as_tensor(observations)
    previous_t = torch.as_tensor(previous_actions)
    actions_t = torch.as_tensor(candidate_actions)
    targets_t = torch.as_tensor(targets[np.asarray(selected, dtype=np.int64)])

    losses: list[float] = []
    model.train()
    for _ in range(int(updates)):
        first = _history_predictions(
            model.first,
            observations_t,
            previous_t,
            history_lengths,
            actions_t,
            selected,
        )
        second = _history_predictions(
            model.second,
            observations_t,
            previous_t,
            history_lengths,
            actions_t,
            selected,
        )
        loss = 0.5 * ((first - targets_t).square().mean() + (second - targets_t).square().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach().cpu().item())
        losses.append(value)
        if not np.isfinite(value):
            break

    maximum_change = max(
        float(torch.max(torch.abs(old - new.detach())).cpu().item())
        for old, new in zip(before, model.parameters(), strict=True)
    )
    all_finite = bool(
        len(losses) == int(updates)
        and np.all(np.isfinite(losses))
        and all(torch.isfinite(parameter).all() for parameter in model.parameters())
    )
    return PairedCriticFit(
        model=model,
        target_scale=1.0,
        initial_loss=losses[0],
        final_loss=losses[-1],
        maximum_parameter_change=maximum_change,
        all_finite=all_finite,
    )
