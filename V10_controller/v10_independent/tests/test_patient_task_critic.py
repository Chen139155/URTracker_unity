from __future__ import annotations

import numpy as np
import torch

from scripts.train_matched_patient_task_critic_v10 import _normalized_action_grid
from v10_candidates.patient_task_critic import (
    SequentialTwinTaskCritic,
    action_selection_summary,
    branch_action_schedule,
    center_action_returns,
    pairwise_action_ranking_loss,
)
from v10_env.config import V10EnvConfig


def test_branch_schedule_changes_only_the_candidate_run() -> None:
    schedule = tuple(float(index) for index in range(10))
    changed = branch_action_schedule(schedule, -0.4, candidate_index=4)
    assert changed[:4] == schedule[:4]
    assert changed[4] == -0.4
    assert changed[5:] == schedule[5:]


def test_centered_returns_have_zero_statewise_mean() -> None:
    returns = np.arange(21, dtype=np.float64).reshape(3, 7)
    centered = center_action_returns(returns)
    np.testing.assert_allclose(np.mean(centered, axis=1), 0.0, atol=1e-12)


def test_pairwise_ranking_loss_prefers_correct_action_order() -> None:
    measured = torch.arange(7, dtype=torch.float32).reshape(1, 7)
    correct = pairwise_action_ranking_loss(measured, measured)
    reversed_scores = pairwise_action_ranking_loss(torch.flip(measured, dims=(1,)), measured)
    assert correct < reversed_scores


def test_pairwise_ranking_loss_ignores_tied_pairs() -> None:
    measured = torch.zeros(2, 7, dtype=torch.float32)
    scores = torch.randn(2, 7, dtype=torch.float32, requires_grad=True)
    loss = pairwise_action_ranking_loss(scores, measured)
    loss.backward()
    assert float(loss.detach()) == 0.0
    assert torch.count_nonzero(scores.grad) == 0


def test_sequential_twin_critic_has_independent_scalar_outputs() -> None:
    model = SequentialTwinTaskCritic(observation_dim=19)
    history = torch.zeros(5, 4, 19)
    action = torch.zeros(5, 1)
    first, second = model(history, action)
    assert first.shape == (5, 1)
    assert second.shape == (5, 1)
    assert model.first.output[-1].weight.data_ptr() != model.second.output[-1].weight.data_ptr()


def test_action_summary_distinguishes_supported_and_unsupported_boundaries() -> None:
    residuals = np.asarray([-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0])
    returns = np.asarray(
        [
            [0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ]
    )
    predictions = np.asarray(
        [
            [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ]
    )
    result = action_selection_summary(
        returns,
        predictions,
        residuals,
        np.asarray(["patient_a", "patient_b"]),
    ).summary
    assert result["selected_boundary_fraction"] == 1.0
    assert result["unsupported_boundary_fraction"] == 0.5


def test_formal_collector_builds_grid_from_environment_action_contract() -> None:
    config = V10EnvConfig.from_yaml("configs/v10_default.yaml")
    grid = _normalized_action_grid(config)
    assert grid.shape == (7, 1)
    np.testing.assert_allclose(grid[[0, -1], 0], [-1.0, 1.0])
