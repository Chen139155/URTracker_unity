"""Return-gap-sensitive objectives for matched same-state action branches."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def return_gap_weighted_pairwise_ranking_loss(
    scores: torch.Tensor,
    measured_returns: torch.Tensor,
) -> torch.Tensor:
    """Weight pairwise ordering errors by normalized same-state return gaps."""

    if scores.ndim != 2 or measured_returns.shape != scores.shape:
        raise ValueError("scores and measured_returns must have equal rank-2 shapes")
    if scores.shape[1] < 2:
        raise ValueError("at least two candidate actions are required")

    action_count = scores.shape[1]
    left, right = torch.triu_indices(
        action_count,
        action_count,
        offset=1,
        device=scores.device,
    )
    return_difference = measured_returns[:, left] - measured_returns[:, right]
    score_difference = scores[:, left] - scores[:, right]
    absolute_gap = torch.abs(return_difference)
    gap_sum = torch.sum(absolute_gap, dim=1, keepdim=True)
    weights = torch.where(
        gap_sum > 0.0,
        absolute_gap / torch.clamp_min(gap_sum, torch.finfo(scores.dtype).eps),
        torch.zeros_like(absolute_gap),
    )
    ordered_margin = torch.sign(return_difference) * score_difference
    state_loss = torch.sum(weights * F.softplus(-ordered_margin), dim=1)
    return torch.mean(state_loss)

