import torch

from v10_candidates.cost_sensitive_action_ranker import (
    return_gap_weighted_pairwise_ranking_loss,
)


def test_correct_order_has_lower_cost_sensitive_loss() -> None:
    measured = torch.tensor([[3.0, 2.0, 1.0]])
    correct = return_gap_weighted_pairwise_ranking_loss(measured, measured)
    reversed_loss = return_gap_weighted_pairwise_ranking_loss(-measured, measured)
    assert correct < reversed_loss


def test_large_return_inversion_costs_more_than_near_tie() -> None:
    measured = torch.tensor([[10.0, 9.9, 0.0]])
    near_tie_wrong = torch.tensor([[9.9, 10.0, 0.0]])
    large_gap_wrong = torch.tensor([[0.0, 9.9, 10.0]])
    near_loss = return_gap_weighted_pairwise_ranking_loss(near_tie_wrong, measured)
    large_loss = return_gap_weighted_pairwise_ranking_loss(large_gap_wrong, measured)
    assert large_loss > near_loss


def test_per_state_gap_normalization_is_return_scale_invariant() -> None:
    scores = torch.tensor([[0.4, -0.2, 0.1], [-0.3, 0.5, 0.0]])
    measured = torch.tensor([[2.0, -1.0, 0.5], [-4.0, 3.0, 1.0]])
    base = return_gap_weighted_pairwise_ranking_loss(scores, measured)
    scaled = return_gap_weighted_pairwise_ranking_loss(scores, measured * 100.0)
    torch.testing.assert_close(base, scaled)


def test_all_tied_state_has_zero_loss() -> None:
    scores = torch.tensor([[2.0, -1.0, 0.5]])
    measured = torch.ones_like(scores)
    loss = return_gap_weighted_pairwise_ranking_loss(scores, measured)
    torch.testing.assert_close(loss, torch.tensor(0.0))

