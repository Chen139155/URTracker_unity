import pytest
import torch

from v10_candidates.discrete_history_critic import (
    DiscreteHistoryCritic,
    centered_action_returns,
)


def test_discrete_history_critic_outputs_one_value_per_action() -> None:
    model = DiscreteHistoryCritic(19, 7)
    values = model(torch.zeros(3, 8, 19), torch.zeros(3, 8, 1))
    assert values.shape == (3, 7)
    assert torch.isfinite(values).all()


def test_discrete_history_critic_rejects_hidden_patient_fields() -> None:
    model = DiscreteHistoryCritic(19, 7)
    with pytest.raises(ValueError):
        model(torch.zeros(2, 8, 20), torch.zeros(2, 8, 1))


def test_centered_action_returns_preserves_action_differences() -> None:
    returns = torch.tensor([[1.0, 3.0, 2.0], [-10.0, -7.0, -9.0]])
    centered = centered_action_returns(returns)
    torch.testing.assert_close(centered.mean(dim=1), torch.zeros(2))
    torch.testing.assert_close(centered[:, 1] - centered[:, 0], torch.tensor([2.0, 3.0]))
