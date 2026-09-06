from __future__ import annotations

import torch

from v10_candidates.value_advantage_critic import RecurrentValueAdvantageCritic


def test_value_advantage_decomposition_is_centered_and_absolute() -> None:
    torch.manual_seed(17)
    model = RecurrentValueAdvantageCritic(13, 1)
    observations = torch.randn(4, 31, 13)
    previous_actions = torch.randn(4, 31, 1)
    candidates = torch.linspace(-1.0, 1.0, 8).reshape(1, 8, 1).expand(4, -1, -1)
    value, advantage, q_value = model.decompose(
        observations, previous_actions, candidates
    )
    assert value.shape == (4,)
    assert advantage.shape == (4, 8)
    assert q_value.shape == (4, 8)
    assert torch.allclose(advantage.mean(dim=1), torch.zeros(4), atol=1e-7)
    assert torch.allclose(q_value.mean(dim=1), value, atol=1e-7)
