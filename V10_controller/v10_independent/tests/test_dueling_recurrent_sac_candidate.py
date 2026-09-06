import numpy as np
import torch

from v10_candidates.dueling_recurrent_sac import (
    DuelingRecurrentQCritic,
    DuelingRecurrentSACLearner,
)
from v10_candidates.stage1_sac import Stage1SACLearner


GRID = np.asarray([[-1.0], [-0.7777778], [-0.5555556], [-0.3333333], [-0.1111111], [0.4444444], [1.0]], dtype=np.float32)


def test_dueling_advantage_is_centered_on_registered_grid():
    critic = DuelingRecurrentQCritic(13, 1, GRID)
    encoded = torch.randn(3, 5, critic.hidden_dim)
    centered = critic.centered_advantages_on_grid(encoded)
    assert centered.shape == (3, 5, len(GRID), 1)
    assert torch.max(torch.abs(centered.mean(dim=2))).item() < 1e-6


def test_dueling_value_remains_differentiable_in_continuous_action():
    critic = DuelingRecurrentQCritic(13, 1, GRID)
    encoded = torch.randn(2, 4, critic.hidden_dim)
    actions = torch.full((2, 4, 1), 0.17, requires_grad=True)
    critic.values_from_encoded(encoded, actions).sum().backward()
    assert actions.grad is not None
    assert torch.isfinite(actions.grad).all()
    assert torch.linalg.vector_norm(actions.grad).item() > 0.0


def test_dueling_critic_is_parameter_matched_and_actor_initialization_is_exact():
    baseline = Stage1SACLearner("recurrent", 13, 1, seed=17)
    candidate = DuelingRecurrentSACLearner(13, 1, action_grid=GRID, seed=17)
    baseline_count = baseline.parameter_summary()["twin_critics"]
    candidate_count = candidate.parameter_summary()["twin_critics"]
    assert abs(candidate_count - baseline_count) / baseline_count < 0.01
    for left, right in zip(
        baseline.actor.parameters(), candidate.actor.parameters(), strict=True
    ):
        assert torch.equal(left, right)
