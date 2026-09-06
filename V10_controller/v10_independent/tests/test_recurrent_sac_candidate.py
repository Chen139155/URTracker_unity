from __future__ import annotations

import numpy as np
import pytest
import torch

from v10_candidates.recurrent_sac import (
    EpisodeSequenceReplay,
    RecurrentGaussianActor,
    RecurrentTwinCritic,
    frozen_target_copy,
)


def _episode(seed: int, steps: int = 50) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    observations = rng.normal(size=(steps + 1, 19)).astype(np.float32)
    actions = rng.uniform(-1.0, 1.0, size=(steps, 1)).astype(np.float32)
    components = -rng.uniform(size=(steps, 3)).astype(np.float32)
    terminated = np.zeros(steps, dtype=bool)
    truncated = np.zeros(steps, dtype=bool)
    truncated[-1] = True
    return {
        "observations": observations,
        "commanded_actions": actions,
        "executed_actions": actions.copy(),
        "rewards": components.sum(axis=1),
        "reward_components": components,
        "terminated": terminated,
        "truncated": truncated,
    }


def test_sequence_replay_preserves_episode_boundaries_and_masks_burn_in() -> None:
    replay = EpisodeSequenceReplay(19, 1, seed=41)
    for index in range(2):
        replay.add_episode(
            session_id=f"session-{index}",
            scenario_group_id=f"group-{index}",
            **_episode(index),
        )
    batch = replay.sample(32)
    assert batch.observations.shape == (32, 13, 19)
    assert batch.commanded_actions.shape == (32, 12, 1)
    assert np.all(np.diff(batch.decision_indices, axis=1) == 1)
    assert np.all(batch.decision_indices >= 0)
    assert np.all(batch.decision_indices < 50)
    assert not np.any(batch.loss_mask[:, :4])
    assert np.all(batch.loss_mask[:, 4:])
    np.testing.assert_array_equal(batch.bootstrap_mask, ~batch.terminated)


def test_finite_episode_replay_stops_bootstrap_at_time_limit() -> None:
    replay = EpisodeSequenceReplay(
        19,
        1,
        burn_in_steps=1,
        unroll_steps=49,
        bootstrap_time_limits=False,
        seed=42,
    )
    replay.add_episode(
        session_id="finite-session",
        scenario_group_id="finite-group",
        **_episode(42),
    )

    batch = replay.sample(1)

    assert replay.bootstrap_time_limits is False
    assert np.all(batch.bootstrap_mask[0, :-1] == 1.0)
    assert batch.truncated[0, -1]
    assert batch.bootstrap_mask[0, -1] == 0.0


def test_replay_rejects_early_episode_end() -> None:
    replay = EpisodeSequenceReplay(19, 1)
    episode = _episode(2)
    episode["terminated"][10] = True
    with pytest.raises(ValueError, match="cannot end before"):
        replay.add_episode(
            session_id="early",
            scenario_group_id="group",
            **episode,
        )


def test_replay_preserves_large_reward_decomposition_before_tensor_cast() -> None:
    replay = EpisodeSequenceReplay(19, 1)
    episode = _episode(3)
    components = np.zeros((50, 3), dtype=np.float64)
    components[:, 0] = -159.85812377929688
    components[:, 1] = -10.8230619430542
    episode["reward_components"] = components
    episode["rewards"] = components.sum(axis=1)

    replay.add_episode(
        session_id="large-reward",
        scenario_group_id="group",
        **episode,
    )

    assert replay.episode_count == 1


def test_recurrent_actor_step_matches_full_ordered_sequence() -> None:
    torch.manual_seed(7)
    actor = RecurrentGaussianActor(19, 1)
    observations = torch.randn(3, 13, 19)
    previous_actions = torch.randn(3, 13, 1).clamp(-1.0, 1.0)
    with torch.no_grad():
        full, _ = actor.deterministic(observations, previous_actions)
        hidden = None
        stepped = []
        for index in range(13):
            action, hidden = actor.step(
                observations[:, index],
                previous_actions[:, index],
                hidden,
            )
            stepped.append(action)
    torch.testing.assert_close(torch.stack(stepped, dim=1), full, rtol=0.0, atol=1e-7)


def test_twin_critics_are_independent_and_target_is_frozen() -> None:
    torch.manual_seed(9)
    critics = RecurrentTwinCritic(19, 1)
    target = frozen_target_copy(critics)
    observations = torch.randn(4, 12, 19)
    previous_actions = torch.randn(4, 12, 1).clamp(-1.0, 1.0)
    actions = torch.randn(4, 12, 1).clamp(-1.0, 1.0)
    first, second = critics(observations, previous_actions, actions)
    assert first.shape == (4, 12, 1)
    assert second.shape == first.shape
    assert not torch.equal(first, second)
    assert all(not parameter.requires_grad for parameter in target.parameters())
    for source, copied in zip(critics.parameters(), target.parameters(), strict=True):
        torch.testing.assert_close(source, copied, rtol=0.0, atol=0.0)


def test_recurrent_critic_head_activation_is_explicit_and_finite() -> None:
    default = RecurrentTwinCritic(19, 1)
    assert isinstance(default.first.value[1], torch.nn.Tanh)
    for name, expected in (("silu", torch.nn.SiLU), ("relu", torch.nn.ReLU)):
        critics = RecurrentTwinCritic(19, 1, head_activation=name)
        assert critics.head_activation == name
        assert isinstance(critics.first.value[1], expected)
        assert isinstance(critics.second.value[1], expected)
        observations = torch.randn(3, 5, 19)
        previous_actions = torch.randn(3, 5, 1).clamp(-1.0, 1.0)
        actions = torch.randn(3, 5, 1).clamp(-1.0, 1.0)
        first, second = critics(observations, previous_actions, actions)
        assert bool(torch.isfinite(first).all())
        assert bool(torch.isfinite(second).all())
        assert not torch.equal(first, second)


def test_recurrent_critic_rejects_unknown_head_activation() -> None:
    with pytest.raises(ValueError, match="unknown Critic head activation"):
        RecurrentTwinCritic(19, 1, head_activation="gelu")  # type: ignore[arg-type]
