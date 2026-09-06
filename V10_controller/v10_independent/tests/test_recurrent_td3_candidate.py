from __future__ import annotations

import numpy as np
import torch

from v10_candidates.recurrent_sac import EpisodeSequenceReplay, RecurrentGaussianActor
from v10_candidates.recurrent_td3 import RecurrentTD3Learner


def _replay(seed: int = 13) -> EpisodeSequenceReplay:
    rng = np.random.default_rng(seed)
    replay = EpisodeSequenceReplay(13, 1, seed=seed)
    for episode_index in range(3):
        observations = rng.normal(size=(51, 13)).astype(np.float32)
        actions = rng.uniform(-1.0, 1.0, size=(50, 1)).astype(np.float32)
        components = -rng.uniform(0.0, 0.2, size=(50, 3)).astype(np.float32)
        terminated = np.zeros(50, dtype=bool)
        truncated = np.zeros(50, dtype=bool)
        truncated[-1] = True
        replay.add_episode(
            session_id=f"episode-{episode_index}",
            scenario_group_id=f"group-{episode_index}",
            observations=observations,
            commanded_actions=actions,
            executed_actions=actions.copy(),
            rewards=np.sum(components, axis=1),
            reward_components=components,
            terminated=terminated,
            truncated=truncated,
        )
    return replay


def test_td3_has_no_entropy_and_uses_delayed_actor_updates() -> None:
    learner = RecurrentTD3Learner(13, 1, seed=4)
    replay = _replay()
    first = learner.update(replay.sample(8))
    second = learner.update(replay.sample(8))
    assert learner.parameter_summary()["entropy"] == 0
    assert not first.actor_updated
    assert first.actor_loss is None
    assert second.actor_updated
    assert second.actor_loss is not None
    assert learner.update_count == 2
    assert learner.actor_update_count == 1
    assert first.all_finite and second.all_finite


def test_td3_target_networks_change_only_on_delayed_update() -> None:
    learner = RecurrentTD3Learner(13, 1, seed=5)
    replay = _replay()
    before = [parameter.detach().clone() for parameter in learner.target_actor.parameters()]
    learner.update(replay.sample(8))
    assert all(
        torch.equal(old, new)
        for old, new in zip(before, learner.target_actor.parameters(), strict=True)
    )
    learner.update(replay.sample(8))
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, learner.target_actor.parameters(), strict=True)
    )


def test_td3_phase0_actor_path_matches_sac_deterministic_actor() -> None:
    torch.manual_seed(9)
    sac_actor = RecurrentGaussianActor(13, 1)
    learner = RecurrentTD3Learner(13, 1, seed=10)
    state = {
        "actor": sac_actor.state_dict(),
        "critics": learner.critics.state_dict(),
        "target_critics": learner.target_critics.state_dict(),
        "update_count": 0,
    }
    learner.load_phase0_sac_state(state)
    observations = torch.randn(2, 7, 13)
    previous_actions = torch.randn(2, 7, 1).clamp(-1.0, 1.0)
    with torch.no_grad():
        expected, _ = sac_actor.deterministic(observations, previous_actions)
        actual, _ = learner.actor(observations, previous_actions)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_td3_action_and_critic_interfaces_are_finite() -> None:
    learner = RecurrentTD3Learner(13, 1, seed=11)
    rng = np.random.default_rng(11)
    observations = rng.normal(size=(9, 13)).astype(np.float32)
    previous = rng.uniform(-1.0, 1.0, size=(9, 1)).astype(np.float32)
    candidates = np.asarray([[-1.0], [0.0], [1.0]], dtype=np.float32)
    hidden = None
    action = np.zeros(1, dtype=np.float32)
    for observation in observations:
        action, hidden = learner.deterministic_action(observation, action, hidden)
        assert np.all(np.isfinite(action))
        assert np.all(np.abs(action) <= 1.0)
    values = learner.critic_action_values(observations, previous, candidates)
    assert values.shape == (3,)
    assert np.all(np.isfinite(values))

