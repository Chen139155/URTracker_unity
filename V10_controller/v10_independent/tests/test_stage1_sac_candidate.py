from __future__ import annotations

import numpy as np
import torch

from v10_candidates.recurrent_sac import EpisodeSequenceReplay
from v10_candidates.stage1_sac import Stage1SACLearner


def _replay(seed: int = 7) -> EpisodeSequenceReplay:
    rng = np.random.default_rng(seed)
    replay = EpisodeSequenceReplay(19, 1, seed=seed)
    for episode_index in range(3):
        observations = rng.normal(size=(51, 19)).astype(np.float32)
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


def test_stage1_parameter_matching_matches_registered_counts() -> None:
    feedforward = Stage1SACLearner("feedforward", 19, 1, seed=1)
    recurrent = Stage1SACLearner("recurrent", 19, 1, seed=1)
    assert feedforward.parameter_summary()["actor"] == 6170
    assert feedforward.parameter_summary()["twin_critics"] == 12322
    assert recurrent.parameter_summary()["actor"] == 6306
    assert recurrent.parameter_summary()["twin_critics"] == 12610
    assert feedforward.parameter_summary()["target_critics"] == 0
    assert recurrent.parameter_summary()["target_critics"] == 0


def test_shared_sac_update_is_finite_for_both_architectures() -> None:
    replay = _replay()
    for architecture in ("feedforward", "recurrent"):
        learner = Stage1SACLearner(architecture, 19, 1, seed=3)
        before = [parameter.detach().clone() for parameter in learner.target_critics.parameters()]
        result = learner.update(replay.sample(8))
        assert result.all_finite
        assert learner.update_count == 1
        assert any(
            not torch.equal(old, new)
            for old, new in zip(before, learner.target_critics.parameters(), strict=True)
        )


def test_online_action_interfaces_remain_inside_normalized_bounds() -> None:
    observation = np.zeros(19, dtype=np.float32)
    previous_action = np.zeros(1, dtype=np.float32)
    for architecture in ("feedforward", "recurrent"):
        learner = Stage1SACLearner(architecture, 19, 1, seed=5)
        hidden = None
        for _ in range(10):
            action, hidden = learner.stochastic_action(
                observation, previous_action, hidden
            )
            assert action.shape == (1,)
            assert np.all(np.isfinite(action))
            assert np.all(np.abs(action) <= 1.0)
            previous_action = action


def test_critic_action_values_cover_candidates_for_both_architectures() -> None:
    rng = np.random.default_rng(31)
    observations = rng.normal(size=(9, 19)).astype(np.float32)
    previous_actions = rng.uniform(-1.0, 1.0, size=(9, 1)).astype(np.float32)
    candidates = np.asarray([[-1.0], [0.0], [1.0]], dtype=np.float32)
    for architecture in ("feedforward", "recurrent"):
        learner = Stage1SACLearner(architecture, 19, 1, seed=11)
        values = learner.critic_action_values(
            observations, previous_actions, candidates
        )
        assert values.shape == (3,)
        assert np.all(np.isfinite(values))


def test_feedforward_critic_values_depend_only_on_latest_state() -> None:
    rng = np.random.default_rng(32)
    observations = rng.normal(size=(7, 19)).astype(np.float32)
    previous_actions = rng.uniform(-1.0, 1.0, size=(7, 1)).astype(np.float32)
    candidates = np.asarray([[-0.5], [0.5]], dtype=np.float32)
    changed = observations.copy()
    changed[:-1] *= -3.0
    learner = Stage1SACLearner("feedforward", 19, 1, seed=12)

    first = learner.critic_action_values(observations, previous_actions, candidates)
    second = learner.critic_action_values(changed, previous_actions, candidates)

    np.testing.assert_allclose(first, second, rtol=0.0, atol=0.0)


def test_stage1_recurrent_state_records_critic_head_activation() -> None:
    historical = Stage1SACLearner("recurrent", 19, 1, seed=13)
    candidate = Stage1SACLearner(
        "recurrent",
        19,
        1,
        seed=13,
        critic_head_activation="silu",
    )
    assert historical.state_dict()["critic_head_activation"] == "tanh"
    assert candidate.state_dict()["critic_head_activation"] == "silu"
    assert isinstance(candidate.critics.first.value[1], torch.nn.SiLU)


def test_recurrent_critic_value_normalization_is_validated_and_recorded() -> None:
    learner = Stage1SACLearner(
        "recurrent",
        19,
        1,
        seed=19,
        critic_head_activation="silu",
        critic_value_mean=-1200.0,
        critic_value_scale=350.0,
    )
    assert learner.state_dict()["critic_value_mean"] == -1200.0
    assert learner.state_dict()["critic_value_scale"] == 350.0
    value = torch.tensor([-2.0, 0.0, 1.5])
    torch.testing.assert_close(
        learner._critic_to_actual(value),
        torch.tensor([-1900.0, -1200.0, -675.0]),
    )
    with np.testing.assert_raises(ValueError):
        Stage1SACLearner("recurrent", 19, 1, seed=20, critic_value_scale=0.0)
    with np.testing.assert_raises(ValueError):
        Stage1SACLearner("feedforward", 19, 1, seed=20, critic_head_activation="silu")


def test_recurrent_update_reports_actual_not_normalized_q_target() -> None:
    replay = _replay(seed=33)
    learner = Stage1SACLearner(
        "recurrent",
        19,
        1,
        seed=34,
        critic_head_activation="silu",
        critic_value_mean=-1200.0,
        critic_value_scale=350.0,
    )
    result = learner.update(replay.sample(8))
    assert result.all_finite
    assert result.q_target_mean < -500.0
