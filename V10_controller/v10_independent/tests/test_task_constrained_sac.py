import numpy as np
import pytest
import torch

from v10_candidates.task_constrained_sac import TaskConstrainedSACLearner
from v10_candidates.task_standard_replay import TaskStandardEpisodeSequenceReplay


def _episode(error_m: float):
    rng = np.random.default_rng(5)
    observations = rng.normal(size=(7, 3)).astype(np.float32)
    actions = rng.uniform(-0.5, 0.5, size=(6, 1)).astype(np.float32)
    components = np.column_stack(
        (
            np.full(6, -3.0),
            np.full(6, -0.4),
            np.full(6, -0.02),
        )
    )
    return {
        "observations": observations,
        "commanded_actions": actions,
        "executed_actions": actions.copy(),
        "rewards": np.sum(components, axis=1),
        "reward_components": components,
        "terminated": np.zeros(6, dtype=bool),
        "truncated": np.array([False, False, False, False, False, True]),
        "tracking_violation_counts": np.full(
            6, 25 if error_m > 0.020 else 0, dtype=np.int64
        ),
        "tracking_sample_counts": np.full(6, 25, dtype=np.int64),
    }


def test_task_standard_replay_preserves_normalized_tracking_cost() -> None:
    replay = TaskStandardEpisodeSequenceReplay(
        3,
        1,
        burn_in_steps=1,
        unroll_steps=3,
        expected_episode_steps=6,
        seed=2,
    )
    replay.add_episode(session_id="a", scenario_group_id="g", **_episode(0.030))
    batch = replay.sample(2)
    np.testing.assert_allclose(batch.tracking_violation_fractions, 1.0)
    np.testing.assert_array_equal(batch.tracking_sample_counts, 25)


def test_task_standard_replay_rejects_a_nonphysical_block_mean() -> None:
    replay = TaskStandardEpisodeSequenceReplay(
        3,
        1,
        burn_in_steps=1,
        unroll_steps=3,
        expected_episode_steps=6,
        seed=2,
    )
    episode = _episode(0.030)
    episode["tracking_sample_counts"][2] = 1
    with pytest.raises(ValueError, match="physical sample count"):
        replay.add_episode(session_id="a", scenario_group_id="g", **episode)


def test_constrained_update_is_finite_and_uses_separate_objectives() -> None:
    torch.set_num_threads(1)
    replay = TaskStandardEpisodeSequenceReplay(
        3,
        1,
        burn_in_steps=1,
        unroll_steps=3,
        expected_episode_steps=6,
        seed=2,
    )
    replay.add_episode(session_id="a", scenario_group_id="g", **_episode(0.030))
    learner = TaskConstrainedSACLearner(
        3,
        1,
        seed=7,
        macro_gamma=0.99,
        critic_head_activation="silu",
    )
    before_tracking = [
        parameter.detach().clone() for parameter in learner.tracking_critics.parameters()
    ]
    result = learner.update(replay.sample(2))
    assert result.all_finite
    assert learner.update_count == 1
    assert not result.constraint_multiplier_updated
    assert learner.constraint_multiplier_update_count == 0
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            before_tracking, learner.tracking_critics.parameters(), strict=True
        )
    )
    state = learner.state_dict()
    assert state["objective"] == "task_qualified_then_minimum_assistance"
    assert "tracking_critics" in state
    assert "log_lagrange" in state


def test_constraint_multiplier_updates_once_per_complete_session() -> None:
    learner = TaskConstrainedSACLearner(
        3,
        1,
        seed=7,
        macro_gamma=0.99,
        critic_head_activation="silu",
    )
    before = float(learner.lagrange_multiplier.detach())
    with pytest.raises(ValueError, match="completed session"):
        learner.update_constraint_multiplier(
            session_id="episode-1",
            complete_session_tracking_errors_m=np.full(100, 0.030),
            session_ended=False,
        )
    result = learner.update_constraint_multiplier(
        session_id="episode-1",
        complete_session_tracking_errors_m=np.full(100, 0.030),
        session_ended=True,
    )
    assert result.all_finite
    assert result.session_tracking_violation_fraction == pytest.approx(1.0)
    assert result.constraint_violation == pytest.approx(0.5)
    assert result.lagrange_multiplier_before == pytest.approx(before)
    assert result.lagrange_multiplier_after > before
    assert learner.constraint_multiplier_update_count == 1
    with pytest.raises(ValueError, match="already updated"):
        learner.update_constraint_multiplier(
            session_id="episode-1",
            complete_session_tracking_errors_m=np.full(100, 0.030),
            session_ended=True,
        )


def test_tracking_target_uses_normalized_discounted_average() -> None:
    target = TaskConstrainedSACLearner.tracking_value_target(
        torch.tensor([[[0.6]]]),
        torch.tensor([[[1.0]]]),
        torch.tensor([[[0.4]]]),
        torch.tensor([[[0.8]]]),
        0.9,
    )
    torch.testing.assert_close(target, torch.tensor([[[0.78]]]))


def test_assistance_reward_excludes_tracking_component() -> None:
    components = torch.tensor([[[-9.0, -0.4, -0.1]]])
    reward = TaskConstrainedSACLearner.assistance_rewards(components)
    torch.testing.assert_close(reward, torch.tensor([[-0.5]]))
