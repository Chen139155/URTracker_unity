import numpy as np
import torch

from v10_candidates.discrete_recurrent_sac import (
    DiscreteRecurrentSAC,
    HistoryTransitionReplay,
    OrderedHistory,
)


def _filled_replay() -> HistoryTransitionReplay:
    replay = HistoryTransitionReplay(3, 7, 4, capacity=64, seed=4)
    for index in range(32):
        history = OrderedHistory(3, 7, 4)
        history.append(np.asarray([index / 32, 0.2, -0.1], dtype=np.float32), None)
        state = history.snapshot()
        action = index % 7
        history.append(np.asarray([(index + 1) / 32, 0.1, 0.0], dtype=np.float32), action)
        replay.add(
            observations=state[0],
            previous_actions=state[1],
            valid=state[2],
            action=action,
            reward=float(action == 3),
            next_observations=history.observations,
            next_previous_actions=history.previous_actions,
            next_valid=history.valid,
            terminated=index % 8 == 7,
        )
    return replay


def test_ordered_history_marks_padding_and_previous_action():
    history = OrderedHistory(2, 7, 3)
    history.append(np.asarray([0.2, -0.1]), None)
    history.append(np.asarray([0.3, -0.2]), 5)
    assert np.array_equal(history.valid, [0.0, 1.0, 1.0])
    assert np.array_equal(history.previous_actions, [7, 7, 5])
    assert np.allclose(history.observations[-1], [0.3, -0.2])


def test_joint_update_changes_actor_and_both_critics():
    torch.set_num_threads(1)
    replay = _filled_replay()
    learner = DiscreteRecurrentSAC(3, 7, seed=9)
    actor_before = [value.detach().clone() for value in learner.actor.parameters()]
    first_before = [value.detach().clone() for value in learner.critics.first.parameters()]
    second_before = [value.detach().clone() for value in learner.critics.second.parameters()]
    result = learner.update(replay.sample(16))
    assert result.all_finite
    assert learner.update_count == 1
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, learner.actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(first_before, learner.critics.first.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(second_before, learner.critics.second.parameters()))


def test_initial_policy_is_uniform_over_seven_actions():
    learner = DiscreteRecurrentSAC(3, 7, seed=2)
    history = OrderedHistory(3, 7, 4)
    history.append(np.asarray([0.1, 0.2, 0.3]), None)
    probabilities = learner.action_probabilities(*history.snapshot())
    assert np.allclose(probabilities, np.full(7, 1.0 / 7.0), atol=1e-7)
    assert np.isclose(probabilities.sum(), 1.0)
