from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from v10_bridge.action_contract import ActionContract
from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import (
    ContinuousOrderedHistory,
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSAC,
    EqualCellContinuousReplay,
    RecoverySearchResult,
    continuous_recovery_search,
    continuous_task_first_candidate_search,
    qualified_block_therapeutic_reward,
)


class _ParabolicTwin(nn.Module):
    def __init__(self, minimum: float = 0.23, second_offset: float = 0.0) -> None:
        super().__init__()
        self.minimum = minimum
        self.second_offset = second_offset

    def forward(self, observations, previous_actions, actions):
        del observations, previous_actions
        first = (actions - self.minimum).square()
        second = first + self.second_offset
        return first, second


class _TrackingBandTwin(nn.Module):
    def forward(self, observations, previous_actions, actions):
        del observations, previous_actions
        value = actions.abs() - 0.30
        return value, value


class _TherapeuticPeakTwin(nn.Module):
    def forward(self, observations, previous_actions, actions):
        del observations, previous_actions
        value = -(actions - 0.20).square()
        return value, value


class _NeverFeasibleTwin(nn.Module):
    def forward(self, observations, previous_actions, actions):
        del observations, previous_actions
        value = actions.square() + 0.1
        return value, value


def _history(value: float = 0.0):
    observations = torch.full((1, 8, 13), value, dtype=torch.float32)
    previous = torch.zeros((1, 8, 1), dtype=torch.float32)
    valid = torch.ones((1, 8), dtype=torch.float32)
    return observations, previous, valid


def test_recovery_search_refines_to_off_grid_minimum() -> None:
    observations, previous, valid = _history()
    result = continuous_recovery_search(
        _ParabolicTwin(0.23), observations, previous, valid
    )
    assert bool(result.refined.item())
    assert abs(float(result.actions.item()) - 0.23) < 1e-4


def test_recovery_search_uses_conservative_twin_maximum() -> None:
    observations, previous, valid = _history()
    result = continuous_recovery_search(
        _ParabolicTwin(0.10, second_offset=0.4), observations, previous, valid
    )
    assert np.isclose(float(result.conservative_values.item()), 0.4, atol=1e-5)


def test_task_first_search_chooses_therapeutic_best_feasible_candidate() -> None:
    observations, previous, valid = _history()
    result = continuous_task_first_candidate_search(
        _TrackingBandTwin(),
        _TherapeuticPeakTwin(),
        observations,
        previous,
        valid,
    )
    assert bool(result.feasible.item())
    assert float(result.tracking_values.item()) <= 0.0
    assert np.isclose(float(result.actions.item()), 0.1875)


def test_task_first_search_reports_no_feasible_candidate() -> None:
    observations, previous, valid = _history()
    result = continuous_task_first_candidate_search(
        _NeverFeasibleTwin(),
        _TherapeuticPeakTwin(),
        observations,
        previous,
        valid,
    )
    assert not bool(result.feasible.item())


def test_qualified_reward_is_zero_outside_tolerance() -> None:
    reward, components = qualified_block_therapeutic_reward(
        block_median_error_m=0.021,
        patient_support_impulse_n_s=5.0,
        robot_support_impulse_n_s=1.0,
        executed_residual=1.2,
        previous_executed_residual=-0.8,
    )
    assert reward == 0.0
    assert components == {
        "qualified_gate": 0.0,
        "patient_minus_robot_support": 0.0,
        "applied_action_change": 0.0,
    }


def test_qualified_reward_matches_approved_formula() -> None:
    reward, components = qualified_block_therapeutic_reward(
        block_median_error_m=0.020,
        patient_support_impulse_n_s=4.0,
        robot_support_impulse_n_s=1.0,
        executed_residual=0.4,
        previous_executed_residual=0.1,
    )
    assert np.isclose(reward, 3.0 / 7.5 - 0.03)
    assert components["qualified_gate"] == 1.0


def test_history_keeps_raw_requested_action() -> None:
    history = ContinuousOrderedHistory(13, 8)
    history.append(np.ones(13), None)
    history.append(np.full(13, 2.0), 0.37)
    observations, actions, valid = history.snapshot()
    assert np.isclose(actions[-1, 0], 0.37)
    assert np.array_equal(valid[-2:], [1.0, 1.0])
    assert np.allclose(observations[-1], 2.0)


def _add_transition(replay, cell: str, action: float) -> None:
    observations = np.zeros((8, 13), dtype=np.float32)
    previous = np.zeros((8, 1), dtype=np.float32)
    valid = np.ones(8, dtype=np.float32)
    replay.add(
        observations=observations,
        previous_actions=previous,
        valid=valid,
        action=action,
        current_applied_action=0.0,
        next_observations=observations,
        next_previous_actions=previous,
        next_valid=valid,
        next_applied_action=action,
        tracking_signed_margin=0.2,
        therapeutic_reward=0.0,
        mode=TaskMode.RECOVERY,
        next_mode=TaskMode.RECOVERY,
        terminated=False,
        cell_key=cell,
    )


def test_equal_replay_samples_exactly_each_cell() -> None:
    replay = EqualCellContinuousReplay(
        13, 8, ("a", "b", "c"), capacity=32, seed=4
    )
    for count, cell in enumerate(("a", "b", "c"), start=1):
        for index in range(count):
            _add_transition(replay, cell, float(index) / 10.0)
    batch = replay.sample_equal(4)
    assert len(batch.cell_keys) == 12
    assert {cell: batch.cell_keys.count(cell) for cell in ("a", "b", "c")} == {
        "a": 4,
        "b": 4,
        "c": 4,
    }


def test_one_update_is_finite_and_respects_mode_masks() -> None:
    rng = np.random.default_rng(5)
    batch_size = 12
    observations = rng.normal(size=(batch_size, 8, 13)).astype(np.float32)
    previous = rng.uniform(-1, 1, size=(batch_size, 8, 1)).astype(np.float32)
    valid = np.ones((batch_size, 8), dtype=np.float32)
    batch = ContinuousTaskFirstBatch(
        observations=observations,
        previous_actions=previous,
        valid=valid,
        actions=rng.uniform(-1, 1, size=(batch_size, 1)).astype(np.float32),
        current_applied_actions=np.zeros((batch_size, 1), dtype=np.float32),
        next_observations=observations.copy(),
        next_previous_actions=previous.copy(),
        next_valid=valid.copy(),
        next_applied_actions=np.zeros((batch_size, 1), dtype=np.float32),
        tracking_signed_margins=np.full(batch_size, -1.0, dtype=np.float32),
        therapeutic_rewards=np.ones(batch_size, dtype=np.float32),
        modes=np.full(batch_size, 2, dtype=np.int64),
        next_modes=np.full(batch_size, 2, dtype=np.int64),
        terminated=np.zeros(batch_size, dtype=np.float32),
        cell_keys=tuple("cell" for _ in range(batch_size)),
    )
    learner = ContinuousTaskFirstSAC(
        13,
        action_contract=ActionContract("k_coupled_d_fixed_m_dk_m080_p120"),
        seed=6,
    )
    result = learner.update(batch)
    assert result.all_finite
    assert learner.update_count == 1
    assert 0.0 <= result.current_feasible_actor_fraction <= 1.0
    assert 0.0 <= result.target_actor_path_fraction <= 1.0


def test_deterministic_decision_keeps_time_axis_for_log_probability() -> None:
    learner = ContinuousTaskFirstSAC(
        13,
        action_contract=ActionContract("k_coupled_d_fixed_m_dk_m080_p120"),
        seed=7,
    )
    history = ContinuousOrderedHistory(13, 8)
    history.append(np.zeros(13, dtype=np.float32), None)
    decision = learner.decide(
        *history.snapshot(),
        mode=TaskMode.RECOVERY,
        current_applied_residual=0.0,
        deterministic=True,
    )
    assert -1.0 <= decision.selected_normalized_target <= 1.0
    assert decision.selection_branch == "measured_recovery"


@pytest.mark.parametrize(
    ("tracking_value", "expected_action", "expected_branch"),
    [
        (-0.1, 0.25, "qualified_continuous_actor"),
        (0.1, 0.75, "therapy_tracking_override"),
    ],
)
def test_therapy_decision_executes_actor_or_recovery_only(
    monkeypatch: pytest.MonkeyPatch,
    tracking_value: float,
    expected_action: float,
    expected_branch: str,
) -> None:
    learner = ContinuousTaskFirstSAC(
        13,
        action_contract=ActionContract("k_coupled_d_fixed_m_dk_m080_p120"),
        seed=8,
    )
    observations, previous, valid = _history()

    monkeypatch.setattr(
        learner,
        "_actor_action",
        lambda *args, **kwargs: (
            torch.tensor([[0.25]], dtype=torch.float32),
            torch.tensor([0.0], dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        "v10_candidates.continuous_task_first_sac.continuous_recovery_search",
        lambda *args, **kwargs: RecoverySearchResult(
            actions=torch.tensor([[0.75]], dtype=torch.float32),
            conservative_values=torch.tensor([-0.2], dtype=torch.float32),
            grid_indices=torch.tensor([56]),
            refined=torch.tensor([False]),
        ),
    )
    monkeypatch.setattr(
        "v10_candidates.continuous_task_first_sac._critic_last_values",
        lambda *args, **kwargs: (
            torch.tensor([tracking_value], dtype=torch.float32),
            torch.tensor([tracking_value], dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        "v10_candidates.continuous_task_first_sac.continuous_task_first_candidate_search",
        lambda *args, **kwargs: pytest.fail(
            "therapy deployment must not use therapeutic-Critic grid argmax"
        ),
    )

    decision = learner._decide_from_tensors(
        observations,
        previous,
        valid,
        mode=TaskMode.THERAPY,
        current_applied_residual=0.0,
        deterministic=True,
    )

    assert np.isclose(decision.selected_normalized_target, expected_action)
    assert decision.selection_branch == expected_branch
    assert decision.actor_proposal_feasible is (tracking_value <= 0.0)


def test_bellman_next_path_matches_deployed_actor_recovery_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = ContinuousTaskFirstSAC(
        13,
        action_contract=ActionContract("k_coupled_d_fixed_m_dk_m080_p120"),
        seed=9,
    )
    batch_size = 4
    next_actor = torch.tensor([[0.10], [0.20], [0.30], [0.40]])
    next_log_probability = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    recovery = torch.tensor([[-0.70], [-0.60], [-0.50], [-0.40]])
    feasibility = torch.tensor([-0.1, -0.1, -0.1, 0.1])

    monkeypatch.setattr(
        learner,
        "_actor_action",
        lambda *args, **kwargs: (next_actor, next_log_probability),
    )
    monkeypatch.setattr(
        "v10_candidates.continuous_task_first_sac.continuous_recovery_search",
        lambda *args, **kwargs: RecoverySearchResult(
            actions=recovery,
            conservative_values=torch.full((batch_size,), -0.2),
            grid_indices=torch.zeros(batch_size, dtype=torch.long),
            refined=torch.zeros(batch_size, dtype=torch.bool),
        ),
    )
    monkeypatch.setattr(
        "v10_candidates.continuous_task_first_sac._critic_last_values",
        lambda *args, **kwargs: (feasibility, feasibility),
    )
    monkeypatch.setattr(
        "v10_candidates.continuous_task_first_sac.continuous_task_first_candidate_search",
        lambda *args, **kwargs: pytest.fail(
            "Bellman therapy path must not use therapeutic-Critic grid argmax"
        ),
    )
    data = {
        "next_observations": torch.zeros((batch_size, 8, 13)),
        "next_previous_actions": torch.zeros((batch_size, 8, 1)),
        "next_valid": torch.ones((batch_size, 8)),
        "next_applied_actions": torch.tensor([[0.80], [0.70], [0.60], [0.50]]),
        "next_modes": torch.tensor([0, 1, 2, 2]),
    }

    selected, entropy_log_probability, actor_path = learner._target_next_path(data)

    assert torch.allclose(
        selected,
        torch.tensor([[-0.70], [0.70], [0.30], [-0.40]]),
    )
    assert torch.equal(actor_path, torch.tensor([False, False, True, False]))
    assert torch.allclose(entropy_log_probability, torch.tensor([0.0, 0.0, -3.0, 0.0]))
