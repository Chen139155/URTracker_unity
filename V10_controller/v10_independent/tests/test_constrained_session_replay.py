from __future__ import annotations

import numpy as np

from v10_bridge.action_contract import ActionContract
from v10_policy.constrained_session_replay import (
    ConstrainedActionScheduler,
    FixedReferenceActionScheduler,
    build_cyclic_grid_action_proposals,
    build_transition_balanced_grid_action_proposals,
)


def _scheduler() -> ConstrainedActionScheduler:
    return ConstrainedActionScheduler(
        np.asarray([[-1.0], [0.0], [1.0]], dtype=np.float32),
        minimum_hold_blocks=4,
        gaze_recovery_hold_blocks=4,
        participation_response_hold_blocks=4,
    )


def test_normal_actions_remain_fixed_for_four_blocks() -> None:
    scheduler = _scheduler()
    decisions = [
        scheduler.decide(participation_state="high", gaze_grade="normal")
        for _ in range(5)
    ]
    assert [decision.action_changed for decision in decisions] == [
        False, False, False, False, True
    ]
    assert [decision.run_id for decision in decisions] == [0, 0, 0, 0, 1]


def test_abnormal_gaze_and_recovery_lock_the_current_action() -> None:
    scheduler = _scheduler()
    decisions = []
    for grade in (
        "normal", "normal", "normal", "normal",
        "mild", "mild", "severe", "normal",
        "normal", "normal", "normal", "normal",
    ):
        decisions.append(
            scheduler.decide(participation_state="high", gaze_grade=grade)
        )
    assert len({float(item.action[0]) for item in decisions[:11]}) == 1
    assert decisions[4].gaze_event_started
    assert decisions[4].lock_reason == "gaze_abnormal"
    assert decisions[7].gaze_event_recovered
    assert all(
        item.lock_reason == "gaze_recovery" for item in decisions[7:11]
    )
    assert decisions[11].action_changed


def test_participation_transition_locks_four_response_blocks() -> None:
    scheduler = _scheduler()
    decisions = [
        scheduler.decide(participation_state="high", gaze_grade="normal")
        for _ in range(4)
    ]
    decisions.extend(
        scheduler.decide(participation_state="low", gaze_grade="normal")
        for _ in range(5)
    )
    assert decisions[4].participation_changed
    assert all(
        item.lock_reason == "participation_response" for item in decisions[4:8]
    )
    assert decisions[8].action_changed


def test_fixed_reference_scheduler_never_changes_zero_action() -> None:
    scheduler = FixedReferenceActionScheduler(
        np.asarray([0.0], dtype=np.float32)
    )
    states = (
        ("high", "normal"),
        ("high", "mild"),
        ("low", "severe"),
        ("low", "normal"),
    )
    decisions = [
        scheduler.decide(participation_state=participation, gaze_grade=gaze)
        for participation, gaze in states
    ]
    assert all(decision.lock_reason == "fixed_reference" for decision in decisions)
    assert all(not decision.action_changed for decision in decisions)
    assert all(float(decision.action[0]) == 0.0 for decision in decisions)
    assert decisions[1].gaze_event_started
    assert decisions[2].participation_changed
    assert decisions[3].gaze_event_recovered


def test_cyclic_grid_proposals_balance_every_run_position() -> None:
    class _Environment:
        action_contract = ActionContract(
            "k_coupled_d_fixed_m_dk_m080_p100"
        )

    env = _Environment()
    grid = np.asarray(env.action_contract.calibration_residual_grid)
    proposals = [
        build_cyclic_grid_action_proposals(
            env,
            seed=20260804,
            proposal_count=15,
            rotation=rotation,
        )
        for rotation in range(len(grid))
    ]
    residual = np.stack([
        np.asarray([
            env.action_contract.normalized_to_residual(action)[0]
            for action in rotation_proposals
        ])
        for rotation_proposals in proposals
    ])
    for run_index in range(residual.shape[1]):
        assert np.allclose(np.sort(residual[:, run_index]), np.sort(grid))


def test_cyclic_grid_proposals_reject_unknown_rotation() -> None:
    class _Environment:
        action_contract = ActionContract(
            "k_coupled_d_fixed_m_dk_m080_p100"
        )

    with np.testing.assert_raises(ValueError):
        build_cyclic_grid_action_proposals(
            _Environment(),
            seed=20260804,
            proposal_count=1,
            rotation=7,
        )


def test_transition_balanced_grid_covers_actions_and_successors() -> None:
    class _Environment:
        action_contract = ActionContract(
            "k_coupled_d_fixed_m_dk_m080_p100"
        )

    env = _Environment()
    grid = np.asarray(env.action_contract.calibration_residual_grid)
    proposals = [
        build_transition_balanced_grid_action_proposals(
            env,
            seed=20260805,
            proposal_count=13,
            schedule_row=row,
        )
        for row in range(len(grid))
    ]
    residual = np.stack([
        np.asarray([
            env.action_contract.normalized_to_residual(action)[0]
            for action in row_proposals
        ])
        for row_proposals in proposals
    ])
    for run_index in range(residual.shape[1]):
        assert np.allclose(np.sort(residual[:, run_index]), np.sort(grid))

    successors = {index: set() for index in range(len(grid))}
    for row in residual:
        for previous, current in zip(row[:-1], row[1:], strict=True):
            assert not np.isclose(previous, current)
            previous_index = int(np.flatnonzero(np.isclose(grid, previous))[0])
            current_index = int(np.flatnonzero(np.isclose(grid, current))[0])
            successors[previous_index].add(current_index)
    for previous_index in range(len(grid)):
        expected = set(range(len(grid))) - {previous_index}
        assert successors[previous_index] == expected


def test_transition_balanced_grid_rejects_unknown_row() -> None:
    class _Environment:
        action_contract = ActionContract(
            "k_coupled_d_fixed_m_dk_m080_p100"
        )

    with np.testing.assert_raises(ValueError):
        build_transition_balanced_grid_action_proposals(
            _Environment(),
            seed=20260805,
            proposal_count=1,
            schedule_row=7,
        )
