from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RUNNER_PATH = ROOT / "scripts" / "train_k30_posture_dependent_response_learnability_v10.py"
SPEC = importlib.util.spec_from_file_location("posture_learnability", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

import audit_k30_response_event_local_action_boundary_v10 as boundary  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.continuous_task_first_sac import ContinuousTaskFirstBatch  # noqa: E402


def test_stage_a_schedule_is_deterministic_and_balanced() -> None:
    first = runner._stage_a_schedule()
    second = runner._stage_a_schedule()
    assert first == second
    assert Counter(row["phase_name"] for row in first) == Counter(
        {name: 4 for name in runner.PHASE_NAMES}
    )
    for name in runner.PHASE_NAMES:
        assert sorted(
            row["registered_residual"] for row in first if row["phase_name"] == name
        ) == sorted(runner.REGISTERED_RESIDUALS)


def test_registered_exploration_holds_eight_decisions_and_ignores_response() -> None:
    controller = runner.RegisteredExploration(-0.2, (0.1, 0.2, 0.3))
    assert controller.residual(0, event_seen=False, response_triggered=False) == (
        0.0,
        "stage_a_pre_event_k30",
    )
    for decision in range(1, 9):
        response = decision >= 3
        residual, branch = controller.residual(
            decision, event_seen=True, response_triggered=response
        )
        assert residual == -0.2
        assert branch == "stage_a_registered_event_window"
    assert controller.residual(9, event_seen=True, response_triggered=True) == (
        0.1,
        "stage_a_two_second_random_dwell",
    )
    assert controller.residual(12, event_seen=True, response_triggered=True)[0] == 0.1
    assert controller.residual(13, event_seen=True, response_triggered=True)[0] == 0.2


def test_mechanical_response_support_is_persisted_at_both_trace_levels() -> None:
    row = {
        "paper_physical_trace": [
            {
                "mechanical_task_support_basis": "motion",
                "mechanical_robot_motion_support_n": 1.25,
                "mechanical_robot_correction_support_n": 9.0,
                "executed_delta_k": [-0.2],
                "tracking_error_m": 0.03,
            },
            {
                "mechanical_task_support_basis": "correction",
                "mechanical_robot_motion_support_n": 8.0,
                "mechanical_robot_correction_support_n": 0.75,
                "executed_delta_k": [-0.3],
                "tracking_error_m": 0.04,
            },
        ],
        "candidate_response_eligible_trace": [True, True],
        "candidate_response_triggered_trace": [False, False],
        "candidate_event_baseline_delta_k_trace": [0.0, 0.0],
        "candidate_event_baseline_robot_support_n_trace": [2.0, 2.0],
        "candidate_condition_elapsed_seconds_trace": [0.02, 0.04],
    }
    boundary._augment_physical_response_fields(row)
    assert row["candidate_response_robot_support_n_trace"] == [1.25, 0.75]
    assert [
        sample["candidate_response_robot_support_n"]
        for sample in row["paper_physical_trace"]
    ] == [1.25, 0.75]
    assert all(sample["candidate_condition_all"] for sample in row["paper_physical_trace"])


def _batch(value: float) -> ContinuousTaskFirstBatch:
    count = 2
    history = 8
    observation_dim = 13
    return ContinuousTaskFirstBatch(
        observations=np.full((count, history, observation_dim), value, dtype=np.float32),
        previous_actions=np.full((count, history, 1), value, dtype=np.float32),
        valid=np.ones((count, history), dtype=np.float32),
        actions=np.full((count, 1), value, dtype=np.float32),
        current_applied_actions=np.full((count, 1), value, dtype=np.float32),
        next_observations=np.full((count, history, observation_dim), value, dtype=np.float32),
        next_previous_actions=np.full((count, history, 1), value, dtype=np.float32),
        next_valid=np.ones((count, history), dtype=np.float32),
        next_applied_actions=np.full((count, 1), value, dtype=np.float32),
        tracking_signed_margins=np.full(count, value, dtype=np.float32),
        therapeutic_rewards=np.full(count, value, dtype=np.float32),
        modes=np.full(count, 2, dtype=np.int64),
        next_modes=np.full(count, 2, dtype=np.int64),
        terminated=np.zeros(count, dtype=np.float32),
        cell_keys=(runner.CELL_KEY,) * count,
    )


def test_combined_replay_batch_has_equal_phase_rows_without_phase_tensor() -> None:
    combined = runner._combine_phase_batches([_batch(value) for value in (0.0, 0.1, 0.2, 0.3)])
    assert combined.observations.shape == (8, 8, 13)
    assert combined.actions.shape == (8, 1)
    assert set(combined.cell_keys) == {runner.CELL_KEY}
    assert not hasattr(combined, "phase")
    assert not hasattr(combined, "phase_index")


def test_stage_b_schedule_is_six_balanced_four_phase_cycles() -> None:
    rows = runner._stage_b_schedule()
    assert len(rows) == 24
    assert Counter(row["phase_name"] for row in rows) == Counter(
        {name: 6 for name in runner.PHASE_NAMES}
    )
    for cycle in range(6):
        selected = [row for row in rows if row["cycle_index"] == cycle]
        assert {row["phase_name"] for row in selected} == set(runner.PHASE_NAMES)
