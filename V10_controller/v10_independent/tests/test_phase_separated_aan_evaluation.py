from __future__ import annotations

import numpy as np

from scripts.analyze_k30_phase_separated_aan_v10 import _episode_phase_metrics


def _row(error_m: float, action: float, patient: float, robot: float) -> dict:
    return {
        "block_median_tracking_error_m": error_m,
        "block_patient_active_task_support_impulse_n_s": patient,
        "block_robot_task_support_impulse_n_s": robot,
        "block_patient_active_task_positive_work_j": patient / 10.0,
        "block_robot_task_positive_work_j": robot / 10.0,
        "tracking_error_trace_m": [error_m] * 25,
        "executed_delta_k": action,
    }


def test_phase_metrics_separate_recovery_relapse_and_qualified_support() -> None:
    episode = {
        "cell_key": "synthetic",
        "episode_index": 0,
        "decision_trace": [
            _row(0.030, -0.8, 9.0, 9.0),
            _row(0.019, -0.4, 1.0, 0.5),
            _row(0.018, -0.2, 2.0, 0.5),
            _row(0.021, -0.2, 8.0, 8.0),
            _row(0.017, -0.4, 3.0, 0.5),
        ],
    }

    result = _episode_phase_metrics(episode)

    assert result["first_qualified_decision_index"] == 1
    assert result["recovery_time_seconds"] == 1.0
    assert result["qualified_block_count"] == 3
    assert result["qualified_seconds"] == 1.5
    assert result["post_recovery_unqualified_block_count"] == 1
    assert result["longest_post_recovery_unqualified_seconds"] == 0.5
    assert result["requalification_count"] == 1
    assert result["qualified_patient_task_support_impulse_n_s"] == 6.0
    assert result["qualified_robot_task_support_impulse_n_s"] == 1.5
    assert result["qualified_patient_mean_task_support_n"] == 4.0
    assert result["qualified_robot_mean_task_support_n"] == 1.0
    assert np.isclose(result["qualified_patient_support_share_by_impulse"], 0.8)


def test_action_stability_uses_ordered_trace() -> None:
    episode = {
        "cell_key": "synthetic",
        "episode_index": 0,
        "decision_trace": [
            _row(0.030, -0.8, 0.0, 0.0),
            _row(0.019, -0.4, 0.0, 0.0),
            _row(0.018, -0.2, 0.0, 0.0),
            _row(0.021, -0.2, 0.0, 0.0),
            _row(0.017, -0.4, 0.0, 0.0),
        ],
    }

    result = _episode_phase_metrics(episode)

    assert result["action_change_count"] == 3
    assert np.isclose(result["action_total_variation"], 0.8)
    assert result["action_reversal_count"] == 1
    assert result["qualified_to_qualified_action_change_count"] == 1
    assert np.isclose(
        result["qualified_to_qualified_action_change_fraction"], 1.0 / 3.0
    )
