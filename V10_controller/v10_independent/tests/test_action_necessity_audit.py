from __future__ import annotations

from scripts.audit_k30_action_necessity_v10 import _controller_metrics


def _row(index: int, delta: float, k: float, feasible: list[bool]) -> dict:
    action_grid = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0, 1.2]
    action_index = action_grid.index(delta)
    return {
        "decision_index": index,
        "executed_delta_k": delta,
        "requested_action_index": action_index,
        "applied_k_n_per_m": k,
        "block_median_tracking_error_m": 0.010,
        "block_mean_patient_active_task_support_n": 2.0,
        "block_mean_robot_task_support_n": 0.2,
        "policy_decision": {
            "tracking_feasible_mask": feasible,
            "masked_actor_probabilities": [0.11, 0.12, 0.12, 0.13, 0.14, 0.13, 0.13, 0.12],
            "therapeutic_return_values": [0.0, 0.1, 0.2, 0.3, 0.4, 0.3, 0.2, 0.1],
            "selection_branch": "qualified_therapeutic_return",
        },
    }


def test_a_b_a_is_discretionary_qualified_round_trip_when_old_action_feasible() -> None:
    feasible = [True] * 8
    episode = {
        "cell_key": "synthetic",
        "action_change_count": 2,
        "decision_trace": [
            _row(0, -0.8, 6.0, feasible),
            _row(1, 1.2, 66.0, feasible),
            _row(2, -0.8, 6.0, feasible),
        ],
    }

    result = _controller_metrics([episode], learned=True)

    assert result["change_count"] == 2
    assert result["tracking_forced_change_count"] == 0
    assert result["previous_action_still_feasible_change_count"] == 2
    assert result["qualified_and_previous_action_still_feasible_change_count"] == 2
    assert result["immediate_round_trip_count"] == 1
    assert result["qualified_immediate_round_trip_count"] == 1
    assert result["full_6_to_66_or_66_to_6_jump_count"] == 2


def test_change_is_tracking_forced_when_previous_action_is_infeasible() -> None:
    all_feasible = [True] * 8
    old_infeasible = [False, True, True, True, True, True, True, True]
    episode = {
        "cell_key": "synthetic",
        "action_change_count": 1,
        "decision_trace": [
            _row(0, -0.8, 6.0, all_feasible),
            _row(1, -0.6, 12.0, old_infeasible),
        ],
    }

    result = _controller_metrics([episode], learned=True)

    assert result["tracking_forced_change_count"] == 1
    assert result["previous_action_still_feasible_change_count"] == 0
