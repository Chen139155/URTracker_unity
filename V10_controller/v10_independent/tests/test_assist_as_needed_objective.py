import numpy as np
import pytest

from v10_policy.assist_as_needed_objective import (
    AssistAsNeededObjectiveConfig,
    qualifies_for_promotion,
    session_outcome,
    step_objectives,
)


def _outcome(error_m: float, force_n: float):
    return session_outcome(
        tracking_errors_m=np.full(100, error_m),
        robot_forces_n=np.full(100, force_n),
        dt_seconds=0.5,
    )


def test_tracking_and_assistance_are_not_summed_into_one_score() -> None:
    qualified = step_objectives(
        tracking_error_m=0.020,
        robot_force_n=1.96,
        action=np.array([0.5]),
        previous_action=np.array([0.5]),
    )
    violating = step_objectives(
        tracking_error_m=0.023,
        robot_force_n=1.31,
        action=np.array([-0.1]),
        previous_action=np.array([-0.1]),
    )
    assert violating.tracking_cost_ratio > qualified.tracking_cost_ratio
    assert violating.assistance_cost_ratio_squared < qualified.assistance_cost_ratio_squared


def test_unqualified_lower_force_policy_cannot_be_promoted() -> None:
    reference = _outcome(0.015281356962730626, 1.9579341680880393)
    candidate = _outcome(0.022968578369530524, 1.3071715106554709)
    assert reference.task_qualified
    assert not candidate.task_qualified
    assert not qualifies_for_promotion(candidate, reference)


def test_lower_force_is_preferred_only_when_both_sessions_are_qualified() -> None:
    reference = _outcome(0.018, 1.96)
    candidate = _outcome(0.019, 1.31)
    assert reference.task_qualified and candidate.task_qualified
    assert qualifies_for_promotion(candidate, reference)


def test_recoverable_boundary_is_part_of_task_qualification() -> None:
    errors = np.full(100, 0.019)
    errors[0] = 0.051
    outcome = session_outcome(
        tracking_errors_m=errors,
        robot_forces_n=np.ones(100),
        dt_seconds=0.5,
    )
    assert outcome.tracking_qualified
    assert not outcome.recoverable_qualified
    assert not outcome.task_qualified


def test_median_tracking_is_primary_but_tail_metrics_are_retained() -> None:
    errors = np.concatenate((np.full(51, 0.019), np.full(49, 0.040)))
    outcome = session_outcome(
        tracking_errors_m=errors,
        robot_forces_n=np.ones(100),
        dt_seconds=0.5,
    )
    assert outcome.mean_tracking_error_m > 0.020
    assert outcome.median_tracking_error_m <= 0.020
    assert outcome.tracking_error_p90_m == pytest.approx(0.040)
    assert outcome.time_above_tolerance_fraction == pytest.approx(0.49)
    assert outcome.tracking_qualified


def test_objective_configuration_rejects_unordered_thresholds() -> None:
    with pytest.raises(ValueError, match="thresholds"):
        AssistAsNeededObjectiveConfig(
            trajectory_tolerance_m=0.050,
            recoverable_range_m=0.020,
        )
