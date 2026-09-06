from __future__ import annotations

import numpy as np
import pytest

from v10_policy.real_robot_comparison_conditions import (
    ErrorReductionRuleImpedance,
    FixedReferenceImpedance,
)


def test_condition_d_always_returns_the_frozen_reference_parameters() -> None:
    controller = FixedReferenceImpedance()

    first = controller.command()
    first.k[0] = 1.0
    second = controller.command()

    np.testing.assert_array_equal(second.k, [450.0, 450.0])
    np.testing.assert_allclose(second.d, [194.85571585149867] * 2)
    np.testing.assert_array_equal(second.m, [100.0, 100.0])


def test_condition_c_switches_exactly_at_the_20_mm_boundary() -> None:
    controller = ErrorReductionRuleImpedance(
        low_stiffness_n_per_m=400.0,
        high_stiffness_n_per_m=800.0,
    )

    boundary = controller.command(
        desired_position_m=np.array([0.020, 0.0]),
        measured_position_m=np.zeros(2),
    )
    outside_decision = controller.command(
        desired_position_m=np.array([0.020001, 0.0]),
        measured_position_m=np.zeros(2),
    )

    assert boundary.state == "inside_tolerance"
    np.testing.assert_array_equal(boundary.parameters.k, [400.0, 400.0])
    assert outside_decision.state == "outside_tolerance"
    np.testing.assert_array_equal(outside_decision.parameters.k, [800.0, 800.0])


def test_condition_c_couples_damping_to_stiffness_at_constant_damping_ratio() -> None:
    controller = ErrorReductionRuleImpedance(
        low_stiffness_n_per_m=400.0,
        high_stiffness_n_per_m=800.0,
    )

    inside = controller.command(
        desired_position_m=np.array([0.010, 0.0]),
        measured_position_m=np.zeros(2),
    )
    outside = controller.command(
        desired_position_m=np.array([0.030, 0.0]),
        measured_position_m=np.zeros(2),
    )

    np.testing.assert_allclose(
        inside.parameters.d,
        np.full(2, 225.0 * np.sqrt(400.0 / 600.0)),
    )
    np.testing.assert_allclose(
        outside.parameters.d,
        np.full(2, 225.0 * np.sqrt(800.0 / 600.0)),
    )
    np.testing.assert_array_equal(inside.parameters.m, [100.0, 100.0])
    np.testing.assert_array_equal(outside.parameters.m, [100.0, 100.0])


@pytest.mark.parametrize(
    ("desired", "measured"),
    [
        (np.array([np.nan, 0.0]), np.zeros(2)),
        (np.zeros(2), np.array([np.inf, 0.0])),
        (np.zeros(3), np.zeros(2)),
    ],
)
def test_condition_c_rejects_invalid_or_nonfinite_positions(
    desired: np.ndarray,
    measured: np.ndarray,
) -> None:
    controller = ErrorReductionRuleImpedance(
        low_stiffness_n_per_m=400.0,
        high_stiffness_n_per_m=800.0,
    )

    with pytest.raises(ValueError):
        controller.command(
            desired_position_m=desired,
            measured_position_m=measured,
        )


def test_condition_c_rejects_invalid_parameters_and_thresholds() -> None:
    with pytest.raises(ValueError, match="must be lower"):
        ErrorReductionRuleImpedance(
            low_stiffness_n_per_m=800.0,
            high_stiffness_n_per_m=400.0,
        )
    with pytest.raises(ValueError, match="finite and positive"):
        ErrorReductionRuleImpedance(
            low_stiffness_n_per_m=400.0,
            high_stiffness_n_per_m=800.0,
            error_threshold_m=np.nan,
        )
    with pytest.raises(ValueError, match="finite and positive"):
        ErrorReductionRuleImpedance(
            low_stiffness_n_per_m=400.0,
            high_stiffness_n_per_m=800.0,
            reference_damping_n_s_per_m=0.0,
        )


def test_condition_c_interface_exposes_no_hidden_patient_or_gaze_input() -> None:
    parameter_names = set(
        ErrorReductionRuleImpedance.command.__annotations__.keys()
    )

    assert parameter_names == {
        "desired_position_m",
        "measured_position_m",
        "return",
    }
