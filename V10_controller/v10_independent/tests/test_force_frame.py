import numpy as np
import pytest

from v10_env.force_frame import TaskForceFrame


def test_force_components_have_explicit_signed_meaning() -> None:
    frame = TaskForceFrame()
    projection = frame.project(
        force_xy_n=[3.0, -4.0],
        endpoint_xy_m=[0.0, 0.0],
        target_xy_m=[0.0, 1.0],
        target_velocity_xy_mps=[1.0, 0.0],
    )
    assert projection.motion_n == pytest.approx(3.0)
    assert projection.correction_n == pytest.approx(-4.0)
    assert projection.force_magnitude_n == pytest.approx(5.0)
    np.testing.assert_allclose(projection.motion_unit, [1.0, 0.0])
    np.testing.assert_allclose(projection.correction_unit, [0.0, 1.0])


def test_zero_target_velocity_reuses_last_valid_motion_direction() -> None:
    frame = TaskForceFrame()
    frame.project(
        force_xy_n=[0.0, 0.0],
        endpoint_xy_m=[0.0, 0.0],
        target_xy_m=[0.0, 1.0],
        target_velocity_xy_mps=[0.0, 2.0],
    )
    projection = frame.project(
        force_xy_n=[0.0, -5.0],
        endpoint_xy_m=[0.0, 0.0],
        target_xy_m=[1.0, 0.0],
        target_velocity_xy_mps=[0.0, 0.0],
    )
    assert projection.motion_n == pytest.approx(-5.0)


def test_undefined_motion_direction_fails_instead_of_inventing_axis() -> None:
    frame = TaskForceFrame()
    with pytest.raises(ValueError, match="no previous"):
        frame.project(
            force_xy_n=[1.0, 0.0],
            endpoint_xy_m=[0.0, 0.0],
            target_xy_m=[0.0, 1.0],
            target_velocity_xy_mps=[0.0, 0.0],
        )
