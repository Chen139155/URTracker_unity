from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from v10_policy.real_robot_gaze_validity_0815 import (
    gaze_target_error_0815,
    resolve_valid_gaze_0815,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MAIN_0811 = (
    WORKSPACE_ROOT / "URTracker_unity" / "Unity_py_comunicate" / "main_test_0811.py"
)


def test_both_valid_eyes_are_averaged_in_unity_coordinates() -> None:
    gaze = resolve_valid_gaze_0815(
        {
            "left_gaze_point_validity": True,
            "right_gaze_point_validity": True,
            "left_gaze_point_on_display_area": (0.25, 0.40),
            "right_gaze_point_on_display_area": (0.75, 0.60),
        }
    )
    assert gaze.valid
    assert gaze.valid_eye_count == 2
    np.testing.assert_allclose(gaze.unity_xy, (0.0, 0.0), atol=1e-12)


def test_one_valid_eye_is_used_without_the_invalid_eye() -> None:
    gaze = resolve_valid_gaze_0815(
        {
            "left_gaze_point_validity": True,
            "right_gaze_point_validity": False,
            "left_gaze_point_on_display_area": (0.75, 0.25),
            "right_gaze_point_on_display_area": (0.10, 0.90),
        }
    )
    assert gaze.valid
    assert gaze.valid_eye_count == 1
    np.testing.assert_allclose(gaze.unity_xy, (4.8, 2.7), atol=1e-12)


def test_invalid_or_nonfinite_points_are_not_gaze_deviations() -> None:
    for snapshot in (
        {
            "left_gaze_point_validity": False,
            "right_gaze_point_validity": False,
            "left_gaze_point_on_display_area": (0.75, 0.25),
            "right_gaze_point_on_display_area": (0.10, 0.90),
        },
        {
            "left_gaze_point_validity": True,
            "right_gaze_point_validity": False,
            "left_gaze_point_on_display_area": (math.nan, 0.25),
        },
        {},
    ):
        gaze = resolve_valid_gaze_0815(snapshot)
        error = gaze_target_error_0815((4.0, 0.0), gaze, 4.0)
        assert not gaze.valid
        assert gaze.unity_xy is None
        assert error.recorded_relative_error is None
        assert error.policy_relative_error == 0.0


def test_valid_gaze_preserves_the_target_relative_error() -> None:
    gaze = resolve_valid_gaze_0815(
        {
            "left_gaze_point_validity": True,
            "left_gaze_point_on_display_area": (0.5, 0.5),
        }
    )
    error = gaze_target_error_0815((4.0, 0.0), gaze, 4.0)
    assert error.recorded_relative_error == 1.0
    assert error.policy_relative_error == 1.0


def test_runtime_uses_validity_gate_for_policy_and_audit_fields() -> None:
    source = MAIN_0811.read_text(encoding="utf-8")
    assert "resolve_valid_gaze_0815(gaze_snapshot)" in source
    assert "gaze_target_error.policy_relative_error" in source
    assert '"gaze_sample_valid": validated_gaze.valid' in source
    assert '"gaze_valid_eye_count": validated_gaze.valid_eye_count' in source
    assert '"gaze_policy_relative_error": gaze_target_error.policy_relative_error' in source
    assert "left_gaze[0] > 0 and right_gaze[0] > 0" not in source
