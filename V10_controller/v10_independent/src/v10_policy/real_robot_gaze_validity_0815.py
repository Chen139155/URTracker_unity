"""Validity-aware Tobii gaze fusion for the 0811 real-robot runtime."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


UNITY_DISPLAY_WIDTH = 19.2
UNITY_DISPLAY_HEIGHT = 10.8


@dataclass(frozen=True)
class ValidatedGaze0815:
    valid: bool
    unity_xy: tuple[float, float] | None
    left_valid: bool
    right_valid: bool

    @property
    def valid_eye_count(self) -> int:
        return int(self.left_valid) + int(self.right_valid)


@dataclass(frozen=True)
class GazeTargetError0815:
    error_x_unity: float | None
    error_y_unity: float | None
    error_norm_unity: float | None
    recorded_relative_error: float | None
    policy_relative_error: float


def _validity(snapshot: Mapping[str, Any], eye: str) -> bool:
    value = snapshot.get(f"{eye}_gaze_point_validity")
    if value is None:
        value = snapshot.get(f"{eye}_gaze_point_on_display_area_validity")
    return bool(value)


def _valid_point(
    snapshot: Mapping[str, Any], eye: str
) -> tuple[float, float] | None:
    if not _validity(snapshot, eye):
        return None
    value = snapshot.get(f"{eye}_gaze_point_on_display_area")
    if value is None or len(value) < 2:
        return None
    x, y = float(value[0]), float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def resolve_valid_gaze_0815(
    snapshot: Mapping[str, Any] | None,
) -> ValidatedGaze0815:
    data = snapshot or {}
    left = _valid_point(data, "left")
    right = _valid_point(data, "right")
    points = [point for point in (left, right) if point is not None]
    if not points:
        return ValidatedGaze0815(
            valid=False,
            unity_xy=None,
            left_valid=False,
            right_valid=False,
        )
    display_x = sum(point[0] for point in points) / len(points)
    display_y = sum(point[1] for point in points) / len(points)
    unity_xy = (
        (display_x - 0.5) * UNITY_DISPLAY_WIDTH,
        -(display_y - 0.5) * UNITY_DISPLAY_HEIGHT,
    )
    return ValidatedGaze0815(
        valid=True,
        unity_xy=unity_xy,
        left_valid=left is not None,
        right_valid=right is not None,
    )


def gaze_target_error_0815(
    target_xy_unity: Sequence[float],
    gaze: ValidatedGaze0815,
    task_radius_unity: float,
) -> GazeTargetError0815:
    radius = float(task_radius_unity)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("task radius must be finite and positive")
    if len(target_xy_unity) != 2:
        raise ValueError("target must contain two coordinates")
    target_x, target_y = float(target_xy_unity[0]), float(target_xy_unity[1])
    if not math.isfinite(target_x) or not math.isfinite(target_y):
        raise ValueError("target coordinates must be finite")
    if not gaze.valid:
        return GazeTargetError0815(
            error_x_unity=None,
            error_y_unity=None,
            error_norm_unity=None,
            recorded_relative_error=None,
            policy_relative_error=0.0,
        )
    assert gaze.unity_xy is not None
    error_x = target_x - gaze.unity_xy[0]
    error_y = target_y - gaze.unity_xy[1]
    error_norm = math.hypot(error_x, error_y)
    relative = error_norm / radius
    return GazeTargetError0815(
        error_x_unity=error_x,
        error_y_unity=error_y,
        error_norm_unity=error_norm,
        recorded_relative_error=relative,
        policy_relative_error=relative,
    )
