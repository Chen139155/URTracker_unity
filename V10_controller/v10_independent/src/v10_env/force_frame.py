"""Task-relative force projections for AAN decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _vector2(name: str, value: Sequence[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (2,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 2-D vector")
    return array


def _unit(name: str, value: np.ndarray, epsilon: float) -> np.ndarray:
    magnitude = float(np.linalg.norm(value))
    if magnitude <= epsilon:
        raise ValueError(f"cannot determine {name} from a near-zero vector")
    return value / magnitude


@dataclass(frozen=True)
class ForceProjection:
    """Signed force components with explicit task semantics.

    ``motion_n`` is positive along target motion and negative against it.
    ``correction_n`` is positive toward the current target and negative away.
    """

    motion_n: float
    correction_n: float
    force_magnitude_n: float
    motion_unit: np.ndarray
    correction_unit: np.ndarray


class TaskForceFrame:
    """Construct target-motion and trajectory-correction force components."""

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)
        self._last_motion_unit: np.ndarray | None = None

    def reset(self) -> None:
        self._last_motion_unit = None

    def project(
        self,
        *,
        force_xy_n: Sequence[float],
        endpoint_xy_m: Sequence[float],
        target_xy_m: Sequence[float],
        target_velocity_xy_mps: Sequence[float],
    ) -> ForceProjection:
        force = _vector2("force_xy_n", force_xy_n)
        endpoint = _vector2("endpoint_xy_m", endpoint_xy_m)
        target = _vector2("target_xy_m", target_xy_m)
        target_velocity = _vector2("target_velocity_xy_mps", target_velocity_xy_mps)

        if np.linalg.norm(target_velocity) > self.epsilon:
            motion_unit = _unit("target-motion direction", target_velocity, self.epsilon)
            self._last_motion_unit = motion_unit.copy()
        elif self._last_motion_unit is not None:
            motion_unit = self._last_motion_unit.copy()
        else:
            raise ValueError(
                "target motion is zero and no previous target-motion direction is available"
            )

        correction_unit = _unit(
            "trajectory-correction direction", target - endpoint, self.epsilon
        )
        return ForceProjection(
            motion_n=float(np.dot(force, motion_unit)),
            correction_n=float(np.dot(force, correction_unit)),
            force_magnitude_n=float(np.linalg.norm(force)),
            motion_unit=motion_unit,
            correction_unit=correction_unit,
        )

