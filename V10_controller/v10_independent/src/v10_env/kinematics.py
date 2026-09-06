"""Finite differences based only on adjacent measured control periods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .timebase import TimeStep


@dataclass(frozen=True)
class KinematicEstimate:
    position_m: np.ndarray
    velocity_mps: np.ndarray
    acceleration_mps2: np.ndarray
    velocity_valid: bool
    acceleration_valid: bool


class AdjacentStepKinematics:
    """Estimate velocity and acceleration without cumulative elapsed time."""

    def __init__(self, dimension: int = 2) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = int(dimension)
        self.reset()

    def reset(self) -> None:
        self._previous_position: np.ndarray | None = None
        self._previous_velocity: np.ndarray | None = None

    def update(
        self,
        position_m: Sequence[float],
        time_step: TimeStep,
    ) -> KinematicEstimate:
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (self.dimension,) or not np.all(np.isfinite(position)):
            raise ValueError(
                f"position_m must be a finite vector of shape {(self.dimension,)}"
            )

        zero = np.zeros(self.dimension, dtype=np.float64)
        if self._previous_position is None or not time_step.valid_for_derivative:
            self._previous_position = position.copy()
            self._previous_velocity = None
            return KinematicEstimate(position, zero, zero, False, False)

        velocity = (position - self._previous_position) / time_step.dt_seconds
        acceleration_valid = self._previous_velocity is not None
        acceleration = (
            (velocity - self._previous_velocity) / time_step.dt_seconds
            if acceleration_valid
            else zero
        )
        self._previous_position = position.copy()
        self._previous_velocity = velocity.copy()
        return KinematicEstimate(
            position_m=position,
            velocity_mps=velocity,
            acceleration_mps2=acceleration,
            velocity_valid=True,
            acceleration_valid=acceleration_valid,
        )
