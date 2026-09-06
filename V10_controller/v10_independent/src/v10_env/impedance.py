"""Cartesian impedance force decomposition with explicit inertia gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from v10_bridge.action_contract import ImpedanceParameters


def _state_vector(name: str, value: Sequence[float], dimension: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (dimension,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector of shape {(dimension,)}")
    return array


@dataclass(frozen=True)
class ImpedanceWrench:
    position_term_n: np.ndarray
    damping_term_n: np.ndarray
    inertia_term_n: np.ndarray
    pre_limit_n: np.ndarray
    applied_n: np.ndarray
    was_limited: bool
    was_rate_limited: bool = False


def compute_impedance_wrench(
    *,
    parameters: ImpedanceParameters,
    target_position_m: Sequence[float],
    endpoint_position_m: Sequence[float],
    target_velocity_mps: Sequence[float],
    endpoint_velocity_mps: Sequence[float],
    target_acceleration_mps2: Sequence[float] | None = None,
    endpoint_acceleration_mps2: Sequence[float] | None = None,
    include_inertia: bool = False,
    axis_force_limit_n: Sequence[float] | None = None,
    previous_applied_n: Sequence[float] | None = None,
    max_force_rate_nps: float | None = None,
    force_rate_dt_s: float | None = None,
) -> ImpedanceWrench:
    """Compute each impedance contribution and the final limited force."""

    dimension = parameters.k.size
    target_position = _state_vector("target_position_m", target_position_m, dimension)
    endpoint_position = _state_vector("endpoint_position_m", endpoint_position_m, dimension)
    target_velocity = _state_vector("target_velocity_mps", target_velocity_mps, dimension)
    endpoint_velocity = _state_vector("endpoint_velocity_mps", endpoint_velocity_mps, dimension)

    position_term = parameters.k * (target_position - endpoint_position)
    damping_term = parameters.d * (target_velocity - endpoint_velocity)

    if include_inertia:
        if target_acceleration_mps2 is None or endpoint_acceleration_mps2 is None:
            raise ValueError("acceleration states are required when include_inertia=True")
        target_acceleration = _state_vector(
            "target_acceleration_mps2", target_acceleration_mps2, dimension
        )
        endpoint_acceleration = _state_vector(
            "endpoint_acceleration_mps2", endpoint_acceleration_mps2, dimension
        )
        inertia_term = parameters.m * (target_acceleration - endpoint_acceleration)
    else:
        inertia_term = np.zeros(dimension, dtype=np.float64)

    pre_limit = position_term + damping_term + inertia_term
    if axis_force_limit_n is None:
        applied = pre_limit.copy()
    else:
        limit = _state_vector("axis_force_limit_n", axis_force_limit_n, dimension)
        if np.any(limit <= 0.0):
            raise ValueError("axis force limits must be positive")
        applied = np.clip(pre_limit, -limit, limit)

    axis_limited = not np.allclose(pre_limit, applied, rtol=0.0, atol=1e-12)
    rate_limited = False
    if max_force_rate_nps is not None:
        rate = float(max_force_rate_nps)
        if not np.isfinite(rate) or rate <= 0.0:
            raise ValueError("max_force_rate_nps must be finite and positive")
        if previous_applied_n is None:
            raise ValueError(
                "previous_applied_n is required when max_force_rate_nps is enabled"
            )
        dt = float(force_rate_dt_s) if force_rate_dt_s is not None else np.nan
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(
                "force_rate_dt_s must be finite and positive when force-rate limiting is enabled"
            )
        previous = _state_vector("previous_applied_n", previous_applied_n, dimension)
        maximum_delta = rate * dt
        rate_applied = previous + np.clip(
            applied - previous, -maximum_delta, maximum_delta
        )
        rate_limited = not np.allclose(
            rate_applied, applied, rtol=0.0, atol=1e-12
        )
        applied = rate_applied

    return ImpedanceWrench(
        position_term_n=position_term,
        damping_term_n=damping_term,
        inertia_term_n=inertia_term,
        pre_limit_n=pre_limit,
        applied_n=applied,
        was_limited=axis_limited or rate_limited,
        was_rate_limited=rate_limited,
    )
