"""Versioned residual-action mapping shared by training and deployment.

The default V10 action profile is K/D only. Controlled experiments separate
enabling a fixed inertia term from learning an inertia residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ImpedanceParameters:
    """Cartesian impedance parameters for the controlled task plane."""

    k: np.ndarray
    d: np.ndarray
    m: np.ndarray

    def __post_init__(self) -> None:
        for name, value in (("k", self.k), ("d", self.d), ("m", self.m)):
            array = np.asarray(value, dtype=np.float64)
            if array.ndim != 1 or array.size == 0:
                raise ValueError(f"{name} must be a non-empty one-dimensional array")
            if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
                raise ValueError(f"{name} must contain finite positive values")
            object.__setattr__(self, name, array.copy())

        shape = self.k.shape
        if self.d.shape != shape or self.m.shape != shape:
            raise ValueError("k, d, and m must have identical shapes")

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"K": self.k.copy(), "D": self.d.copy(), "M": self.m.copy()}


@dataclass(frozen=True)
class ActionProcessingResult:
    """Result of clipping/rate-limiting a residual action."""

    raw: np.ndarray
    clipped: np.ndarray
    applied: np.ndarray
    was_clipped: bool
    was_rate_limited: bool


class ActionContract:
    """Validate, bound, rate-limit, and map a residual action."""

    PROFILES = {
        "kd_v1": ("delta_k", "delta_d"),
        "kd_fixed_inertia_v1": ("delta_k", "delta_d"),
        "k_damping_coupled_fixed_inertia_v1": ("delta_k",),
        "k_coupled_d_fixed_m_dk_m080_p100": ("delta_k",),
        "k_coupled_d_fixed_m_dk_m080_p120": ("delta_k",),
        "kdm_experimental_v1": ("delta_k", "delta_d", "delta_m"),
    }

    DEFAULT_BOUNDS = {
        "delta_k": (-0.40, 1.00),
        "delta_d": (-0.15, 0.30),
        "delta_m": (-0.20, 0.40),
    }

    PROFILE_BOUND_OVERRIDES = {
        "k_coupled_d_fixed_m_dk_m080_p100": {
            "delta_k": (-0.80, 1.00),
        },
        "k_coupled_d_fixed_m_dk_m080_p120": {
            "delta_k": (-0.80, 1.20),
        },
    }

    PROFILE_CALIBRATION_GRIDS = {
        "k_damping_coupled_fixed_inertia_v1": (
            -0.40,
            -0.20,
            0.0,
            0.50,
            1.00,
        ),
        "k_coupled_d_fixed_m_dk_m080_p100": (
            -0.80,
            -0.60,
            -0.40,
            -0.20,
            0.0,
            0.50,
            1.00,
        ),
        "k_coupled_d_fixed_m_dk_m080_p120": (
            -0.80,
            -0.60,
            -0.40,
            -0.20,
            0.0,
            0.50,
            1.00,
            1.20,
        ),
    }

    DEFAULT_RATE_LIMITS_PER_SECOND = {
        "delta_k": 5.0,
        "delta_d": 2.5,
        "delta_m": 2.5,
    }

    PARAMETER_MAPPINGS = (
        "training_multiplicative",
        "stage3_piecewise_k300_k450_k800",
        "simulation_piecewise_k6_k30_k60",
    )

    def __init__(
        self,
        profile: str = "kd_v1",
        *,
        bounds: Mapping[str, Sequence[float]] | None = None,
        rate_limits_per_second: Mapping[str, float] | None = None,
        parameter_mapping: str = "training_multiplicative",
    ) -> None:
        if profile not in self.PROFILES:
            raise ValueError(f"unknown action profile: {profile}")
        self.profile = profile
        if parameter_mapping not in self.PARAMETER_MAPPINGS:
            raise ValueError(f"unknown impedance parameter mapping: {parameter_mapping}")
        if (
            parameter_mapping == "stage3_piecewise_k300_k450_k800"
            and profile != "k_coupled_d_fixed_m_dk_m080_p120"
        ):
            raise ValueError(
                "the Stage-3 deployment mapping requires the -0.8/+1.2 coupled-K profile"
            )
        if (
            parameter_mapping == "simulation_piecewise_k6_k30_k60"
            and profile != "k_coupled_d_fixed_m_dk_m080_p120"
        ):
            raise ValueError(
                "the K6/K30/K60 simulation mapping requires the -0.8/+1.2 coupled-K profile"
            )
        self.parameter_mapping = parameter_mapping
        self.order = self.PROFILES[profile]
        self.bounds = dict(self.DEFAULT_BOUNDS)
        self.bounds.update(self.PROFILE_BOUND_OVERRIDES.get(profile, {}))
        if bounds:
            self.bounds.update({key: tuple(value) for key, value in bounds.items()})
        self.rate_limits_per_second = dict(self.DEFAULT_RATE_LIMITS_PER_SECOND)
        if rate_limits_per_second:
            self.rate_limits_per_second.update(rate_limits_per_second)

        for name in self.order:
            low, high = self.bounds[name]
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError(f"invalid bounds for {name}: {(low, high)}")
            if self.rate_limits_per_second[name] <= 0.0:
                raise ValueError(f"rate limit for {name} must be positive")

    @property
    def dimension(self) -> int:
        return len(self.order)

    @property
    def includes_inertia(self) -> bool:
        return (
            self.profile
            in (
                "kd_fixed_inertia_v1",
                "k_damping_coupled_fixed_inertia_v1",
                "k_coupled_d_fixed_m_dk_m080_p100",
                "k_coupled_d_fixed_m_dk_m080_p120",
            )
            or "delta_m" in self.order
        )

    @property
    def calibration_residual_grid(self) -> tuple[float, ...]:
        try:
            return self.PROFILE_CALIBRATION_GRIDS[self.profile]
        except KeyError as error:
            raise ValueError(
                f"no calibration grid declared for action profile {self.profile}"
            ) from error

    def validate(self, action: Sequence[float]) -> np.ndarray:
        array = np.asarray(action, dtype=np.float64)
        if array.shape != (self.dimension,):
            raise ValueError(
                f"action for {self.profile} must have shape {(self.dimension,)}, "
                f"got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("action contains NaN or Inf")
        return array

    def normalized_to_residual(
        self, normalized_action: Sequence[float]
    ) -> np.ndarray:
        """Map a symmetric policy action in [-1, 1] to residual bounds."""

        normalized = np.asarray(normalized_action, dtype=np.float64)
        if normalized.shape != (self.dimension,):
            raise ValueError(
                f"normalized action must have shape {(self.dimension,)}, "
                f"got {normalized.shape}"
            )
        if not np.all(np.isfinite(normalized)):
            raise ValueError("normalized action contains NaN or Inf")
        if np.any(normalized < -1.0) or np.any(normalized > 1.0):
            raise ValueError("normalized action must lie in [-1, 1]")
        residual = np.empty_like(normalized)
        for index, name in enumerate(self.order):
            low, high = self.bounds[name]
            residual[index] = (
                normalized[index] * high
                if normalized[index] >= 0.0
                else normalized[index] * abs(low)
            )
        return residual

    def residual_to_normalized(self, residual_action: Sequence[float]) -> np.ndarray:
        """Invert :meth:`normalized_to_residual` for valid residual actions."""

        residual = self.validate(residual_action)
        normalized = np.empty_like(residual)
        for index, name in enumerate(self.order):
            low, high = self.bounds[name]
            if residual[index] < low or residual[index] > high:
                raise ValueError(f"{name} lies outside its residual bounds")
            normalized[index] = (
                residual[index] / high
                if residual[index] >= 0.0
                else residual[index] / abs(low)
            )
        return normalized

    def process(
        self,
        action: Sequence[float],
        *,
        previous_action: Sequence[float] | None,
        dt_seconds: float,
    ) -> ActionProcessingResult:
        raw = self.validate(action)
        if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
            raise ValueError("dt_seconds must be finite and positive")

        lows = np.array([self.bounds[name][0] for name in self.order])
        highs = np.array([self.bounds[name][1] for name in self.order])
        clipped = np.clip(raw, lows, highs)

        if previous_action is None:
            applied = clipped.copy()
            was_rate_limited = False
        else:
            previous = self.validate(previous_action)
            max_delta = np.array(
                [self.rate_limits_per_second[name] * dt_seconds for name in self.order]
            )
            applied = previous + np.clip(clipped - previous, -max_delta, max_delta)
            applied = np.clip(applied, lows, highs)
            was_rate_limited = not np.allclose(applied, clipped, rtol=0.0, atol=1e-12)

        return ActionProcessingResult(
            raw=raw,
            clipped=clipped,
            applied=applied,
            was_clipped=not np.allclose(raw, clipped, rtol=0.0, atol=1e-12),
            was_rate_limited=was_rate_limited,
        )

    def map_to_parameters(
        self,
        action: Sequence[float],
        base: ImpedanceParameters,
    ) -> ImpedanceParameters:
        residual = self.validate(action)
        values = dict(zip(self.order, residual, strict=True))
        delta_k = values["delta_k"]
        if self.parameter_mapping == "stage3_piecewise_k300_k450_k800":
            if delta_k <= 0.0:
                stiffness = 450.0 + (delta_k / 0.8) * 150.0
            else:
                stiffness = 450.0 + (delta_k / 1.2) * 350.0
            damping = 225.0 * np.sqrt(stiffness / 600.0)
            return ImpedanceParameters(
                k=np.full_like(base.k, stiffness, dtype=np.float64),
                d=np.full_like(base.d, damping, dtype=np.float64),
                m=np.full_like(base.m, 100.0, dtype=np.float64),
            )
        if self.parameter_mapping == "simulation_piecewise_k6_k30_k60":
            if not np.allclose(base.k, 30.0, rtol=0.0, atol=1e-12):
                raise ValueError(
                    "the K6/K30/K60 simulation mapping requires base K=30 N/m"
                )
            if delta_k <= 0.0:
                stiffness = 30.0 + (delta_k / 0.8) * 24.0
            else:
                stiffness = 30.0 + (delta_k / 1.2) * 30.0
            damping = base.d * np.sqrt(stiffness / 30.0)
            return ImpedanceParameters(
                k=np.full_like(base.k, stiffness, dtype=np.float64),
                d=np.full_like(base.d, damping, dtype=np.float64),
                m=base.m,
            )
        if self.profile in (
            "k_damping_coupled_fixed_inertia_v1",
            "k_coupled_d_fixed_m_dk_m080_p100",
            "k_coupled_d_fixed_m_dk_m080_p120",
        ):
            stiffness_scale = 1.0 + delta_k
            return ImpedanceParameters(
                k=base.k * stiffness_scale,
                d=base.d * np.sqrt(stiffness_scale),
                m=base.m,
            )
        delta_d = values["delta_d"]
        delta_m = values.get("delta_m", 0.0)
        return ImpedanceParameters(
            k=base.k * (1.0 + delta_k),
            d=base.d * (1.0 + delta_d),
            m=base.m * (1.0 + delta_m),
        )
