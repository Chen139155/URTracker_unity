"""Paper-facing real-robot impedance comparison conditions.

These conditions deliberately stop at outer-loop impedance selection. They do
not write to the robot, apply safety logic, or adapt a learned policy output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from v10_bridge.action_contract import ImpedanceParameters


def _copy_parameters(parameters: ImpedanceParameters) -> ImpedanceParameters:
    return ImpedanceParameters(
        k=parameters.k.copy(),
        d=parameters.d.copy(),
        m=parameters.m.copy(),
    )


def _validate_task_position(value: np.ndarray, *, name: str) -> np.ndarray:
    position = np.asarray(value, dtype=np.float64)
    if position.shape != (2,):
        raise ValueError(f"{name} must have shape (2,), got {position.shape}")
    if not np.all(np.isfinite(position)):
        raise ValueError(f"{name} must contain only finite values")
    return position


@dataclass(frozen=True)
class RuleImpedanceDecision:
    """Auditable output of the two-state error-reduction rule."""

    state: str
    error_vector_m: np.ndarray
    error_norm_m: float
    parameters: ImpedanceParameters

    def __post_init__(self) -> None:
        error_vector = _validate_task_position(
            self.error_vector_m,
            name="error_vector_m",
        )
        if not np.isfinite(self.error_norm_m) or self.error_norm_m < 0.0:
            raise ValueError("error_norm_m must be finite and non-negative")
        object.__setattr__(self, "error_vector_m", error_vector.copy())
        object.__setattr__(self, "parameters", _copy_parameters(self.parameters))


class FixedReferenceImpedance:
    """Condition D: the frozen real-robot reference impedance."""

    name = "D_fixed_reference_impedance"
    stiffness_n_per_m = 450.0
    damping_n_s_per_m = 194.85571585149867
    inertia_kg = 100.0

    def __init__(self) -> None:
        self._parameters = ImpedanceParameters(
            k=np.full(2, self.stiffness_n_per_m, dtype=np.float64),
            d=np.full(2, self.damping_n_s_per_m, dtype=np.float64),
            m=np.full(2, self.inertia_kg, dtype=np.float64),
        )

    def reset(self) -> None:
        return None

    def command(self) -> ImpedanceParameters:
        return _copy_parameters(self._parameters)


class ErrorReductionRuleImpedance:
    """Condition C: published two-state error-reduction AAN structure.

    The 20 mm boundary is fixed by the project. The reusable controller keeps
    its two targets explicit; the 0811 deployment bridge freezes them to the
    approved Stage-3 values K450/K800.
    """

    name = "C_error_reduction_rule_aan"

    def __init__(
        self,
        *,
        low_stiffness_n_per_m: float,
        high_stiffness_n_per_m: float,
        error_threshold_m: float = 0.020,
        reference_stiffness_n_per_m: float = 600.0,
        reference_damping_n_s_per_m: float = 225.0,
        inertia_kg: float = 100.0,
    ) -> None:
        if not np.isfinite(error_threshold_m) or error_threshold_m <= 0.0:
            raise ValueError("error_threshold_m must be finite and positive")
        scalar_parameters = {
            "low_stiffness_n_per_m": low_stiffness_n_per_m,
            "high_stiffness_n_per_m": high_stiffness_n_per_m,
            "reference_stiffness_n_per_m": reference_stiffness_n_per_m,
            "reference_damping_n_s_per_m": reference_damping_n_s_per_m,
            "inertia_kg": inertia_kg,
        }
        for name, value in scalar_parameters.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if low_stiffness_n_per_m >= high_stiffness_n_per_m:
            raise ValueError(
                "low_stiffness_n_per_m must be lower than "
                "high_stiffness_n_per_m"
            )
        self.error_threshold_m = float(error_threshold_m)
        self.reference_stiffness_n_per_m = float(reference_stiffness_n_per_m)
        self.reference_damping_n_s_per_m = float(reference_damping_n_s_per_m)
        self.inertia_kg = float(inertia_kg)
        self._inside_parameters = self._parameters_for_stiffness(
            float(low_stiffness_n_per_m)
        )
        self._outside_parameters = self._parameters_for_stiffness(
            float(high_stiffness_n_per_m)
        )

    def _parameters_for_stiffness(
        self,
        stiffness_n_per_m: float,
    ) -> ImpedanceParameters:
        damping = self.reference_damping_n_s_per_m * np.sqrt(
            stiffness_n_per_m / self.reference_stiffness_n_per_m
        )
        return ImpedanceParameters(
            k=np.full(2, stiffness_n_per_m, dtype=np.float64),
            d=np.full(2, damping, dtype=np.float64),
            m=np.full(2, self.inertia_kg, dtype=np.float64),
        )

    def reset(self) -> None:
        return None

    def command(
        self,
        *,
        desired_position_m: np.ndarray,
        measured_position_m: np.ndarray,
    ) -> RuleImpedanceDecision:
        desired = _validate_task_position(
            desired_position_m,
            name="desired_position_m",
        )
        measured = _validate_task_position(
            measured_position_m,
            name="measured_position_m",
        )
        error_vector = desired - measured
        error_norm = float(np.linalg.norm(error_vector))
        if error_norm <= self.error_threshold_m:
            state = "inside_tolerance"
            parameters = self._inside_parameters
        else:
            state = "outside_tolerance"
            parameters = self._outside_parameters
        return RuleImpedanceDecision(
            state=state,
            error_vector_m=error_vector,
            error_norm_m=error_norm,
            parameters=parameters,
        )
