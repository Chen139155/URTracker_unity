"""Task-first objective contract for closed-loop assist-as-needed control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AssistAsNeededObjectiveConfig:
    trajectory_tolerance_m: float = 0.020
    recoverable_range_m: float = 0.050
    robot_force_scale_n: float = 10.850979408344735

    def __post_init__(self) -> None:
        values = (
            self.trajectory_tolerance_m,
            self.recoverable_range_m,
            self.robot_force_scale_n,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("objective scales must be finite and positive")
        if self.trajectory_tolerance_m >= self.recoverable_range_m:
            raise ValueError("tracking thresholds must be ordered")


@dataclass(frozen=True)
class AssistAsNeededStepObjectives:
    tracking_cost_ratio: float
    assistance_cost_ratio_squared: float
    action_change_cost: float


@dataclass(frozen=True)
class AssistAsNeededSessionOutcome:
    mean_tracking_error_m: float
    median_tracking_error_m: float
    tracking_error_p90_m: float
    maximum_tracking_error_m: float
    time_above_tolerance_fraction: float
    time_above_recoverable_fraction: float
    mean_robot_force_n: float
    robot_force_impulse_n_s: float
    tracking_qualified: bool
    recoverable_qualified: bool
    task_qualified: bool


def step_objectives(
    *,
    tracking_error_m: float,
    robot_force_n: float,
    action: np.ndarray,
    previous_action: np.ndarray,
    config: AssistAsNeededObjectiveConfig | None = None,
) -> AssistAsNeededStepObjectives:
    """Keep tracking and assistance costs separate for constrained learning."""

    cfg = config or AssistAsNeededObjectiveConfig()
    current = np.asarray(action, dtype=np.float64)
    previous = np.asarray(previous_action, dtype=np.float64)
    if (
        not np.isfinite(tracking_error_m)
        or tracking_error_m < 0.0
        or not np.isfinite(robot_force_n)
        or robot_force_n < 0.0
        or current.ndim != 1
        or current.shape != previous.shape
        or not np.all(np.isfinite(current))
        or not np.all(np.isfinite(previous))
    ):
        raise ValueError("objective inputs must be finite and nonnegative")
    return AssistAsNeededStepObjectives(
        tracking_cost_ratio=float(tracking_error_m / cfg.trajectory_tolerance_m),
        assistance_cost_ratio_squared=float(
            (robot_force_n / cfg.robot_force_scale_n) ** 2
        ),
        action_change_cost=float(np.sum(np.abs(current - previous))),
    )


def session_outcome(
    *,
    tracking_errors_m: np.ndarray,
    robot_forces_n: np.ndarray,
    dt_seconds: float,
    config: AssistAsNeededObjectiveConfig | None = None,
) -> AssistAsNeededSessionOutcome:
    """Evaluate task qualification before assistance minimization."""

    cfg = config or AssistAsNeededObjectiveConfig()
    errors = np.asarray(tracking_errors_m, dtype=np.float64)
    forces = np.asarray(robot_forces_n, dtype=np.float64)
    if (
        errors.ndim != 1
        or errors.shape != forces.shape
        or len(errors) == 0
        or not np.all(np.isfinite(errors))
        or not np.all(np.isfinite(forces))
        or np.any(errors < 0.0)
        or np.any(forces < 0.0)
        or not np.isfinite(dt_seconds)
        or dt_seconds <= 0.0
    ):
        raise ValueError("session traces must be aligned, finite, and nonnegative")
    tracking_qualified = bool(np.median(errors) <= cfg.trajectory_tolerance_m)
    recoverable_qualified = bool(np.all(errors <= cfg.recoverable_range_m))
    return AssistAsNeededSessionOutcome(
        mean_tracking_error_m=float(np.mean(errors)),
        median_tracking_error_m=float(np.median(errors)),
        tracking_error_p90_m=float(np.quantile(errors, 0.90)),
        maximum_tracking_error_m=float(np.max(errors)),
        time_above_tolerance_fraction=float(
            np.mean(errors > cfg.trajectory_tolerance_m)
        ),
        time_above_recoverable_fraction=float(
            np.mean(errors > cfg.recoverable_range_m)
        ),
        mean_robot_force_n=float(np.mean(forces)),
        robot_force_impulse_n_s=float(np.sum(forces) * dt_seconds),
        tracking_qualified=tracking_qualified,
        recoverable_qualified=recoverable_qualified,
        task_qualified=bool(tracking_qualified and recoverable_qualified),
    )


def qualifies_for_promotion(
    candidate: AssistAsNeededSessionOutcome,
    reference: AssistAsNeededSessionOutcome,
) -> bool:
    """Accept lower assistance only after the candidate meets the task standard."""

    if not candidate.task_qualified:
        return False
    if not reference.task_qualified:
        return True
    return candidate.mean_robot_force_n < reference.mean_robot_force_n
