"""Direction-aware AAN reward decomposition.

All penalty terms are non-positive.  Large abnormal forces are intentionally
absent: they belong to the deterministic safety layer, not the learned reward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    trajectory_tolerance_m: float = 0.02
    error_scale_m: float = 0.05
    robot_force_scale_n: float = 15.0
    w_tracking_within_tolerance: float = 0.70
    w_tracking_excess: float = 4.0
    w_robot_contribution: float = 32.0
    w_action_smoothness: float = 0.1


@dataclass(frozen=True)
class RewardResult:
    total: float
    tracking: float
    robot_contribution: float
    action_smoothness: float

    def as_dict(self) -> dict[str, float]:
        return {
            "r_total": self.total,
            "r_tracking": self.tracking,
            "r_robot_contribution": self.robot_contribution,
            "r_action_smoothness": self.action_smoothness,
        }


def tracking_penalty(error_m: float, config: RewardConfig) -> float:
    """Return the slope-continuous physical tracking objective for one state."""

    if not np.isfinite(error_m) or error_m < 0.0:
        raise ValueError("error_m must be finite and non-negative")
    excess_error = max(0.0, error_m - config.trajectory_tolerance_m)
    within_tolerance_ratio = min(
        error_m / config.trajectory_tolerance_m,
        1.0,
    )
    return float(
        -config.w_tracking_within_tolerance * within_tolerance_ratio**2
        -2.0
        * config.w_tracking_within_tolerance
        * (excess_error / config.trajectory_tolerance_m)
        -config.w_tracking_excess
        * (excess_error / config.error_scale_m) ** 2
    )


def compute_aan_reward(
    *,
    error_m: float,
    robot_command_force_n: Sequence[float],
    action: Sequence[float],
    previous_action: Sequence[float],
    config: RewardConfig | None = None,
) -> RewardResult:
    """Compute an interpretable AAN reward from executed robot contribution."""

    cfg = config or RewardConfig()
    if not np.isfinite(error_m) or error_m < 0.0:
        raise ValueError("error_m must be finite and non-negative")
    for name, value in (
        ("w_tracking_within_tolerance", cfg.w_tracking_within_tolerance),
        ("w_tracking_excess", cfg.w_tracking_excess),
        ("w_robot_contribution", cfg.w_robot_contribution),
        ("w_action_smoothness", cfg.w_action_smoothness),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    robot_force = np.asarray(robot_command_force_n, dtype=np.float64)
    current_action = np.asarray(action, dtype=np.float64)
    prior_action = np.asarray(previous_action, dtype=np.float64)
    if (
        robot_force.ndim != 1
        or current_action.ndim != 1
        or prior_action.shape != current_action.shape
        or not np.all(np.isfinite(robot_force))
        or not np.all(np.isfinite(current_action))
        or not np.all(np.isfinite(prior_action))
    ):
        raise ValueError("force/action inputs must be finite one-dimensional vectors")

    tracking = tracking_penalty(error_m, cfg)

    robot_force_ratio = float(np.linalg.norm(robot_force) / cfg.robot_force_scale_n)
    robot_contribution = (
        -cfg.w_robot_contribution * robot_force_ratio**2
    )
    action_smoothness = -cfg.w_action_smoothness * float(
        np.sum(np.abs(current_action - prior_action))
    )
    total = tracking + robot_contribution + action_smoothness

    return RewardResult(
        total=float(total),
        tracking=float(tracking),
        robot_contribution=float(robot_contribution),
        action_smoothness=float(action_smoothness),
    )
