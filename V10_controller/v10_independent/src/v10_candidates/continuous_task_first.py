"""Interfaces for the proposed continuous, task-first AAN controller.

This module deliberately contains no training loop.  It isolates the approved
continuous action, measured mode switching, execution trace, and learner
responsibility contracts before any simulator or learner run is authorized.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np
import torch
from torch import nn

from v10_bridge.action_contract import ActionContract
from v10_safety.safety_layer import SafetyDecision

from .recurrent_sac import RecurrentGaussianActor, RecurrentTwinCritic


TRACKING_TOLERANCE_M = 0.020
TRACKING_MARGIN_LIMIT = 0.0


class TaskMode(str, Enum):
    """Measured supervisory mode; it is not a patient or behavior label."""

    RECOVERY = "recovery"
    CONFIRM = "confirm"
    THERAPY = "therapy"


@dataclass(frozen=True)
class ModeTransition:
    previous_mode: TaskMode
    current_mode: TaskMode
    block_median_tracking_error_m: float
    block_qualified: bool
    next_block_holds_current_stiffness: bool


class MeasuredTaskModeSupervisor:
    """Stabilize the 20 mm boundary using one measured confirmation block."""

    def __init__(self, tolerance_m: float = TRACKING_TOLERANCE_M) -> None:
        tolerance = float(tolerance_m)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tracking tolerance must be finite and positive")
        self.tolerance_m = tolerance
        self.reset()

    def reset(self) -> None:
        self.mode = TaskMode.RECOVERY

    def observe_completed_block(self, median_error_m: float) -> ModeTransition:
        error = float(median_error_m)
        if not np.isfinite(error) or error < 0.0:
            raise ValueError("block median tracking error must be finite and non-negative")
        qualified = error <= self.tolerance_m
        previous = self.mode
        if previous is TaskMode.RECOVERY:
            self.mode = TaskMode.CONFIRM if qualified else TaskMode.RECOVERY
        elif previous is TaskMode.CONFIRM:
            self.mode = TaskMode.THERAPY if qualified else TaskMode.RECOVERY
        elif previous is TaskMode.THERAPY:
            self.mode = TaskMode.THERAPY if qualified else TaskMode.RECOVERY
        else:  # pragma: no cover - Enum exhaustiveness guard.
            raise RuntimeError(f"unsupported task mode: {previous}")
        return ModeTransition(
            previous_mode=previous,
            current_mode=self.mode,
            block_median_tracking_error_m=error,
            block_qualified=qualified,
            next_block_holds_current_stiffness=self.mode is TaskMode.CONFIRM,
        )


@dataclass(frozen=True)
class ContinuousTaskFirstDecision:
    mode: TaskMode
    selection_branch: str
    selected_target_residual: float
    actor_target_residual: float
    recovery_target_residual: float
    current_applied_residual: float
    actor_tracking_first: float
    actor_tracking_second: float
    actor_proposal_feasible: bool
    tracking_override_applied: bool


def _finite_scalar(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def select_continuous_task_first_target(
    *,
    mode: TaskMode,
    actor_target_residual: float,
    recovery_target_residual: float,
    current_applied_residual: float,
    actor_tracking_first: float,
    actor_tracking_second: float,
    residual_bounds: tuple[float, float] = (-0.8, 1.2),
    tracking_margin_limit: float = TRACKING_MARGIN_LIMIT,
) -> ContinuousTaskFirstDecision:
    """Apply the approved priority without changing the measured task mode.

    The caller supplies the conservative recovery target computed from the
    continuous tracking Critics.  A therapy proposal that is not feasible is
    overridden for that block, but only measured block outcomes update mode.
    """

    if not isinstance(mode, TaskMode):
        raise TypeError("mode must be a TaskMode")
    actor = _finite_scalar("actor target", actor_target_residual)
    recovery = _finite_scalar("recovery target", recovery_target_residual)
    current = _finite_scalar("current applied residual", current_applied_residual)
    first = _finite_scalar("first tracking prediction", actor_tracking_first)
    second = _finite_scalar("second tracking prediction", actor_tracking_second)
    limit = _finite_scalar("tracking margin limit", tracking_margin_limit)
    low, high = (float(residual_bounds[0]), float(residual_bounds[1]))
    if not np.isfinite((low, high)).all() or low >= high:
        raise ValueError("residual bounds must be finite and ordered")
    for name, value in (("actor", actor), ("recovery", recovery), ("current", current)):
        if value < low or value > high:
            raise ValueError(f"{name} residual lies outside approved bounds")

    feasible = max(first, second) <= limit
    if mode is TaskMode.RECOVERY:
        selected = recovery
        branch = "measured_recovery"
        override = False
    elif mode is TaskMode.CONFIRM:
        selected = current
        branch = "measured_confirmation_hold"
        override = False
    elif feasible:
        selected = actor
        branch = "qualified_continuous_actor"
        override = False
    else:
        selected = recovery
        branch = "therapy_tracking_override"
        override = True
    return ContinuousTaskFirstDecision(
        mode=mode,
        selection_branch=branch,
        selected_target_residual=selected,
        actor_target_residual=actor,
        recovery_target_residual=recovery,
        current_applied_residual=current,
        actor_tracking_first=first,
        actor_tracking_second=second,
        actor_proposal_feasible=feasible,
        tracking_override_applied=override,
    )


@dataclass(frozen=True)
class ContinuousUpdateResponsibility:
    update_tracking_critics: bool
    update_therapeutic_critics: bool
    update_actor: bool
    update_temperature: bool


def continuous_update_responsibility(
    *, mode: TaskMode, actor_proposal_feasible: bool
) -> ContinuousUpdateResponsibility:
    """Declare the existing qualified-only Actor/temperature responsibility."""

    if not isinstance(mode, TaskMode):
        raise TypeError("mode must be a TaskMode")
    qualified_actor_path = mode is TaskMode.THERAPY and bool(actor_proposal_feasible)
    return ContinuousUpdateResponsibility(
        update_tracking_critics=True,
        update_therapeutic_critics=True,
        update_actor=qualified_actor_path,
        update_temperature=qualified_actor_path,
    )


class ContinuousTaskFirstNetworks(nn.Module):
    """Network topology only; no scalarized constrained-SAC update is included."""

    def __init__(
        self,
        observation_dim: int,
        *,
        action_dim: int = 1,
        hidden_dim: int = 48,
        head_dim: int = 48,
    ) -> None:
        super().__init__()
        if action_dim != 1:
            raise ValueError("the approved impedance migration has one continuous action")
        self.actor = RecurrentGaussianActor(
            observation_dim,
            action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )
        self.tracking_critics = RecurrentTwinCritic(
            observation_dim,
            action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )
        self.therapeutic_critics = RecurrentTwinCritic(
            observation_dim,
            action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )


@dataclass(frozen=True)
class ContinuousActionBlockRecord:
    """One policy target and its complete physical execution trajectory."""

    requested_normalized_target: float
    requested_residual_target: float
    applied_residual_trace: tuple[float, ...]
    applied_k_trace_n_per_m: tuple[float, ...]
    applied_d_trace_n_s_per_m: tuple[float, ...]
    rate_limited_trace: tuple[bool, ...]
    dt_seconds: float

    @property
    def physical_sample_count(self) -> int:
        return len(self.applied_residual_trace)

    @property
    def replay_commanded_action(self) -> np.ndarray:
        """The action that determines the ramp from the observed starting K."""

        return np.asarray([self.requested_normalized_target], dtype=np.float32)

    def as_dict(self) -> dict[str, object]:
        return {
            "requested_normalized_target": self.requested_normalized_target,
            "requested_residual_target": self.requested_residual_target,
            "applied_residual_trace": list(self.applied_residual_trace),
            "applied_k_trace_n_per_m": list(self.applied_k_trace_n_per_m),
            "applied_d_trace_n_s_per_m": list(self.applied_d_trace_n_s_per_m),
            "rate_limited_trace": list(self.rate_limited_trace),
            "dt_seconds": self.dt_seconds,
            "physical_sample_count": self.physical_sample_count,
        }


def build_continuous_action_block_record(
    *,
    action_contract: ActionContract,
    requested_normalized_target: float,
    decisions: Sequence[SafetyDecision],
    dt_seconds: float,
) -> ContinuousActionBlockRecord:
    """Freeze one raw target together with all actually applied safety outputs."""

    if action_contract.dimension != 1:
        raise ValueError("continuous K migration requires a one-dimensional contract")
    normalized = _finite_scalar("requested normalized target", requested_normalized_target)
    if normalized < -1.0 or normalized > 1.0:
        raise ValueError("normalized target must lie in [-1, 1]")
    dt = _finite_scalar("physical dt", dt_seconds)
    if dt <= 0.0:
        raise ValueError("physical dt must be positive")
    if not decisions:
        raise ValueError("at least one physical safety decision is required")
    residual_target = float(
        action_contract.normalized_to_residual([normalized])[0]
    )
    residuals: list[float] = []
    stiffness: list[float] = []
    damping: list[float] = []
    limited: list[bool] = []
    for decision in decisions:
        if decision.action is None:
            raise ValueError("every recorded decision must contain a policy action")
        residuals.append(float(decision.action.applied[0]))
        stiffness.append(float(np.asarray(decision.applied_parameters.k).reshape(-1)[0]))
        damping.append(float(np.asarray(decision.applied_parameters.d).reshape(-1)[0]))
        limited.append(bool(decision.action.was_rate_limited))
    arrays = (residuals, stiffness, damping)
    if not all(np.all(np.isfinite(values)) for values in arrays):
        raise ValueError("applied action trajectory must be finite")
    return ContinuousActionBlockRecord(
        requested_normalized_target=normalized,
        requested_residual_target=residual_target,
        applied_residual_trace=tuple(residuals),
        applied_k_trace_n_per_m=tuple(stiffness),
        applied_d_trace_n_s_per_m=tuple(damping),
        rate_limited_trace=tuple(limited),
        dt_seconds=dt,
    )

