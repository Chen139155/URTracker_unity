"""Single-writer safety state machine for impedance execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np

from v10_bridge.action_contract import (
    ActionContract,
    ActionProcessingResult,
    ImpedanceParameters,
)


class SafetyState(str, Enum):
    NORMAL = "normal"
    CLIPPED = "clipped"
    PROTECT_HOLD = "protect_hold"
    RECOVER = "recover"
    MODEL_DISABLED = "model_disabled"
    MANUAL_STOP = "manual_stop"


@dataclass(frozen=True)
class SafetyConfig:
    force_threshold_n: float = 30.0
    protect_hold_seconds: float = 1.0
    recovery_seconds: float = 0.5
    protective_stiffness_multiplier: float = 4.0
    minimum_parameter_factor: float = 0.2
    maximum_k_factor: float = 6.0
    maximum_d_factor: float = 2.0
    maximum_m_factor: float = 2.0

    def __post_init__(self) -> None:
        values = (
            self.force_threshold_n,
            self.protect_hold_seconds,
            self.recovery_seconds,
            self.protective_stiffness_multiplier,
            self.minimum_parameter_factor,
            self.maximum_k_factor,
            self.maximum_d_factor,
            self.maximum_m_factor,
        )
        if not np.all(np.isfinite(values)) or np.any(np.asarray(values) <= 0.0):
            raise ValueError("all safety configuration values must be finite and positive")


@dataclass(frozen=True)
class SafetyDecision:
    timestamp_seconds: float
    state: SafetyState
    trigger_reason: str
    force_magnitude_n: float
    action: ActionProcessingResult | None
    policy_parameters: ImpedanceParameters
    applied_parameters: ImpedanceParameters
    policy_command_suppressed: bool
    hold_remaining_seconds: float
    recovery_progress: float


def _interpolate(
    start: ImpedanceParameters,
    end: ImpedanceParameters,
    alpha: float,
) -> ImpedanceParameters:
    weight = float(np.clip(alpha, 0.0, 1.0))
    return ImpedanceParameters(
        k=(1.0 - weight) * start.k + weight * end.k,
        d=(1.0 - weight) * start.d + weight * end.d,
        m=(1.0 - weight) * start.m + weight * end.m,
    )


class SafetyLayer:
    """Only component allowed to choose the parameters sent to the controller."""

    def __init__(
        self,
        *,
        action_contract: ActionContract,
        base_parameters: ImpedanceParameters,
        config: SafetyConfig | None = None,
    ) -> None:
        self.action_contract = action_contract
        self.base = base_parameters
        self.config = config or SafetyConfig()
        self.reset()

    def reset(self) -> None:
        self.state = SafetyState.NORMAL
        self.latest_policy_action = np.zeros(
            self.action_contract.dimension, dtype=np.float64
        )
        self.latest_policy_parameters = self.base
        self.applied_parameters = self.base
        self._hold_until: float | None = None
        self._protective_parameters: ImpedanceParameters | None = None
        self._recovery_start_time: float | None = None
        self._recovery_start_parameters: ImpedanceParameters | None = None
        self._last_timestamp: float | None = None

    def _validate_timestamp(self, timestamp_seconds: float) -> float:
        timestamp = float(timestamp_seconds)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp_seconds must be finite")
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            raise ValueError("safety timestamps must be strictly increasing")
        return timestamp

    def _bound_parameters(
        self, parameters: ImpedanceParameters
    ) -> ImpedanceParameters:
        cfg = self.config
        return ImpedanceParameters(
            k=np.clip(
                parameters.k,
                self.base.k * cfg.minimum_parameter_factor,
                self.base.k * cfg.maximum_k_factor,
            ),
            d=np.clip(
                parameters.d,
                self.base.d * cfg.minimum_parameter_factor,
                self.base.d * cfg.maximum_d_factor,
            ),
            m=np.clip(
                parameters.m,
                self.base.m * cfg.minimum_parameter_factor,
                self.base.m * cfg.maximum_m_factor,
            ),
        )

    def _start_hold(self, timestamp: float) -> None:
        cfg = self.config
        self._hold_until = timestamp + cfg.protect_hold_seconds
        protected = ImpedanceParameters(
            k=self.latest_policy_parameters.k * cfg.protective_stiffness_multiplier,
            d=self.latest_policy_parameters.d,
            m=self.latest_policy_parameters.m,
        )
        self._protective_parameters = self._bound_parameters(protected)
        self.applied_parameters = self._protective_parameters
        self.state = SafetyState.PROTECT_HOLD
        self._recovery_start_time = None
        self._recovery_start_parameters = None

    def step(
        self,
        *,
        timestamp_seconds: float,
        dt_seconds: float,
        measured_force_xy_n: Sequence[float],
        raw_policy_action: Sequence[float] | None,
        model_valid: bool = True,
        manual_stop: bool = False,
    ) -> SafetyDecision:
        timestamp = self._validate_timestamp(timestamp_seconds)
        if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
            raise ValueError("dt_seconds must be finite and positive")
        force = np.asarray(measured_force_xy_n, dtype=np.float64)
        if force.shape != (2,) or not np.all(np.isfinite(force)):
            raise ValueError("measured_force_xy_n must be a finite 2-D vector")
        force_magnitude = float(np.linalg.norm(force))

        action_result: ActionProcessingResult | None = None
        if model_valid:
            if raw_policy_action is None:
                raise ValueError("raw_policy_action is required when model_valid=True")
            action_result = self.action_contract.process(
                raw_policy_action,
                previous_action=self.latest_policy_action,
                dt_seconds=dt_seconds,
            )
            self.latest_policy_action = action_result.applied.copy()
            self.latest_policy_parameters = self._bound_parameters(
                self.action_contract.map_to_parameters(
                    self.latest_policy_action, self.base
                )
            )

        trigger_reason = ""
        suppressed = False
        hold_remaining = 0.0
        recovery_progress = 0.0

        if manual_stop:
            self.state = SafetyState.MANUAL_STOP
            self.applied_parameters = self.base
            trigger_reason = "manual_stop"
            suppressed = True
        elif not model_valid:
            self.state = SafetyState.MODEL_DISABLED
            self.latest_policy_action = np.zeros(
                self.action_contract.dimension, dtype=np.float64
            )
            self.latest_policy_parameters = self.base
            self.applied_parameters = self.base
            trigger_reason = "model_unavailable"
            suppressed = True
        elif force_magnitude >= self.config.force_threshold_n:
            if self.state is not SafetyState.PROTECT_HOLD:
                self._start_hold(timestamp)
            else:
                self._hold_until = timestamp + self.config.protect_hold_seconds
            trigger_reason = "force_threshold"
            suppressed = True
            hold_remaining = self.config.protect_hold_seconds
        elif self.state is SafetyState.PROTECT_HOLD:
            if timestamp < float(self._hold_until):
                self.applied_parameters = self._protective_parameters
                trigger_reason = "protect_hold_active"
                suppressed = True
                hold_remaining = max(0.0, float(self._hold_until) - timestamp)
            else:
                self.state = SafetyState.RECOVER
                self._recovery_start_time = timestamp
                self._recovery_start_parameters = self.applied_parameters

        if self.state is SafetyState.RECOVER and not manual_stop:
            elapsed = timestamp - float(self._recovery_start_time)
            recovery_progress = float(
                np.clip(elapsed / self.config.recovery_seconds, 0.0, 1.0)
            )
            self.applied_parameters = _interpolate(
                self._recovery_start_parameters,
                self.latest_policy_parameters,
                recovery_progress,
            )
            suppressed = recovery_progress < 1.0
            trigger_reason = "recovering" if suppressed else ""
            if recovery_progress >= 1.0:
                self.state = SafetyState.NORMAL
                self.applied_parameters = self.latest_policy_parameters
        elif self.state not in {
            SafetyState.PROTECT_HOLD,
            SafetyState.MODEL_DISABLED,
            SafetyState.MANUAL_STOP,
        }:
            self.applied_parameters = self.latest_policy_parameters
            if action_result and (
                action_result.was_clipped or action_result.was_rate_limited
            ):
                self.state = SafetyState.CLIPPED
                trigger_reason = (
                    "action_clipped"
                    if action_result.was_clipped
                    else "action_rate_limited"
                )
            else:
                self.state = SafetyState.NORMAL

        self._last_timestamp = timestamp
        return SafetyDecision(
            timestamp_seconds=timestamp,
            state=self.state,
            trigger_reason=trigger_reason,
            force_magnitude_n=force_magnitude,
            action=action_result,
            policy_parameters=self.latest_policy_parameters,
            applied_parameters=self.applied_parameters,
            policy_command_suppressed=suppressed,
            hold_remaining_seconds=hold_remaining,
            recovery_progress=recovery_progress,
        )

