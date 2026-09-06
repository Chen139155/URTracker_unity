"""Common controller interface for fixed, rule-based, and SAC policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np

from v10_bridge.action_contract import ActionContract


class Controller(Protocol):
    name: str

    def reset(self) -> None: ...

    def predict(
        self, observation: np.ndarray, info: Mapping[str, Any]
    ) -> np.ndarray: ...


class ActionHoldController:
    """Update a supervisory controller only once per declared hold interval."""

    def __init__(self, controller: Controller, *, hold_steps: int) -> None:
        if hold_steps <= 0:
            raise ValueError("hold steps must be positive")
        self.controller = controller
        self.hold_steps = int(hold_steps)
        self.name = controller.name
        self._remaining_steps = 0
        self._action: np.ndarray | None = None

    def reset(self) -> None:
        self.controller.reset()
        self._remaining_steps = 0
        self._action = None

    def predict(
        self, observation: np.ndarray, info: Mapping[str, Any]
    ) -> np.ndarray:
        if self._remaining_steps <= 0 or self._action is None:
            self._action = np.asarray(
                self.controller.predict(observation, info),
                dtype=np.float32,
            ).copy()
            self._remaining_steps = self.hold_steps
        self._remaining_steps -= 1
        return self._action.copy()


@dataclass
class FixedController:
    action_dimension: int
    name: str = "fixed"

    def reset(self) -> None:
        return None

    def predict(
        self, observation: np.ndarray, info: Mapping[str, Any]
    ) -> np.ndarray:
        return np.zeros(self.action_dimension, dtype=np.float32)


class ConstantResidualController:
    """Hold one declared physical residual for reward-landscape diagnostics."""

    def __init__(
        self,
        action_contract: ActionContract,
        residual_action: np.ndarray,
        *,
        name: str | None = None,
    ) -> None:
        self.contract = action_contract
        self.residual_action = self.contract.validate(residual_action)
        self.name = name or "constant_residual"

    def reset(self) -> None:
        return None

    def predict(
        self, observation: np.ndarray, info: Mapping[str, Any]
    ) -> np.ndarray:
        return self.contract.residual_to_normalized(
            self.residual_action
        ).astype(np.float32)


class RuleAANController:
    """Transparent direction-aware baseline using the same action contract."""

    name = "rule_aan"

    def __init__(
        self,
        action_contract: ActionContract,
        *,
        trajectory_tolerance_m: float = 0.02,
        error_scale_m: float = 0.05,
        force_scale_n: float = 30.0,
        robot_support_reference_n: float = 0.35,
        smoothing: float = 0.20,
    ) -> None:
        self.contract = action_contract
        self.trajectory_tolerance_m = trajectory_tolerance_m
        self.error_scale_m = error_scale_m
        self.force_scale_n = force_scale_n
        if robot_support_reference_n <= 0.0:
            raise ValueError("robot support reference must be positive")
        self.robot_support_reference_n = robot_support_reference_n
        self.smoothing = smoothing
        self._last_residual = np.zeros(self.contract.dimension)

    def reset(self) -> None:
        self._last_residual = np.zeros(self.contract.dimension)

    def predict(
        self, observation: np.ndarray, info: Mapping[str, Any]
    ) -> np.ndarray:
        raw = info["raw_observation"]
        error = float(raw["e_current_m"])
        error_rate = float(raw["e_rate_mps"])
        force_motion = float(raw["f_motion_n"])
        force_correction = float(raw["f_correction_n"])

        error_need = np.clip(
            max(0.0, error - self.trajectory_tolerance_m) / self.error_scale_m,
            0.0,
            1.0,
        )
        worsening_need = np.clip(max(0.0, error_rate) / 0.02, 0.0, 1.0)
        counter_need = np.clip(max(0.0, -force_motion) / self.force_scale_n, 0.0, 1.0)
        away_need = np.clip(
            max(0.0, -force_correction) / self.force_scale_n, 0.0, 1.0
        )
        mechanics_first_need = info.get("assistance_need_score")
        if mechanics_first_need is None:
            need = float(
                np.clip(
                    0.45 * error_need
                    + 0.25 * worsening_need
                    + 0.20 * counter_need
                    + 0.10 * away_need,
                    0.0,
                    1.0,
                )
            )
            assistance_gap = None
        else:
            need = float(np.clip(mechanics_first_need, 0.0, 1.0))
            robot_support = float(
                max(0.0, info.get("robot_task_support_n", 0.0))
            )
            robot_support_ratio = float(
                np.clip(
                    robot_support / self.robot_support_reference_n,
                    0.0,
                    1.0,
                )
            )
            assistance_gap = need - robot_support_ratio

        if assistance_gap is None:
            helpful_contribution = np.clip(
                max(0.0, force_motion) / self.force_scale_n,
                0.0,
                1.0,
            )
            good_task = float(
                error <= self.trajectory_tolerance_m and error_rate <= 0.0
            )
            reduce_assistance = good_task * helpful_contribution
            delta_k = float(
                np.clip(
                    -0.30 * (1.0 - need)
                    - 0.10 * reduce_assistance
                    + need,
                    -0.40,
                    1.00,
                )
            )
            delta_d = float(
                np.clip(
                    -0.08 * (1.0 - need) + 0.30 * need,
                    -0.15,
                    0.30,
                )
            )
        else:
            # The rule responds to unmet assistance, not to assistance need
            # alone. Negative gap therefore withdraws robot impedance.
            delta_k = float(np.clip(assistance_gap, -0.40, 1.00))
            delta_d = float(
                np.clip(0.30 * assistance_gap, -0.15, 0.30)
            )
        if self.contract.order == ("delta_k",):
            target = np.array([delta_k], dtype=np.float64)
        else:
            target = np.array([delta_k, delta_d], dtype=np.float64)
        if "delta_m" in self.contract.order:
            target = np.append(target, 0.0)
        residual = (
            (1.0 - self.smoothing) * self._last_residual
            + self.smoothing * target
        )
        self._last_residual = residual
        return self.contract.residual_to_normalized(residual).astype(np.float32)


class SACController:
    """Deterministic Stable-Baselines3 controller."""

    name = "sac"

    def __init__(self, model: Any) -> None:
        self.model = model

    def reset(self) -> None:
        return None

    def predict(
        self, observation: np.ndarray, info: Mapping[str, Any]
    ) -> np.ndarray:
        action, _ = self.model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

