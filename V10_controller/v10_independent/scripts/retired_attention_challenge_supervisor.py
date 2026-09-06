"""Retired audit-only gaze challenge controller.

This preserves reproducibility of the three failed attention-supervisor
audits. It is intentionally outside ``src`` and must not be used by the active
environment, policy, or deployment path.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping

import numpy as np

from v10_bridge.action_contract import ActionContract
from v10_policy.controllers import Controller


class RetiredAttentionChallengeSupervisor:
    """Historical aggregate-window supervisor retained for audit replay."""

    def __init__(
        self,
        controller: Controller,
        action_contract: ActionContract,
        *,
        challenge_delta_k_cap: float = -0.60,
        recoverable_tracking_error_m: float = 0.05,
        qualification_history_seconds: float = 0.50,
        decision_hz: float = 50.0,
        trajectory_tolerance_m: float = 0.02,
        support_noise_floor_n: float = 0.50,
    ) -> None:
        validation_action = np.zeros(action_contract.dimension, dtype=np.float64)
        validation_action[action_contract.order.index("delta_k")] = (
            challenge_delta_k_cap
        )
        action_contract.validate(validation_action)
        self.controller = controller
        self.contract = action_contract
        self.challenge_delta_k_cap = float(challenge_delta_k_cap)
        self.recoverable_tracking_error_m = float(recoverable_tracking_error_m)
        self.qualification_history_steps = max(
            1,
            int(round(qualification_history_seconds * decision_hz)),
        )
        self.trajectory_tolerance_m = float(trajectory_tolerance_m)
        self.support_noise_floor_n = float(support_noise_floor_n)
        self.name = f"retired_attention_challenge_{controller.name}"
        self.last_challenge_active = False
        self._event_challenge_latched = False
        self._qualification_history: deque[
            tuple[float, float, float, float]
        ] = deque(maxlen=self.qualification_history_steps)

    @property
    def pre_event_qualification_ready(self) -> bool:
        if len(self._qualification_history) != self.qualification_history_steps:
            return False
        values = np.asarray(self._qualification_history, dtype=np.float64)
        mean_error, mean_patient, mean_robot, mean_opposing = np.mean(
            values,
            axis=0,
        )
        robot_dominant = bool(
            mean_robot >= self.support_noise_floor_n
            and mean_robot > mean_patient
        )
        return bool(
            mean_error <= self.trajectory_tolerance_m
            and mean_patient >= self.support_noise_floor_n
            and mean_patient > mean_opposing
            and not robot_dominant
        )

    def reset(self) -> None:
        self.controller.reset()
        self.last_challenge_active = False
        self._event_challenge_latched = False
        self._qualification_history.clear()

    def predict(
        self,
        observation: np.ndarray,
        info: Mapping[str, Any],
    ) -> np.ndarray:
        requested = self.contract.normalized_to_residual(
            self.controller.predict(observation, info)
        )
        applied = requested.copy()
        tracking_error = float(
            info.get("raw_observation", {}).get("e_current_m", np.inf)
        )
        gaze_state = info.get("gaze_attention_state")
        if gaze_state == "normal":
            self._event_challenge_latched = False
            self._qualification_history.append(
                (
                    tracking_error,
                    float(info.get("patient_task_support_n", 0.0)),
                    float(info.get("robot_task_support_n", 0.0)),
                    float(info.get("patient_opposing_force_n", np.inf)),
                )
            )
        elif bool(info.get("gaze_deviation_event_onset", False)):
            self._event_challenge_latched = self.pre_event_qualification_ready
        eligible = bool(
            gaze_state == "deviated"
            and self._event_challenge_latched
            and tracking_error <= self.recoverable_tracking_error_m
        )
        delta_k_index = self.contract.order.index("delta_k")
        if eligible:
            applied[delta_k_index] = min(
                applied[delta_k_index],
                self.challenge_delta_k_cap,
            )
        self.last_challenge_active = bool(
            eligible
            and applied[delta_k_index] < requested[delta_k_index] - 1.0e-12
        )
        return self.contract.residual_to_normalized(applied).astype(np.float32)
