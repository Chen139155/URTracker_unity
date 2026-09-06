"""Zero-learning, complete-session gaze challenge for causal data coverage."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from v10_bridge.action_contract import ActionContract

from .continuous_task_first import TaskMode
from .continuous_task_first_sac import ContinuousPolicyDecision
from .gaze_processor_task_first_sac import (
    GAZE_OBSERVATION_INDEX,
    MULTIMODAL_OBSERVATION_DIM,
)


@dataclass(frozen=True)
class RegisteredChallenge:
    event_decision_index: int
    reduction_amplitude: float
    hold_decisions: int = 5
    lower_residual_bound: float = -0.8

    def __post_init__(self) -> None:
        values = np.asarray(
            [self.reduction_amplitude, self.lower_residual_bound], dtype=float
        )
        if (
            self.event_decision_index < 0
            or self.hold_decisions <= 0
            or not np.isfinite(values).all()
            or self.reduction_amplitude <= 0.0
        ):
            raise ValueError("registered challenge values are invalid")


class FrozenMechanicalChallengeController:
    """Run frozen B except for one preregistered maintenance challenge.

    Gaze never enters the retained mechanical controller.  The intervention is
    indexed by a policy-independent measured-gaze event registration and is
    used only to collect action-conditioned consequences, not as a deployable
    controller or an action label.
    """

    def __init__(
        self,
        mechanical_controller: Any,
        *,
        action_contract: ActionContract,
        challenge: RegisteredChallenge,
    ) -> None:
        self.mechanical_controller = mechanical_controller
        self.action_contract = action_contract
        self.challenge = challenge
        self.decision_index = 0
        self.event_mode: str | None = None
        self.event_baseline_residual: float | None = None
        self.challenge_target_residual: float | None = None
        self.full_headroom = False
        self.challenge_decisions_emitted = 0

    @staticmethod
    def _mechanical_observations(observations: np.ndarray) -> np.ndarray:
        values = np.asarray(observations)
        if values.ndim != 2 or values.shape[1] != MULTIMODAL_OBSERVATION_DIM:
            raise ValueError("challenge collection requires 13-D A observations")
        return np.delete(values, GAZE_OBSERVATION_INDEX, axis=1)

    def decide(
        self,
        observations: np.ndarray,
        previous_actions: np.ndarray,
        valid: np.ndarray,
        *,
        mode: TaskMode,
        current_applied_residual: float,
        deterministic: bool,
    ) -> ContinuousPolicyDecision:
        base = self.mechanical_controller.decide(
            self._mechanical_observations(observations),
            previous_actions,
            valid,
            mode=mode,
            current_applied_residual=current_applied_residual,
            deterministic=deterministic,
        )
        index = self.decision_index
        self.decision_index += 1

        first = self.challenge.event_decision_index
        last = first + self.challenge.hold_decisions
        if index == first:
            self.event_mode = mode.value
            self.event_baseline_residual = float(current_applied_residual)
            target = self.event_baseline_residual - self.challenge.reduction_amplitude
            self.full_headroom = target >= self.challenge.lower_residual_bound - 1e-12
            if mode is TaskMode.THERAPY and self.full_headroom:
                self.challenge_target_residual = target

        if (
            first <= index < last
            and self.challenge_target_residual is not None
        ):
            target = self.challenge_target_residual
            normalized = float(
                self.action_contract.residual_to_normalized([target])[0]
            )
            self.challenge_decisions_emitted += 1
            return replace(
                base,
                selected_normalized_target=normalized,
                selected_residual_target=target,
                selection_branch="registered_balanced_gaze_challenge",
            )
        return base

    def audit(self) -> dict[str, Any]:
        return {
            "event_decision_index": self.challenge.event_decision_index,
            "event_mode": self.event_mode,
            "event_baseline_residual": self.event_baseline_residual,
            "reduction_amplitude": self.challenge.reduction_amplitude,
            "challenge_target_residual": self.challenge_target_residual,
            "full_headroom": self.full_headroom,
            "challenge_decisions_emitted": self.challenge_decisions_emitted,
            "required_challenge_decisions": self.challenge.hold_decisions,
        }
