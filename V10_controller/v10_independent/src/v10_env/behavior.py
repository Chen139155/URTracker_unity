"""Patient-owned gaze behavior and voluntary-participation dynamics."""

from __future__ import annotations

from enum import Enum

import numpy as np


class ParticipationState(str, Enum):
    HIGH = "high"
    LOW = "low"


class BehaviorProfile(str, Enum):
    """Measured gaze-event histories used for patient coverage."""

    STABLE_ATTENTIVE = "stable_attentive"
    TRANSIENT_LAPSE = "single_transient_gaze_lapse"
    SUSTAINED_LAPSE = "single_sustained_gaze_lapse"
    RECURRENT_LAPSE = "recurrent_gaze_lapse"

    # Source compatibility for historical scripts. Enum iteration exposes only
    # the four active gaze-driven profiles above.
    STABLE_HIGH = STABLE_ATTENTIVE
    STABLE_LOW = SUSTAINED_LAPSE
    LAPSE_RECOVERY = TRANSIENT_LAPSE
    LAPSE_PERSISTENT = SUSTAINED_LAPSE
    RECURRENT = RECURRENT_LAPSE
    CHALLENGE_RESPONSIVE = TRANSIENT_LAPSE


_LEGACY_PROFILE_NAMES = {
    "stable_high_participation": BehaviorProfile.STABLE_ATTENTIVE,
    "stable_low_participation": BehaviorProfile.SUSTAINED_LAPSE,
    "single_lapse_then_recovery": BehaviorProfile.TRANSIENT_LAPSE,
    "single_lapse_then_persistent_low": BehaviorProfile.SUSTAINED_LAPSE,
    "recurrent_lapse_and_recovery": BehaviorProfile.RECURRENT_LAPSE,
    "challenge_responsive_recovery": BehaviorProfile.TRANSIENT_LAPSE,
}


def coerce_behavior_profile(profile: BehaviorProfile | str) -> BehaviorProfile:
    if isinstance(profile, BehaviorProfile):
        return profile
    name = str(profile)
    if name in _LEGACY_PROFILE_NAMES:
        return _LEGACY_PROFILE_NAMES[name]
    return BehaviorProfile(name)


class ParticipationBehaviorTree:
    """Convert this patient's measured gaze state into gradual recruitment."""

    def __init__(
        self,
        profile: BehaviorProfile | str = BehaviorProfile.STABLE_ATTENTIVE,
        *,
        response_half_time_seconds: float = 1.625,
        recovery_half_time_seconds: float = 1.625,
    ) -> None:
        values = np.asarray(
            [response_half_time_seconds, recovery_half_time_seconds],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("participation half times must be finite and positive")
        self.response_half_time_seconds = float(response_half_time_seconds)
        self.recovery_half_time_seconds = float(recovery_half_time_seconds)
        self.reset(profile)

    def reset(self, profile: BehaviorProfile | str | None = None) -> None:
        if profile is not None:
            self.profile = coerce_behavior_profile(profile)
        elif not hasattr(self, "profile"):
            self.profile = BehaviorProfile.STABLE_ATTENTIVE
        self.state = ParticipationState.HIGH
        self.loss_activation = 0.0
        self.transition_count = 0
        self.last_transition_seconds: float | None = None
        self.gaze_event_count = 0
        self.challenge_recovery_occurred = False
        self._previous_gaze_state = "normal"

    @property
    def recruitment_endpoint(self) -> float:
        return float(1.0 - self.loss_activation)

    def recruitment_fraction(self, low_fraction: float) -> float:
        low = float(low_fraction)
        if not np.isfinite(low) or not 0.0 <= low < 1.0:
            raise ValueError("low recruitment fraction must be inside [0, 1)")
        return float(1.0 - self.loss_activation * (1.0 - low))

    def step(
        self,
        time_seconds: float,
        *,
        dt_seconds: float,
        gaze_attention_state: str,
        gaze_event_onset: bool = False,
        gaze_event_recovery: bool = False,
    ) -> ParticipationState:
        values = np.asarray([time_seconds, dt_seconds], dtype=np.float64)
        if (
            not np.all(np.isfinite(values))
            or time_seconds < 0.0
            or dt_seconds <= 0.0
        ):
            raise ValueError("behavior time values must be finite and valid")
        if gaze_attention_state not in {"normal", "mild", "severe"}:
            raise ValueError("gaze_attention_state must be normal, mild, or severe")

        previous = self.state
        non_normal = gaze_attention_state != "normal"
        self.state = (
            ParticipationState.LOW if non_normal else ParticipationState.HIGH
        )
        target_loss = float(non_normal)
        half_time = (
            self.response_half_time_seconds
            if non_normal
            else self.recovery_half_time_seconds
        )
        blend = float(1.0 - np.exp(-np.log(2.0) * dt_seconds / half_time))
        self.loss_activation += blend * (target_loss - self.loss_activation)
        self.loss_activation = float(np.clip(self.loss_activation, 0.0, 1.0))

        inferred_onset = non_normal and self._previous_gaze_state == "normal"
        if bool(gaze_event_onset) or inferred_onset:
            self.gaze_event_count += 1
        if self.state is not previous:
            self.transition_count += 1
            self.last_transition_seconds = float(time_seconds)
            if previous is ParticipationState.LOW and self.state is ParticipationState.HIGH:
                self.challenge_recovery_occurred = True
        if gaze_event_recovery and self.state is not ParticipationState.HIGH:
            raise ValueError("a gaze recovery flag requires normal gaze")
        self._previous_gaze_state = gaze_attention_state
        return self.state


BEHAVIOR_PROFILE_NAMES = tuple(profile.value for profile in BehaviorProfile)
