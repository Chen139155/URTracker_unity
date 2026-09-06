"""Isolated action-conditioned patient response candidate for V10.

The default gaze generator remains the owner of continuous measured gaze
samples and downstream grading.  This candidate can reconnect an ongoing
non-normal interval to a measured recovery suffix after an observable robot
assistance withdrawal has remained recoverable for a fixed confirmation
window.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Collection, Mapping

import numpy as np

from v10_env.behavior import BehaviorProfile
from v10_env.env import V10AssistEnv
from v10_env.gaze_generator import GazeConfig, GazeGenerator, GazeSample


class PatientResponseBranch(str, Enum):
    STABLE = "stable"
    CHALLENGE_RESPONSIVE = "challenge_responsive"
    PERSISTENT_LOW = "persistent_low"


@dataclass(frozen=True)
class ActionConditionedResponseConfig:
    baseline_seconds: float = 0.50
    confirmation_seconds: float = 0.50
    continuity_quantile: float = 0.95


@dataclass(frozen=True)
class ResponseFeedback:
    time_seconds: float
    applied_delta_k: float
    robot_task_support_n: float
    tracking_error_m: float


@dataclass(frozen=True)
class RecoveryCandidate:
    source_sequence_index: int
    source_index: int
    samples_until_recovery: int


class ActionConditionedGazeGenerator(GazeGenerator):
    """Measured gaze with a deterministic, action-conditioned suffix branch."""

    _RECOVERY_CACHE: dict[int, tuple[RecoveryCandidate, ...]] = {}
    _CONTINUITY_CACHE: dict[int, tuple[float, float]] = {}

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        response_branch: PatientResponseBranch | str,
        config: GazeConfig | None = None,
        response_config: ActionConditionedResponseConfig | None = None,
        empirical_sequences: tuple[np.ndarray, ...] | None = None,
    ) -> None:
        self.response_branch = PatientResponseBranch(response_branch)
        self.response_config = response_config or ActionConditionedResponseConfig()
        self._emitted_source_sequence_index = -1
        self._emitted_source_start_index = -1
        self._emitted_source_sample_index = -1
        self._validate_response_config()
        super().__init__(rng, config=config, empirical_sequences=empirical_sequences)
        cache_key = id(self._empirical_sequences)
        if cache_key not in self._RECOVERY_CACHE:
            self._RECOVERY_CACHE[cache_key] = self._build_recovery_candidates()
        if cache_key not in self._CONTINUITY_CACHE:
            self._CONTINUITY_CACHE[cache_key] = self._empirical_continuity_limits()
        self._recovery_candidates = self._RECOVERY_CACHE[cache_key]
        self._step_change_limit, self._velocity_change_limit = self._CONTINUITY_CACHE[
            cache_key
        ]
        self._feedback_history: deque[ResponseFeedback] = deque()
        self._event_baseline_delta_k: float | None = None
        self._event_baseline_robot_support_n: float | None = None
        self._event_baseline_duration_seconds = 0.0
        self._condition_elapsed_seconds = 0.0
        self._response_eligible = False
        self._response_triggered = False
        self._response_failure_reason: str | None = None
        self._response_time_seconds: float | None = None
        self._recovery_source_sequence_index: int | None = None
        self._recovery_source_index: int | None = None
        self._continuity_step_change = 0.0
        self._continuity_velocity_change = 0.0
        self._previous_emitted_error: np.ndarray | None = None
        self._original_source_sequence_index = -1
        self._original_source_start_index = -1

    def _validate_response_config(self) -> None:
        cfg = self.response_config
        values = np.asarray(
            [
                cfg.baseline_seconds,
                cfg.confirmation_seconds,
                cfg.continuity_quantile,
            ],
            dtype=np.float64,
        )
        if (
            not np.all(np.isfinite(values))
            or cfg.baseline_seconds <= 0.0
            or cfg.confirmation_seconds <= 0.0
            or not 0.0 < cfg.continuity_quantile < 1.0
        ):
            raise ValueError("action-conditioned response values are invalid")

    @property
    def source_profile(self) -> BehaviorProfile:
        if self.response_branch is PatientResponseBranch.STABLE:
            return BehaviorProfile.STABLE_ATTENTIVE
        return BehaviorProfile.SUSTAINED_LAPSE

    @property
    def response_triggered(self) -> bool:
        return self._response_triggered

    @property
    def response_failure_reason(self) -> str | None:
        return self._response_failure_reason

    @property
    def source_sequence_index(self) -> int:
        return self._emitted_source_sequence_index

    @property
    def source_start_index(self) -> int:
        return self._emitted_source_start_index

    @property
    def source_sample_index(self) -> int:
        return self._emitted_source_sample_index

    def _record_emitted_source(self) -> None:
        self._emitted_source_sequence_index = int(
            self._source_sequence_index
        )
        self._emitted_source_start_index = int(self._source_start_index)
        self._emitted_source_sample_index = int(self._sequence_index - 1)

    def reset(
        self,
        *,
        attention_level: float,
        engagement_level: float = 1.0,
        trial_progress: float = 0.0,
        behavior_profile: BehaviorProfile | str | None = None,
        allowed_source_indices: Collection[int] | None = None,
        response_window_seconds: float = 4.0,
        required_source_index: int | None = None,
        required_start_index: int | None = None,
    ) -> GazeSample:
        del behavior_profile
        sample = super().reset(
            attention_level=attention_level,
            engagement_level=engagement_level,
            trial_progress=trial_progress,
            behavior_profile=self.source_profile,
            allowed_source_indices=allowed_source_indices,
            response_window_seconds=response_window_seconds,
            required_source_index=required_source_index,
            required_start_index=required_start_index,
        )
        self._record_emitted_source()
        self._original_source_sequence_index = self.source_sequence_index
        self._original_source_start_index = self.source_start_index
        self._feedback_history.clear()
        self._event_baseline_delta_k = None
        self._event_baseline_robot_support_n = None
        self._event_baseline_duration_seconds = 0.0
        self._condition_elapsed_seconds = 0.0
        self._response_eligible = False
        self._response_triggered = False
        self._response_failure_reason = None
        self._response_time_seconds = None
        self._recovery_source_sequence_index = None
        self._recovery_source_index = None
        self._continuity_step_change = 0.0
        self._continuity_velocity_change = 0.0
        self._previous_emitted_error = sample.error_xy_task.copy()
        return sample

    def _select_contiguous_segment(self) -> None:
        """Select a candidate segment with a real pre-event baseline.

        The active V10 generator keeps its original unrestricted sampling. The
        candidate needs a preceding baseline because its response contract is
        explicitly causal and cannot infer feedback that predates the episode.
        """
        minimum_samples = max(
            2,
            int(round(
                self.config.minimum_contiguous_seconds * self.config.update_hz
            )),
        )
        required_samples = minimum_samples + 1
        eligible = [
            (index, values)
            for index, values in enumerate(self._empirical_sequences)
            if len(values) >= required_samples
            and (
                self._allowed_source_indices is None
                or index in self._allowed_source_indices
            )
        ]
        if not eligible:
            raise ValueError(
                "no empirical gaze sequence satisfies minimum_contiguous_seconds"
            )
        baseline_samples = max(
            1,
            int(round(
                self.response_config.baseline_seconds * self.config.update_hz
            )),
        )
        if self._required_source_index is not None:
            sequence_index = self._required_source_index
            start = self._required_start_index
            assert start is not None
            if (
                self._allowed_source_indices is not None
                and sequence_index not in self._allowed_source_indices
            ):
                raise ValueError("required gaze source is outside the allowed source set")
            if not 0 <= sequence_index < len(self._empirical_sequences):
                raise ValueError("required gaze source index is out of range")
            sequence = self._empirical_sequences[sequence_index]
            if start < 0 or start + minimum_samples > len(sequence):
                raise ValueError("required gaze segment is outside the source sequence")
            segment = sequence[start : start + minimum_samples]
            profile = self._segment_profile(segment)
            if profile is not self.source_profile:
                raise ValueError("required gaze segment does not match the patient branch")
            if self.response_branch is not PatientResponseBranch.STABLE:
                onset = self._first_non_normal_index(segment)
                if onset is None or onset < baseline_samples:
                    raise ValueError("required gaze segment lacks the complete pre-event baseline")
            self._sequence = sequence
            self._sequence_index = start
            self._sequence_end = len(sequence)
            self._source_sequence_index = int(sequence_index)
            self._source_start_index = int(start)
            self._segment_behavior_profile = profile
            return
        for _ in range(20_000):
            sequence_index, sequence = eligible[
                int(self.rng.integers(0, len(eligible)))
            ]
            latest_start = len(sequence) - required_samples
            start = int(self.rng.integers(0, latest_start + 1))
            segment = sequence[start : start + minimum_samples]
            profile = self._segment_profile(segment)
            if profile is not self.source_profile:
                continue
            if self.response_branch is not PatientResponseBranch.STABLE:
                onset = self._first_non_normal_index(segment)
                if onset is None or onset < baseline_samples:
                    continue
            self._sequence = sequence
            self._sequence_index = start
            self._sequence_end = len(sequence)
            self._source_sequence_index = int(sequence_index)
            self._source_start_index = start
            self._segment_behavior_profile = profile
            return
        raise RuntimeError(
            "could not draw a measured candidate segment with a complete "
            "pre-event baseline"
        )

    def _first_non_normal_index(self, values: np.ndarray) -> int | None:
        relative = np.linalg.norm(values, axis=1) / self.config.task_radius_units
        graded = self._rolling_non_normal(relative)
        indices = np.flatnonzero(graded)
        return None if len(indices) == 0 else int(indices[0])

    def sample(self, **kwargs: Any) -> GazeSample:
        previous = (
            None
            if self._last_sample is None
            else self._last_sample.error_xy_task.copy()
        )
        sample = super().sample(**kwargs)
        if sample.sample_updated:
            self._record_emitted_source()
            if sample.deviation_event_onset:
                self._capture_event_baseline()
            self._previous_emitted_error = previous
        return sample

    def observe_response(
        self,
        *,
        time_seconds: float,
        dt_seconds: float,
        applied_delta_k: float,
        robot_task_support_n: float,
        tracking_error_m: float,
    ) -> None:
        values = np.asarray(
            [
                time_seconds,
                dt_seconds,
                applied_delta_k,
                robot_task_support_n,
                tracking_error_m,
            ],
            dtype=np.float64,
        )
        if (
            not np.all(np.isfinite(values))
            or time_seconds < 0.0
            or dt_seconds <= 0.0
            or robot_task_support_n < 0.0
            or tracking_error_m < 0.0
        ):
            raise ValueError("response feedback must be finite and physically valid")

        feedback = ResponseFeedback(
            time_seconds=float(time_seconds),
            applied_delta_k=float(applied_delta_k),
            robot_task_support_n=float(robot_task_support_n),
            tracking_error_m=float(tracking_error_m),
        )
        self._feedback_history.append(feedback)
        cutoff = time_seconds - self.response_config.baseline_seconds
        while (
            len(self._feedback_history) > 1
            and self._feedback_history[1].time_seconds <= cutoff + 1e-12
        ):
            self._feedback_history.popleft()

        if (
            self.response_branch is not PatientResponseBranch.CHALLENGE_RESPONSIVE
            or self._response_triggered
            or self._event_baseline_delta_k is None
            or self.attention_state == "normal"
        ):
            self._condition_elapsed_seconds = 0.0
            return

        condition = bool(
            applied_delta_k < self._event_baseline_delta_k
            and robot_task_support_n < self._event_baseline_robot_support_n
        )
        self._condition_elapsed_seconds = (
            self._condition_elapsed_seconds + dt_seconds if condition else 0.0
        )
        if (
            self._condition_elapsed_seconds + 1e-12
            >= self.response_config.confirmation_seconds
        ):
            self._switch_to_measured_recovery_suffix(time_seconds)

    def _capture_event_baseline(self) -> None:
        if self.response_branch is not PatientResponseBranch.CHALLENGE_RESPONSIVE:
            return
        if len(self._feedback_history) < 2:
            self._response_failure_reason = "insufficient_pre_event_baseline"
            return
        duration = (
            self._feedback_history[-1].time_seconds
            - self._feedback_history[0].time_seconds
        )
        self._event_baseline_duration_seconds = float(duration)
        minimum_duration = (
            self.response_config.baseline_seconds
            - 2.0 / self.config.update_hz
        )
        if duration + 1e-12 < minimum_duration:
            self._response_failure_reason = "insufficient_pre_event_baseline"
            return
        self._event_baseline_delta_k = float(
            np.mean([item.applied_delta_k for item in self._feedback_history])
        )
        self._event_baseline_robot_support_n = float(
            np.mean(
                [item.robot_task_support_n for item in self._feedback_history]
            )
        )
        self._response_eligible = True
        self._response_failure_reason = None

    def _switch_to_measured_recovery_suffix(self, time_seconds: float) -> None:
        if self._last_sample is None or self._previous_emitted_error is None:
            self._response_failure_reason = "missing_emitted_gaze_history"
            return
        current = self._last_sample.error_xy_task
        previous_delta = current - self._previous_emitted_error
        best: tuple[float, RecoveryCandidate, float, float] | None = None
        step_denominator = max(self._step_change_limit, np.finfo(float).eps)
        velocity_denominator = max(
            self._velocity_change_limit, np.finfo(float).eps
        )
        for candidate in self._recovery_candidates:
            if (
                self._allowed_source_indices is not None
                and candidate.source_sequence_index
                not in self._allowed_source_indices
            ):
                continue
            sequence = self._empirical_sequences[candidate.source_sequence_index]
            next_value = sequence[candidate.source_index]
            step_change = float(np.linalg.norm(next_value - current))
            velocity_change = float(
                np.linalg.norm((next_value - current) - previous_delta)
            )
            if (
                step_change > self._step_change_limit + 1e-12
                or velocity_change > self._velocity_change_limit + 1e-12
            ):
                continue
            score = (
                step_change / step_denominator
                + velocity_change / velocity_denominator
                + 1.0e-6 * candidate.samples_until_recovery
            )
            if best is None or score < best[0]:
                best = (score, candidate, step_change, velocity_change)
        if best is None:
            self._response_failure_reason = "no_continuous_measured_recovery_suffix"
            return

        _, candidate, step_change, velocity_change = best
        self._sequence = self._empirical_sequences[candidate.source_sequence_index]
        self._sequence_index = candidate.source_index
        self._sequence_end = len(self._sequence)
        self._source_sequence_index = int(candidate.source_sequence_index)
        self._source_start_index = int(candidate.source_index)
        self._response_triggered = True
        self._response_failure_reason = None
        self._response_time_seconds = float(time_seconds)
        self._recovery_source_sequence_index = candidate.source_sequence_index
        self._recovery_source_index = candidate.source_index
        self._continuity_step_change = step_change
        self._continuity_velocity_change = velocity_change
        self._condition_elapsed_seconds = 0.0

    def _build_recovery_candidates(self) -> tuple[RecoveryCandidate, ...]:
        window = self._classification_window_samples
        maximum_wait = max(1, int(round(self._response_window_seconds * self.config.update_hz)))
        candidates: list[RecoveryCandidate] = []
        for sequence_index, sequence in enumerate(self._empirical_sequences):
            relative = np.linalg.norm(sequence, axis=1) / self.config.task_radius_units
            non_normal = self._rolling_non_normal(relative)
            for recovery_index in range(1, len(sequence) - window):
                if non_normal[recovery_index - 1] and not non_normal[recovery_index]:
                    if np.any(non_normal[recovery_index : recovery_index + window]):
                        continue
                    first_anchor = max(1, recovery_index - maximum_wait)
                    for anchor in range(first_anchor, recovery_index):
                        if non_normal[anchor]:
                            candidates.append(
                                RecoveryCandidate(
                                    source_sequence_index=sequence_index,
                                    source_index=anchor,
                                    samples_until_recovery=recovery_index - anchor,
                                )
                            )
        return tuple(candidates)

    def _rolling_non_normal(self, relative: np.ndarray) -> np.ndarray:
        window = self._classification_window_samples
        result = np.zeros(len(relative), dtype=bool)
        for index in range(window - 1, len(relative)):
            result[index] = bool(
                np.median(relative[index - window + 1 : index + 1])
                >= self.config.mild_loss_threshold_relative_error
            )
        return result

    def _empirical_continuity_limits(self) -> tuple[float, float]:
        steps = np.concatenate(
            [np.diff(sequence, axis=0) for sequence in self._empirical_sequences],
            axis=0,
        )
        accelerations = np.concatenate(
            [
                np.diff(sequence, n=2, axis=0)
                for sequence in self._empirical_sequences
                if len(sequence) >= 3
            ],
            axis=0,
        )
        quantile = self.response_config.continuity_quantile
        return (
            float(np.quantile(np.linalg.norm(steps, axis=1), quantile)),
            float(np.quantile(np.linalg.norm(accelerations, axis=1), quantile)),
        )

    def audit_metadata(self) -> dict[str, Any]:
        return {
            "candidate_response_branch": self.response_branch.value,
            "candidate_response_confirmation_seconds": (
                self.response_config.confirmation_seconds
            ),
            "candidate_source_sequence_index": (
                self._original_source_sequence_index
            ),
            "candidate_source_start_index": self._original_source_start_index,
            "candidate_current_source_sequence_index": self.source_sequence_index,
            "candidate_response_eligible": self._response_eligible,
            "candidate_response_triggered": self._response_triggered,
            "candidate_response_failure_reason": self._response_failure_reason,
            "candidate_response_time_seconds": self._response_time_seconds,
            "candidate_event_baseline_duration_seconds": (
                self._event_baseline_duration_seconds
            ),
            "candidate_event_baseline_delta_k": self._event_baseline_delta_k,
            "candidate_event_baseline_robot_support_n": (
                self._event_baseline_robot_support_n
            ),
            "candidate_condition_elapsed_seconds": (
                self._condition_elapsed_seconds
            ),
            "candidate_recovery_source_sequence_index": (
                self._recovery_source_sequence_index
            ),
            "candidate_recovery_source_index": self._recovery_source_index,
            "candidate_continuity_step_change": self._continuity_step_change,
            "candidate_continuity_velocity_change": (
                self._continuity_velocity_change
            ),
            "candidate_continuity_step_limit": self._step_change_limit,
            "candidate_continuity_velocity_limit": self._velocity_change_limit,
            "candidate_recovery_candidate_count": len(self._recovery_candidates),
        }


class ActionConditionedPatientEnv(V10AssistEnv):
    """Default V10 plant with only the candidate gaze response substituted."""

    def __init__(
        self,
        config,
        *,
        response_branch: PatientResponseBranch | str,
        ability: float,
        low_participation_recruitment_fraction: float = 0.50,
        response_config: ActionConditionedResponseConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.candidate_response_branch = PatientResponseBranch(response_branch)
        self.candidate_ability = float(ability)
        self.candidate_low_participation_recruitment_fraction = float(
            low_participation_recruitment_fraction
        )
        self.candidate_response_config = (
            response_config or ActionConditionedResponseConfig()
        )
        super().__init__(config, seed=seed)

    def configure_episode(
        self,
        *,
        response_branch: PatientResponseBranch | str,
        ability: float,
        low_participation_recruitment_fraction: float,
        response_confirmation_seconds: float | None = None,
    ) -> None:
        selected_ability = float(ability)
        low_fraction = float(low_participation_recruitment_fraction)
        if not np.isfinite(selected_ability) or not 0.0 <= selected_ability <= 1.0:
            raise ValueError("candidate episode ability must be inside [0, 1]")
        if not np.isfinite(low_fraction) or not 0.0 <= low_fraction < 1.0:
            raise ValueError(
                "candidate low-participation recruitment must be inside [0, 1)"
            )
        self.candidate_response_branch = PatientResponseBranch(response_branch)
        self.candidate_ability = selected_ability
        self.candidate_low_participation_recruitment_fraction = low_fraction
        if response_confirmation_seconds is not None:
            confirmation = float(response_confirmation_seconds)
            if not np.isfinite(confirmation) or confirmation <= 0.0:
                raise ValueError(
                    "candidate response confirmation must be finite and positive"
                )
            self.candidate_response_config = replace(
                self.candidate_response_config,
                confirmation_seconds=confirmation,
            )

    def _initialize_components(self, seed: int | None) -> None:
        super()._initialize_components(seed)
        gaze_seed = np.random.SeedSequence(seed).spawn(4)[2]
        self.gaze = ActionConditionedGazeGenerator(
            np.random.default_rng(gaze_seed),
            response_branch=self.candidate_response_branch,
            config=self.cfg.gaze,
            response_config=self.candidate_response_config,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ):
        candidate_options = dict(options or {})
        candidate_options["ability"] = self.candidate_ability
        candidate_options["low_participation_recruitment_fraction"] = (
            self.candidate_low_participation_recruitment_fraction
        )
        candidate_options["behavior_profile"] = (
            BehaviorProfile.STABLE_ATTENTIVE.value
            if self.candidate_response_branch is PatientResponseBranch.STABLE
            else BehaviorProfile.SUSTAINED_LAPSE.value
        )
        observation, info = super().reset(seed=seed, options=candidate_options)
        info.update(self.gaze.audit_metadata())
        return observation, info

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = super().step(action)
        tracking_error = float(
            np.linalg.norm(
                np.asarray(info["target_position_m"], dtype=np.float64)
                - np.asarray(info["endpoint_position_m"], dtype=np.float64)
            )
        )
        self.gaze.observe_response(
            time_seconds=float(info["time_seconds"]),
            dt_seconds=self.cfg.outer_dt,
            applied_delta_k=float(np.asarray(info["policy_action"]).reshape(-1)[0]),
            robot_task_support_n=float(info["robot_task_support_n"]),
            tracking_error_m=tracking_error,
        )
        info.update(self.gaze.audit_metadata())
        return observation, reward, terminated, truncated, info
