"""Measured-data continuous gaze generation and downstream grading.

The active path first emits consecutive two-axis gaze-error samples from a
randomly selected measured trial segment, then classifies its recent radial
error as normal, mild loss, or severe loss.  A contiguous non-normal interval
is reported as one event.  Event labels never determine the samples emitted by
the generator.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Collection

import numpy as np

from .behavior import BehaviorProfile, coerce_behavior_profile


@dataclass(frozen=True)
class GazeConfig:
    mode: str = "measured_contiguous_error_then_grade_25hz_v1"
    task_radius_units: float = 4.0
    update_hz: float = 25.0
    classification_window_seconds: float = 0.50
    mild_loss_threshold_relative_error: float = 0.35
    severe_loss_threshold_relative_error: float = 1.00
    source_trial_count: int = 64
    source_valid_sample_count: int = 409063
    temporal_sequence_asset: str = "assets/gaze_error_sequences_25hz.npz"
    minimum_contiguous_seconds: float = 25.0

    # V9 measured-data continuous-error model in Unity task coordinates.
    natural_sigma_task_xy: tuple[float, float] = (
        0.48371956839305497,
        0.7011995887717813,
    )
    natural_burst_probability_per_sample: float = 0.11442406140931435
    burst_sigma_multiplier_over_base: float = 1.0866284395272938
    fatigue_drift_linear_coeff: float = 1.1686635015145757
    fatigue_noise_ratio: float = 0.2


@dataclass(frozen=True)
class GazeSample:
    error_xy_task: np.ndarray
    radial_error_task: float
    relative_error: float
    burst_occurred: bool
    attention_level: float
    engagement_level: float
    trial_progress: float
    sample_updated: bool = True
    attention_state: str = "normal"
    deviation_event_onset: bool = False
    deviation_event_recovery: bool = False
    event_rate_per_minute: float = 0.0
    event_elapsed_seconds: float = 0.0
    event_remaining_seconds: float = 0.0
    recovery_clock_multiplier: float = 1.0
    assistance_withdrawal_fraction: float = 0.0
    patient_support_replacement_fraction: float = 0.0
    event_onset_baseline_relative_error: float = 0.0
    event_onset_increment_relative_error: float = 0.0


class GazeGenerator:
    def __init__(
        self,
        rng: np.random.Generator,
        config: GazeConfig | None = None,
        empirical_sequences: tuple[np.ndarray, ...] | None = None,
    ) -> None:
        self.rng = rng
        self.config = config or GazeConfig()
        self._validate_config()
        self._attention_state = "normal"
        self._seconds_until_update = 0.0
        self._event_elapsed_seconds = 0.0
        self._last_sample: GazeSample | None = None
        self._classification_history: deque[float] = deque()
        self._forced_relative_error_for_audit: float | None = None
        self._empirical_sequences = self._prepare_empirical_sequences(
            empirical_sequences
        )
        self._sequence: np.ndarray | None = None
        self._sequence_index = 0
        self._sequence_end = 0
        self._source_sequence_index = -1
        self._source_start_index = -1
        self._segment_behavior_profile: BehaviorProfile | None = None
        self._selection_profile: BehaviorProfile | None = None
        self._allowed_source_indices: frozenset[int] | None = None
        self._response_window_seconds = 4.0

    def _validate_config(self) -> None:
        cfg = self.config
        if cfg.mode not in {
            "measured_contiguous_error_then_grade_25hz_v1",
            "continuous_error_then_grade_25hz_v1",
            "legacy_measured_iid_v1",
        }:
            raise ValueError(f"unknown gaze-generator mode: {cfg.mode}")
        values = np.asarray(
            [
                cfg.task_radius_units,
                cfg.update_hz,
                cfg.classification_window_seconds,
                cfg.minimum_contiguous_seconds,
                cfg.mild_loss_threshold_relative_error,
                cfg.severe_loss_threshold_relative_error,
                *cfg.natural_sigma_task_xy,
                cfg.natural_burst_probability_per_sample,
                cfg.burst_sigma_multiplier_over_base,
                cfg.fatigue_drift_linear_coeff,
                cfg.fatigue_noise_ratio,
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("gaze-generator values must be finite")
        if (
            cfg.task_radius_units <= 0.0
            or cfg.update_hz <= 0.0
            or cfg.classification_window_seconds <= 0.0
            or cfg.minimum_contiguous_seconds <= 0.0
            or not 0.0 < cfg.mild_loss_threshold_relative_error
            < cfg.severe_loss_threshold_relative_error
            or np.any(np.asarray(cfg.natural_sigma_task_xy) <= 0.0)
            or not 0.0 <= cfg.natural_burst_probability_per_sample <= 1.0
            or cfg.burst_sigma_multiplier_over_base < 0.0
            or cfg.fatigue_drift_linear_coeff < 0.0
            or cfg.fatigue_noise_ratio < 0.0
        ):
            raise ValueError("gaze-generator scales and thresholds are invalid")

    @property
    def update_period_seconds(self) -> float:
        return 1.0 / self.config.update_hz

    @property
    def attention_state(self) -> str:
        return self._attention_state

    @property
    def source_sequence_index(self) -> int:
        return self._source_sequence_index

    @property
    def source_start_index(self) -> int:
        return self._source_start_index

    @property
    def source_sample_index(self) -> int:
        """Return the measured source index for the currently emitted sample."""

        if self._sequence is None:
            return -1
        return int(self._sequence_index - 1)

    @property
    def segment_behavior_profile(self) -> str | None:
        return (
            None
            if self._segment_behavior_profile is None
            else self._segment_behavior_profile.value
        )

    def force_deviation_event_on_next_update_for_audit(
        self,
        severity: str = "mild",
    ) -> None:
        """Inject one classified sample for deterministic audit code only."""

        if self.config.mode not in {
            "measured_contiguous_error_then_grade_25hz_v1",
            "continuous_error_then_grade_25hz_v1",
        }:
            raise RuntimeError("controlled audits require the graded gaze mode")
        if self._attention_state != "normal":
            raise RuntimeError("a controlled deviation must start from normal")
        if severity == "mild":
            lower = self.config.mild_loss_threshold_relative_error
            upper = self.config.severe_loss_threshold_relative_error
            self._forced_relative_error_for_audit = 0.5 * (lower + upper)
        elif severity == "severe":
            self._forced_relative_error_for_audit = (
                1.2 * self.config.severe_loss_threshold_relative_error
            )
        else:
            raise ValueError("controlled gaze severity must be mild or severe")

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
        response_window = float(response_window_seconds)
        if not np.isfinite(response_window) or response_window <= 0.0:
            raise ValueError("response_window_seconds must be finite and positive")
        self._selection_profile = (
            None
            if behavior_profile is None
            else coerce_behavior_profile(behavior_profile)
        )
        self._allowed_source_indices = (
            None
            if allowed_source_indices is None
            else frozenset(int(index) for index in allowed_source_indices)
        )
        if self._allowed_source_indices is not None and not self._allowed_source_indices:
            raise ValueError("allowed gaze source indices must not be empty")
        if (required_source_index is None) != (required_start_index is None):
            raise ValueError("required gaze source and start indices must be supplied together")
        self._required_source_index = (
            None if required_source_index is None else int(required_source_index)
        )
        self._required_start_index = (
            None if required_start_index is None else int(required_start_index)
        )
        self._response_window_seconds = response_window
        self._attention_state = "normal"
        self._seconds_until_update = self.update_period_seconds
        self._event_elapsed_seconds = 0.0
        self._classification_history.clear()
        self._forced_relative_error_for_audit = None
        self._select_contiguous_segment()
        self._last_sample = self._draw_and_classify(
            attention_level=attention_level,
            engagement_level=engagement_level,
            trial_progress=trial_progress,
            allow_event_transition=False,
        )
        return self._last_sample

    def sample(
        self,
        *,
        attention_level: float,
        engagement_level: float = 1.0,
        trial_progress: float,
        dt_seconds: float | None = None,
        robot_task_support_n: float = 0.0,
        patient_active_task_support_n: float = 0.0,
        tracking_error_m: float = 0.0,
        patient_capacity_limited: bool = False,
    ) -> GazeSample:
        """Draw continuous error first and grade the recent error second."""

        del (
            robot_task_support_n,
            patient_active_task_support_n,
            tracking_error_m,
            patient_capacity_limited,
        )
        if self.config.mode == "legacy_measured_iid_v1":
            return self._draw_legacy_sample(
                attention_level=attention_level,
                engagement_level=engagement_level,
                trial_progress=trial_progress,
            )
        dt = self.update_period_seconds if dt_seconds is None else float(dt_seconds)
        values = np.asarray(
            [attention_level, engagement_level, trial_progress, dt],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or dt <= 0.0:
            raise ValueError("gaze-generator inputs must be finite and valid")
        attention = float(np.clip(attention_level, 0.0, 1.0))
        engagement = float(np.clip(engagement_level, 0.0, 1.0))
        progress = float(np.clip(trial_progress, 0.0, 1.0))
        if self._last_sample is None:
            self.reset(
                attention_level=attention,
                engagement_level=engagement,
                trial_progress=progress,
            )
        self._seconds_until_update -= dt
        if self._seconds_until_update > 1e-12:
            return self._held_sample(
                attention_level=attention,
                engagement_level=engagement,
                trial_progress=progress,
            )
        while self._seconds_until_update <= 1e-12:
            self._seconds_until_update += self.update_period_seconds
        self._last_sample = self._draw_and_classify(
            attention_level=attention,
            engagement_level=engagement,
            trial_progress=progress,
            allow_event_transition=True,
        )
        return self._last_sample

    def _draw_and_classify(
        self,
        *,
        attention_level: float,
        engagement_level: float,
        trial_progress: float,
        allow_event_transition: bool,
    ) -> GazeSample:
        error_xy, burst = self._draw_continuous_error(trial_progress)
        forced = self._forced_relative_error_for_audit
        if forced is not None:
            self._forced_relative_error_for_audit = None
            error_xy = np.asarray(
                [forced * self.config.task_radius_units, 0.0],
                dtype=np.float64,
            )
            burst = True
            # Fill the classification window only in the audit hook so the
            # requested grade is visible at the controlled update.
            self._classification_history.clear()
            self._classification_history.extend(
                [forced] * self._classification_window_samples
            )
        radial = float(np.linalg.norm(error_xy))
        relative_error = radial / self.config.task_radius_units
        self._classification_history.append(relative_error)
        while len(self._classification_history) > self._classification_window_samples:
            self._classification_history.popleft()
        classified_error = float(np.median(self._classification_history))
        next_state = (
            self._classify_relative_error(classified_error)
            if len(self._classification_history)
            >= self._classification_window_samples
            else "normal"
        )
        previous_state = self._attention_state
        onset = bool(
            allow_event_transition
            and previous_state == "normal"
            and next_state != "normal"
        )
        recovery = bool(
            allow_event_transition
            and previous_state != "normal"
            and next_state == "normal"
        )
        self._attention_state = next_state
        if next_state == "normal":
            self._event_elapsed_seconds = 0.0
        elif onset:
            self._event_elapsed_seconds = 0.0
        else:
            self._event_elapsed_seconds += self.update_period_seconds
        return GazeSample(
            error_xy_task=error_xy,
            radial_error_task=radial,
            relative_error=relative_error,
            burst_occurred=burst,
            attention_level=float(attention_level),
            engagement_level=float(engagement_level),
            trial_progress=float(trial_progress),
            sample_updated=True,
            attention_state=next_state,
            deviation_event_onset=onset,
            deviation_event_recovery=recovery,
            event_elapsed_seconds=float(self._event_elapsed_seconds),
        )

    @property
    def _classification_window_samples(self) -> int:
        return max(
            1,
            int(round(
                self.config.classification_window_seconds
                * self.config.update_hz
            )),
        )

    def _classify_relative_error(self, relative_error: float) -> str:
        if relative_error >= self.config.severe_loss_threshold_relative_error:
            return "severe"
        if relative_error >= self.config.mild_loss_threshold_relative_error:
            return "mild"
        return "normal"

    def _draw_continuous_error(
        self,
        trial_progress: float,
    ) -> tuple[np.ndarray, bool]:
        if self.config.mode != "legacy_measured_iid_v1":
            if self._sequence is None or self._sequence_index >= self._sequence_end:
                self._select_contiguous_segment()
            assert self._sequence is not None
            error_xy = self._sequence[self._sequence_index].astype(
                np.float64,
                copy=True,
            )
            self._sequence_index += 1
            return error_xy, False

        return self._draw_legacy_continuous_error(trial_progress)

    def _draw_legacy_continuous_error(
        self,
        trial_progress: float,
    ) -> tuple[np.ndarray, bool]:
        cfg = self.config
        sigma = np.asarray(cfg.natural_sigma_task_xy, dtype=np.float64)
        error_xy = self.rng.normal(0.0, sigma, size=2)
        burst = bool(
            self.rng.random() < cfg.natural_burst_probability_per_sample
        )
        if burst:
            error_xy += self.rng.normal(
                0.0,
                sigma * cfg.burst_sigma_multiplier_over_base,
                size=2,
            )
        progress = float(np.clip(trial_progress, 0.0, 1.0))
        fatigue_sigma = (
            sigma
            * cfg.fatigue_noise_ratio
            * cfg.fatigue_drift_linear_coeff
            * progress
        )
        error_xy += self.rng.normal(0.0, fatigue_sigma, size=2)
        return np.asarray(error_xy, dtype=np.float64), burst

    def _prepare_empirical_sequences(
        self,
        supplied: tuple[np.ndarray, ...] | None,
    ) -> tuple[np.ndarray, ...]:
        if self.config.mode == "legacy_measured_iid_v1":
            return ()
        if supplied is not None:
            sequences = tuple(
                np.asarray(values, dtype=np.float64)
                for values in supplied
            )
        else:
            asset = Path(self.config.temporal_sequence_asset)
            if not asset.is_absolute():
                asset = Path(__file__).resolve().parents[2] / asset
            sequences, sample_hz = _load_sequence_asset(str(asset.resolve()))
            if not np.isclose(sample_hz, self.config.update_hz):
                raise ValueError(
                    "gaze temporal sequence sampling rate does not match update_hz"
                )
        if not sequences:
            raise ValueError("at least one empirical gaze sequence is required")
        for values in sequences:
            if (
                values.ndim != 2
                or values.shape[1] != 2
                or len(values) < 2
                or not np.all(np.isfinite(values))
            ):
                raise ValueError("empirical gaze sequences must be finite Nx2 arrays")
        return sequences

    def _segment_profile(self, values: np.ndarray) -> BehaviorProfile:
        history: deque[float] = deque()
        grades: list[bool] = []
        window_samples = self._classification_window_samples
        for error_xy in values:
            relative_error = float(
                np.linalg.norm(error_xy) / self.config.task_radius_units
            )
            history.append(relative_error)
            while len(history) > window_samples:
                history.popleft()
            non_normal = bool(
                len(history) >= window_samples
                and np.median(history)
                >= self.config.mild_loss_threshold_relative_error
            )
            grades.append(non_normal)

        event_lengths: list[int] = []
        index = 0
        while index < len(grades):
            if not grades[index]:
                index += 1
                continue
            end = index + 1
            while end < len(grades) and grades[end]:
                end += 1
            event_lengths.append(end - index)
            index = end
        if not event_lengths:
            return BehaviorProfile.STABLE_ATTENTIVE
        if len(event_lengths) >= 2:
            return BehaviorProfile.RECURRENT_LAPSE
        duration_seconds = event_lengths[0] / self.config.update_hz
        if duration_seconds <= self._response_window_seconds:
            return BehaviorProfile.TRANSIENT_LAPSE
        return BehaviorProfile.SUSTAINED_LAPSE

    def _select_contiguous_segment(self) -> None:
        if self.config.mode == "legacy_measured_iid_v1":
            return
        minimum_samples = max(
            2,
            int(round(
                self.config.minimum_contiguous_seconds
                * self.config.update_hz
            )),
        )
        eligible = [
            (index, values)
            for index, values in enumerate(self._empirical_sequences)
            if len(values) >= minimum_samples
            and (
                self._allowed_source_indices is None
                or index in self._allowed_source_indices
            )
        ]
        if not eligible:
            raise ValueError(
                "no empirical gaze sequence satisfies minimum_contiguous_seconds"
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
            profile = self._segment_profile(sequence[start : start + minimum_samples])
            if self._selection_profile is not None and profile is not self._selection_profile:
                raise ValueError("required gaze segment does not match the requested profile")
            self._sequence = sequence
            self._sequence_index = start
            self._sequence_end = len(sequence)
            self._source_sequence_index = int(sequence_index)
            self._source_start_index = int(start)
            self._segment_behavior_profile = profile
            return
        selected: tuple[int, np.ndarray, int, BehaviorProfile] | None = None
        maximum_attempts = 20_000
        for _ in range(maximum_attempts):
            sequence_index, sequence = eligible[
                int(self.rng.integers(0, len(eligible)))
            ]
            latest_start = len(sequence) - minimum_samples
            start = int(self.rng.integers(0, latest_start + 1))
            profile = self._segment_profile(
                sequence[start : start + minimum_samples]
            )
            if self._selection_profile is None or profile is self._selection_profile:
                selected = (sequence_index, sequence, start, profile)
                break
        if selected is None:
            requested = self._selection_profile.value
            raise RuntimeError(
                "could not draw a measured gaze segment for behavior profile "
                f"{requested} from the allowed source pool"
            )
        sequence_index, sequence, start, profile = selected
        self._sequence = sequence
        self._sequence_index = start
        self._sequence_end = len(sequence)
        self._source_sequence_index = int(sequence_index)
        self._source_start_index = start
        self._segment_behavior_profile = profile

    def _held_sample(
        self,
        *,
        attention_level: float,
        engagement_level: float,
        trial_progress: float,
    ) -> GazeSample:
        assert self._last_sample is not None
        previous = self._last_sample
        return GazeSample(
            error_xy_task=previous.error_xy_task.copy(),
            radial_error_task=previous.radial_error_task,
            relative_error=previous.relative_error,
            burst_occurred=False,
            attention_level=float(attention_level),
            engagement_level=float(engagement_level),
            trial_progress=float(trial_progress),
            sample_updated=False,
            attention_state=previous.attention_state,
            event_elapsed_seconds=previous.event_elapsed_seconds,
        )

    def _draw_legacy_sample(
        self,
        *,
        attention_level: float,
        engagement_level: float,
        trial_progress: float,
    ) -> GazeSample:
        attention = float(np.clip(attention_level, 0.0, 1.0))
        engagement = float(np.clip(engagement_level, 0.0, 1.0))
        progress = float(np.clip(trial_progress, 0.0, 1.0))
        error_xy, burst = self._draw_legacy_continuous_error(progress)
        radial = float(np.linalg.norm(error_xy))
        return GazeSample(
            error_xy_task=error_xy,
            radial_error_task=radial,
            relative_error=radial / self.config.task_radius_units,
            burst_occurred=burst,
            attention_level=attention,
            engagement_level=engagement,
            trial_progress=progress,
        )


@lru_cache(maxsize=4)
def _load_sequence_asset(
    path: str,
) -> tuple[tuple[np.ndarray, ...], float]:
    with np.load(path, allow_pickle=False) as payload:
        values = np.asarray(payload["error_xy_task"], dtype=np.float64)
        offsets = np.asarray(payload["offsets"], dtype=np.int64)
        sample_hz = float(np.asarray(payload["sample_hz"]).reshape(-1)[0])
    if (
        values.ndim != 2
        or values.shape[1] != 2
        or offsets.ndim != 1
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(values)
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError("gaze temporal sequence asset is malformed")
    sequences = tuple(
        values[start:end]
        for start, end in zip(offsets[:-1], offsets[1:])
    )
    return sequences, sample_hz
