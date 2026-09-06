from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from v10_candidates.action_conditioned_patient import (
    ActionConditionedGazeGenerator,
    ActionConditionedResponseConfig,
    PatientResponseBranch,
)
from v10_env.gaze_generator import GazeConfig


def _sequences() -> tuple[np.ndarray, ...]:
    sustained = np.vstack(
        [
            np.zeros((30, 2), dtype=np.float64),
            np.tile(np.array([2.0, 0.0]), (221, 1)),
        ]
    )
    recovery = np.vstack(
        [
            np.tile(np.array([2.0, 0.0]), (80, 1)),
            np.zeros((171, 2), dtype=np.float64),
        ]
    )
    stable = np.zeros((251, 2), dtype=np.float64)
    return sustained, recovery, stable


def _config() -> GazeConfig:
    return replace(
        GazeConfig(),
        minimum_contiguous_seconds=10.0,
        classification_window_seconds=0.50,
    )


def _generator(branch: PatientResponseBranch) -> ActionConditionedGazeGenerator:
    return ActionConditionedGazeGenerator(
        np.random.default_rng(17),
        response_branch=branch,
        config=_config(),
        response_config=ActionConditionedResponseConfig(
            baseline_seconds=0.50,
            confirmation_seconds=0.50,
        ),
        empirical_sequences=_sequences(),
    )


def _run_until_onset(
    generator: ActionConditionedGazeGenerator,
    *,
    allowed_source_indices: list[int] | None = None,
) -> None:
    generator.reset(
        attention_level=1.0,
        behavior_profile=generator.source_profile,
        allowed_source_indices=(
            [0] if allowed_source_indices is None else allowed_source_indices
        ),
    )
    for step in range(200):
        sample = generator.sample(
            attention_level=1.0,
            trial_progress=step / 200.0,
            dt_seconds=0.04,
        )
        generator.observe_response(
            time_seconds=(step + 1) * 0.04,
            dt_seconds=0.04,
            applied_delta_k=1.0,
            robot_task_support_n=2.0,
            tracking_error_m=0.02,
        )
        if sample.deviation_event_onset:
            return
    raise AssertionError("synthetic measured lapse did not begin")


def test_challenge_response_uses_measured_suffix_only_after_full_condition() -> None:
    generator = _generator(PatientResponseBranch.CHALLENGE_RESPONSIVE)
    _run_until_onset(generator, allowed_source_indices=[0, 1])
    emitted_source_before_response = generator.source_sequence_index
    emitted_sample_before_response = generator.source_sample_index
    for step in range(12):
        generator.observe_response(
            time_seconds=2.0 + step * 0.04,
            dt_seconds=0.04,
            applied_delta_k=-0.8,
            robot_task_support_n=0.5,
            tracking_error_m=0.02,
        )
    assert not generator.response_triggered
    generator.observe_response(
        time_seconds=2.48,
        dt_seconds=0.04,
        applied_delta_k=-0.8,
        robot_task_support_n=0.5,
        tracking_error_m=0.02,
    )
    assert generator.response_triggered
    metadata = generator.audit_metadata()
    assert metadata["candidate_recovery_source_sequence_index"] == 1
    assert generator.source_sequence_index == emitted_source_before_response
    assert generator.source_sample_index == emitted_sample_before_response
    held = generator.sample(
        attention_level=1.0,
        trial_progress=0.5,
        dt_seconds=0.02,
    )
    assert not held.sample_updated
    assert generator.source_sequence_index == emitted_source_before_response
    assert generator.source_sample_index == emitted_sample_before_response
    updated = generator.sample(
        attention_level=1.0,
        trial_progress=0.5,
        dt_seconds=0.02,
    )
    assert updated.sample_updated
    assert generator.source_sequence_index == 1
    assert generator.source_start_index == metadata["candidate_recovery_source_index"]
    assert generator.source_sample_index == metadata["candidate_recovery_source_index"]
    assert metadata["candidate_continuity_step_change"] <= metadata[
        "candidate_continuity_step_limit"
    ]
    assert metadata["candidate_continuity_velocity_change"] <= metadata[
        "candidate_continuity_velocity_limit"
    ]


def test_challenge_recovery_suffix_respects_allowed_sources() -> None:
    generator = _generator(PatientResponseBranch.CHALLENGE_RESPONSIVE)
    _run_until_onset(generator, allowed_source_indices=[0])
    for step in range(13):
        generator.observe_response(
            time_seconds=2.0 + step * 0.04,
            dt_seconds=0.04,
            applied_delta_k=-0.8,
            robot_task_support_n=0.5,
            tracking_error_m=0.02,
        )
    assert not generator.response_triggered
    assert generator.response_failure_reason == "no_continuous_measured_recovery_suffix"
    assert generator.source_sequence_index == 0


def test_tracking_error_does_not_gate_physical_response() -> None:
    generator = _generator(PatientResponseBranch.CHALLENGE_RESPONSIVE)
    _run_until_onset(generator, allowed_source_indices=[0, 1])
    for step in range(30):
        generator.observe_response(
            time_seconds=2.0 + step * 0.04,
            dt_seconds=0.04,
            applied_delta_k=-0.8,
            robot_task_support_n=0.5,
            tracking_error_m=0.051,
        )
    assert generator.response_triggered


def test_response_config_has_no_historical_tracking_boundary() -> None:
    assert "recoverable_tracking_error_m" not in (
        ActionConditionedResponseConfig.__dataclass_fields__
    )


def test_persistent_branch_never_recovers_from_same_robot_feedback() -> None:
    generator = _generator(PatientResponseBranch.PERSISTENT_LOW)
    _run_until_onset(generator)
    for step in range(100):
        generator.observe_response(
            time_seconds=2.0 + step * 0.04,
            dt_seconds=0.04,
            applied_delta_k=-0.8,
            robot_task_support_n=0.0,
            tracking_error_m=0.0,
        )
    assert not generator.response_triggered
    assert generator.audit_metadata()["candidate_response_time_seconds"] is None


def test_stable_branch_selects_a_measured_stable_segment() -> None:
    generator = _generator(PatientResponseBranch.STABLE)
    generator.reset(
        attention_level=1.0,
        behavior_profile=generator.source_profile,
        allowed_source_indices=[2],
    )
    for step in range(250):
        sample = generator.sample(
            attention_level=1.0,
            trial_progress=step / 250.0,
            dt_seconds=0.04,
        )
        assert sample.attention_state == "normal"
        assert not sample.deviation_event_onset
    assert generator.source_sequence_index == 2
    assert generator.audit_metadata()["candidate_source_sequence_index"] == 2


def test_required_segment_reproduces_exact_source_and_start() -> None:
    generator = _generator(PatientResponseBranch.CHALLENGE_RESPONSIVE)
    generator.reset(
        attention_level=1.0,
        behavior_profile=generator.source_profile,
        allowed_source_indices=[0, 1],
        required_source_index=0,
        required_start_index=0,
    )
    assert generator.source_sequence_index == 0
    assert generator.source_start_index == 0
    metadata = generator.audit_metadata()
    assert metadata["candidate_source_sequence_index"] == 0
    assert metadata["candidate_source_start_index"] == 0


def test_required_segment_rejects_invalid_source_or_start() -> None:
    generator = _generator(PatientResponseBranch.CHALLENGE_RESPONSIVE)
    with pytest.raises(ValueError, match="outside the allowed source set"):
        generator.reset(
            attention_level=1.0,
            allowed_source_indices=[0],
            required_source_index=1,
            required_start_index=0,
        )
    with pytest.raises(ValueError, match="outside the source sequence"):
        generator.reset(
            attention_level=1.0,
            allowed_source_indices=[0],
            required_source_index=0,
            required_start_index=10_000,
        )


def test_required_segment_rejects_wrong_patient_branch() -> None:
    generator = _generator(PatientResponseBranch.STABLE)
    with pytest.raises(ValueError, match="does not match the patient branch"):
        generator.reset(
            attention_level=1.0,
            allowed_source_indices=[0],
            required_source_index=0,
            required_start_index=0,
        )


def test_default_segment_selection_remains_seed_reproducible() -> None:
    first = _generator(PatientResponseBranch.CHALLENGE_RESPONSIVE)
    second = _generator(PatientResponseBranch.CHALLENGE_RESPONSIVE)
    for generator in (first, second):
        generator.reset(
            attention_level=1.0,
            allowed_source_indices=[0, 1],
        )
    assert first.source_sequence_index == second.source_sequence_index
    assert first.source_start_index == second.source_start_index
