from __future__ import annotations

import math

import pytest

from v10_policy.real_robot_mgs_protocol_0811 import (
    MGS_EVENT_PHASE_STEP_DEGREES,
    MGS_FIRST_EVENT_PHASE_OFFSET_DEGREES,
    MGS_MARKER_COLOR_RGBA,
    MGS_MARKER_DURATION_SECONDS,
    MGS_MARKER_SHAPE,
    MGS_MARKER_SIZE_PIXELS,
    MGS_OPERATOR_START_ACK_SEQUENCE,
    MGS_POST_MARKER_OBSERVATION_SECONDS,
    MGS_POST_M_PHASE_COMPENSATION_SECONDS,
    MGS_MECHANICAL_RAMP_SECONDS,
    MGS_MOTION_PROFILE_ID,
    MGS_SPEED_MODULATION_AMPLITUDE_RATIO,
    MGS_SPEED_MODULATION_PERIOD_SECONDS,
    MGS_SPEED_MODULATION_STARTUP_HALF_CYCLE_SECONDS,
    MGS_SPEED_MINIMUM_ALIGNMENT_SECONDS,
    MGS_TRIAL_DURATION_SECONDS,
    MGS_STARTUP_COUNTDOWN_SECONDS,
    MGS_VISUAL_EVENT_BLOCK_SECONDS,
    MGS_VISUAL_EVENT_ARM_ALIGNMENT_SECONDS,
    MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS,
    MGSProtocolRuntime0811,
    build_mgs_schedule_0811,
    evaluate_visual_trigger_eligibility_0816,
)


EVENT_ORDERS = [
    "GMSGS",
    "GSGMS",
    "GSGSM",
    "GSMSG",
    "MGSGS",
    "SGSGM",
    "SGSMG",
    "SMGSG",
]


@pytest.mark.parametrize("order", EVENT_ORDERS)
def test_every_registered_event_order_is_exactly_180_seconds(order: str) -> None:
    schedule = build_mgs_schedule_0811(event_order=order)
    assert math.isclose(
        sum(item.duration_seconds for item in schedule), MGS_TRIAL_DURATION_SECONDS
    )
    assert schedule[0].phase == "initial_establishment"
    assert schedule[0].duration_seconds == 15.0
    assert schedule[1].phase == "natural_tracking_baseline"
    assert schedule[1].duration_seconds == 15.0 + (
        MGS_SPEED_MINIMUM_ALIGNMENT_SECONDS
        if order[0] == "M"
        else MGS_VISUAL_EVENT_ARM_ALIGNMENT_SECONDS
    )
    assert schedule[-1].duration_seconds > 0.0
    assert [item.event_code for item in schedule if item.phase.startswith("event_M")] == ["M"]
    assert len([item for item in schedule if item.phase.startswith("event_G_")]) == 4
    assert len([item for item in schedule if item.phase.startswith("event_S_")]) == 4
    assert sum(item.duration_seconds for item in schedule if item.event_code == "M" and item.phase.startswith("event_")) == 6.0
    assert sum(item.duration_seconds for item in schedule if item.event_code == "G" and item.phase.startswith("event_")) == 12.0
    assert sum(item.duration_seconds for item in schedule if item.event_code == "S" and item.phase.startswith("event_")) == 12.0
    assert all(item.instruction == "" for item in schedule)


def test_variable_speed_profile_preserves_registered_event_phase_spacing() -> None:
    # Every normal and post-M event interval contains a whole number of
    # modulation periods, so the zero-mean cosine cannot shift event phase.
    assert math.isclose(28.0 % MGS_SPEED_MODULATION_PERIOD_SECONDS, 0.0)
    assert math.isclose(35.0 % MGS_SPEED_MODULATION_PERIOD_SECONDS, 0.0)
    assert math.isclose(
        (
            30.0
            + MGS_SPEED_MINIMUM_ALIGNMENT_SECONDS
            - MGS_SPEED_MODULATION_STARTUP_HALF_CYCLE_SECONDS
        )
        % MGS_SPEED_MODULATION_PERIOD_SECONDS,
        MGS_SPEED_MODULATION_PERIOD_SECONDS * 0.5,
    )

    normal_mean_degrees_s = 360.0 * 0.10
    normal_amplitude_degrees_s = (
        normal_mean_degrees_s * MGS_SPEED_MODULATION_AMPLITUDE_RATIO
    )
    assert math.isclose(normal_mean_degrees_s - normal_amplitude_degrees_s, 9.6)
    assert math.isclose(normal_mean_degrees_s + normal_amplitude_degrees_s, 62.4)

    # A one-second cosine ramp at each end and four-second plateau have five
    # equivalent full-height seconds. Scaling the peak to 21.6 deg/s retains
    # the original 108-degree extra M advance over six seconds.
    duration = 6.0
    equivalent_full_height_seconds = duration - MGS_MECHANICAL_RAMP_SECONDS
    average_increase_degrees_s = 360.0 * (0.15 - 0.10)
    peak_increase_degrees_s = (
        average_increase_degrees_s
        * duration
        / equivalent_full_height_seconds
    )
    assert math.isclose(peak_increase_degrees_s, 21.6)
    assert math.isclose(
        peak_increase_degrees_s * equivalent_full_height_seconds,
        108.0,
    )
    assert MGS_MOTION_PROFILE_ID == "legacy_cosine_mean_aligned_phase_balanced"


@pytest.mark.parametrize("order", EVENT_ORDERS)
def test_event_onsets_are_phase_balanced_and_m_is_compensated(order: str) -> None:
    schedule = build_mgs_schedule_0811(event_order=order)
    event_starts = [
        item
        for item in schedule
        if item.phase.startswith("event_")
        and (item.event_code == "M" or item.marker_visible)
    ]
    assert [item.event_code for item in event_starts] == list(order)
    assert [item.planned_event_phase_offset_degrees for item in event_starts] == [
        (
            MGS_FIRST_EVENT_PHASE_OFFSET_DEGREES
            + index * MGS_EVENT_PHASE_STEP_DEGREES
        )
        % 360.0
        for index in range(5)
    ]

    free_after_m = [
        item for item in schedule if item.phase.startswith("free_response_after_M")
    ]
    if order[-1] == "M":
        assert free_after_m == []
    else:
        assert len(free_after_m) == 1
        assert free_after_m[0].duration_seconds == 29.0
        assert (
            free_after_m[0].phase_compensation_seconds
            == MGS_POST_M_PHASE_COMPENSATION_SECONDS
        )

    # Unity moves clockwise. A normal 28 s block advances -1008 deg and the
    # compensated M block advances -1368 deg; both equal +72 deg modulo 360.
    normal_step = (-(6.0 + 22.0) * 360.0 * 0.10) % 360.0
    m_step = (-(6.0 * 0.15 + 29.0 * 0.10) * 360.0) % 360.0
    assert math.isclose(normal_step, MGS_EVENT_PHASE_STEP_DEGREES)
    assert math.isclose(m_step, MGS_EVENT_PHASE_STEP_DEGREES)


def test_g_and_s_markers_use_the_approved_acceleration_window() -> None:
    schedule = build_mgs_schedule_0811(event_order="GMSGS", marker_direction="left")
    marker_phases = [item for item in schedule if item.marker_visible]
    assert [(item.event_code, item.marker_mode, item.duration_seconds) for item in marker_phases] == [
        ("G", "peripheral", 2.5),
        ("S", "concentric", 2.5),
        ("G", "peripheral", 2.5),
        ("S", "concentric", 2.5),
    ]
    assert [item.marker_direction for item in marker_phases if item.event_code == "G"] == [
        "left",
        "left",
    ]
    assert [item.instruction for item in marker_phases] == ["", "", "", ""]
    assert all(item.target_frequency_hz == 0.10 for item in schedule if item.event_code != "M")
    assert all(item.target_frequency_hz == 0.15 for item in schedule if item.phase.startswith("event_M"))
    assert all(
        item.visual_trigger_mode == "speed_minimum_window"
        and item.visual_trigger_window_half_width_seconds
        == MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
        and item.visual_trigger_force_at_deadline
        for item in marker_phases
    )

    manifest = MGSProtocolRuntime0811(
        event_order="GMSGS", start_quadrant=0, marker_direction="left"
    ).manifest()
    assert manifest["visual_marker_contract"] == {
        "shape": MGS_MARKER_SHAPE,
        "color_rgba": MGS_MARKER_COLOR_RGBA,
        "size_pixels": MGS_MARKER_SIZE_PIXELS,
        "duration_seconds": MGS_MARKER_DURATION_SECONDS,
        "post_marker_observation_seconds": MGS_POST_MARKER_OBSERVATION_SECONDS,
        "event_block_seconds": MGS_VISUAL_EVENT_BLOCK_SECONDS,
        "G_position": "fixed_peripheral_viewport",
        "S_position": "moving_target_concentric",
    }
    assert manifest["in_trial_instruction_text_enabled"] is False
    assert MGS_POST_MARKER_OBSERVATION_SECONDS == 3.5
    assert MGS_VISUAL_EVENT_BLOCK_SECONDS == 6.0


def test_visual_trigger_eligibility_requires_qualified_maintenance_and_headroom() -> None:
    eligible = evaluate_visual_trigger_eligibility_0816(
        recent_tracking_errors_m=[0.010, 0.012, 0.009],
        recent_window_duration_s=0.50,
        condition="A",
        outer_mode="therapy",
        selection_branch="qualified_continuous_actor",
        reduction_hold_status="inactive",
        requested_delta_k=-0.2,
        current_k_n_per_m=420.0,
    )
    assert eligible["eligible"] is True

    held = evaluate_visual_trigger_eligibility_0816(
        recent_tracking_errors_m=[0.010, 0.012, 0.009],
        recent_window_duration_s=0.50,
        condition="A",
        outer_mode="therapy",
        selection_branch="therapy_reduction_hold",
        reduction_hold_status="holding_reduction",
        requested_delta_k=-0.2,
        current_k_n_per_m=420.0,
    )
    assert held["eligible"] is False
    assert held["no_reduction_hold"] is False


def test_every_approved_visual_onset_keeps_gaze_response_in_acceleration() -> None:
    acceleration_duration = MGS_SPEED_MODULATION_PERIOD_SECONDS * 0.5
    arrival_offsets = [
        onset_offset + processor_delay
        for onset_offset in (
            -MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS,
            MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS,
        )
        for processor_delay in (0.81, 0.88)
    ]
    assert min(arrival_offsets) == pytest.approx(0.46)
    assert max(arrival_offsets) == pytest.approx(1.23)
    assert all(0.0 < offset < acceleration_duration for offset in arrival_offsets)

    worst_marker_overlap = (
        acceleration_duration - MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
    )
    assert worst_marker_overlap == pytest.approx(1.40)
    assert worst_marker_overlap > MGS_MARKER_DURATION_SECONDS * 0.5


def test_visual_trigger_ack_records_actual_offset_and_compensates_next_phase() -> None:
    runtime = MGSProtocolRuntime0811(event_order="GMSGS", start_quadrant=0)
    runtime.update(now_s=0.0, acknowledged_sequences=[])
    runtime.update(now_s=0.1, acknowledged_sequences=[0])
    runtime.update(now_s=15.1, acknowledged_sequences=[0])
    runtime.update(now_s=15.2, acknowledged_sequences=[0, 1])
    armed = runtime.update(now_s=31.6, acknowledged_sequences=[0, 1])
    assert armed.cue_payload["visual_trigger_mode"] == "speed_minimum_window"

    started = runtime.update(
        now_s=31.8,
        acknowledged_sequences=[0, 1, 2],
        acknowledgement_details={
            2: {
                "visual_trigger_type": "eligible_trigger",
                "actual_speed_phase_from_minimum_s": 0.2,
            }
        },
    )
    assert started.events[0]["visual_trigger_type"] == "eligible_trigger"
    runtime.update(now_s=34.3, acknowledged_sequences=[0, 1, 2])
    runtime.update(now_s=34.4, acknowledged_sequences=[0, 1, 2, 3])
    runtime.update(now_s=34.5, acknowledged_sequences=[0, 1, 2, 3])
    free_response = runtime.update(
        now_s=38.0,
        acknowledged_sequences=[0, 1, 2, 3],
    )
    assert free_response.cue_payload["phase"] == "free_response_after_G_1"
    assert math.isclose(free_response.cue_payload["duration_seconds"], 21.8)


def test_startup_cue_carries_the_visible_ten_second_countdown() -> None:
    runtime = MGSProtocolRuntime0811(event_order="GMSGS", start_quadrant=0)
    cue = runtime.startup_cue()
    assert cue["phase"] == "startup_hold"
    assert cue["duration_seconds"] == MGS_STARTUP_COUNTDOWN_SECONDS == 10.0
    assert cue["instruction"] == ""
    assert MGS_OPERATOR_START_ACK_SEQUENCE == -999


def test_runtime_waits_for_ack_before_counting_phase_time() -> None:
    runtime = MGSProtocolRuntime0811(event_order="GMSGS", start_quadrant="+y")
    first = runtime.update(now_s=0.0, acknowledged_sequences=[])
    assert first.cue_payload is not None
    waiting = runtime.update(now_s=10.0, acknowledged_sequences=[])
    assert waiting.terminate is False
    started = runtime.update(now_s=10.1, acknowledged_sequences=[0])
    assert any(event["event_type"] == "mgs_phase_started" for event in started.events)
    still_running = runtime.update(now_s=25.0, acknowledged_sequences=[0])
    assert still_running.cue_payload is None
    next_phase = runtime.update(now_s=25.1, acknowledged_sequences=[0])
    assert next_phase.cue_payload is not None
    assert next_phase.cue_payload["phase"] == "natural_tracking_baseline"


def test_missing_unity_ack_stops_at_30_seconds() -> None:
    runtime = MGSProtocolRuntime0811(event_order="GSGSM", start_quadrant=0)
    runtime.update(now_s=0.0, acknowledged_sequences=[])
    before = runtime.update(now_s=29.999, acknowledged_sequences=[])
    assert before.terminate is False
    stopped = runtime.update(now_s=30.0, acknowledged_sequences=[])
    assert stopped.terminate is True
    assert stopped.termination_reason == "mgs_unity_ack_timeout_30s"


def test_invalid_event_order_or_quadrant_is_rejected() -> None:
    with pytest.raises(ValueError):
        MGSProtocolRuntime0811(event_order="MMG", start_quadrant=0)
    with pytest.raises(ValueError):
        MGSProtocolRuntime0811(event_order="GMSGS", start_quadrant=4)
