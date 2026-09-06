from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable, Mapping, Sequence


MGS_PROTOCOL_ID = (
    "v10_real_robot_gs2m_gaze2p5s_acceleration_window_variable_speed_180s_0816"
)
MGS_CUE_TOPIC = "v10_experiment_cue_0811"
MGS_ACK_TOPIC = "V10ExperimentCueAck0811"
MGS_OPERATOR_START_ACK_SEQUENCE = -999
MGS_NORMAL_FREQUENCY_HZ = 0.10
MGS_MECHANICAL_FREQUENCY_HZ = 0.15
MGS_CUE_ACK_TIMEOUT_SECONDS = 30.0
MGS_CUE_RESEND_SECONDS = 0.10
MGS_TRIAL_DURATION_SECONDS = 180.0
MGS_STARTUP_COUNTDOWN_SECONDS = 10.0
MGS_NORMAL_EVENT_INTERVAL_SECONDS = 28.0
MGS_POST_EVENT_FREE_RESPONSE_SECONDS = 22.0
MGS_POST_M_PHASE_COMPENSATION_SECONDS = 7.0
MGS_EVENT_PHASE_STEP_DEGREES = 72.0
MGS_SPEED_MINIMUM_ALIGNMENT_SECONDS = 1.75
MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS = 0.35
MGS_VISUAL_EVENT_ARM_ALIGNMENT_SECONDS = (
    MGS_SPEED_MINIMUM_ALIGNMENT_SECONDS
    - MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
)
MGS_FIRST_EVENT_PHASE_OFFSET_DEGREES = 297.0
MGS_VISUAL_EVENT_BLOCK_SECONDS = 6.0
MGS_MARKER_DURATION_SECONDS = 2.5
MGS_POST_MARKER_OBSERVATION_SECONDS = (
    MGS_VISUAL_EVENT_BLOCK_SECONDS - MGS_MARKER_DURATION_SECONDS
)
MGS_MARKER_SIZE_PIXELS = 120
MGS_MARKER_COLOR_RGBA = "#FF5814FF"
MGS_MARKER_SHAPE = "square_outline"
MGS_MOTION_PROFILE_ID = "legacy_cosine_mean_aligned_phase_balanced"
MGS_SPEED_MODULATION_PERIOD_SECONDS = 3.5
MGS_SPEED_MODULATION_AMPLITUDE_RATIO = 22.0 / 30.0
MGS_SPEED_MODULATION_STARTUP_HALF_CYCLE_SECONDS = 2.0
MGS_MECHANICAL_RAMP_SECONDS = 1.0


@dataclass(frozen=True)
class MGSProtocolPhase0811:
    sequence: int
    phase: str
    duration_seconds: float
    target_frequency_hz: float
    event_code: str | None = None
    event_position: int | None = None
    marker_mode: str = "none"
    marker_visible: bool = False
    marker_direction: str = "auto"
    instruction: str = ""
    planned_event_phase_offset_degrees: float | None = None
    phase_compensation_seconds: float = 0.0
    next_event_code: str | None = None
    visual_trigger_mode: str = "immediate"
    visual_trigger_window_half_width_seconds: float = 0.0
    visual_trigger_force_at_deadline: bool = False


@dataclass(frozen=True)
class MGSProtocolUpdate0811:
    cue_payload: dict[str, Any] | None = None
    events: tuple[dict[str, Any], ...] = ()
    terminate: bool = False
    termination_reason: str | None = None


def evaluate_visual_trigger_eligibility_0816(
    *,
    recent_tracking_errors_m: Sequence[float],
    recent_window_duration_s: float,
    condition: str,
    outer_mode: str | None,
    selection_branch: str | None,
    reduction_hold_status: str | None,
    requested_delta_k: float | None,
    current_k_n_per_m: float,
    tracking_tolerance_m: float = 0.020,
    lower_residual: float = -0.8,
    lower_stiffness_n_per_m: float = 300.0,
) -> dict[str, Any]:
    errors = [float(value) for value in recent_tracking_errors_m]
    coverage = float(recent_window_duration_s)
    recent_task_qualified = bool(
        len(errors) >= 2
        and coverage >= 0.45
        and max(errors) <= float(tracking_tolerance_m)
    )
    selected_condition = str(condition).upper()
    branch = str(selection_branch or "")
    mode = str(outer_mode or "")

    if selected_condition in {"A", "B"}:
        qualified_continuous_maintenance = bool(
            mode == "therapy"
            and branch.startswith("qualified_continuous_actor")
        )
        no_tracking_override = "tracking_override" not in branch
        no_reduction_hold = reduction_hold_status == "inactive"
        residual_headroom = bool(
            requested_delta_k is not None
            and float(requested_delta_k) > float(lower_residual) + 1e-9
        )
    else:
        qualified_continuous_maintenance = recent_task_qualified
        no_tracking_override = True
        no_reduction_hold = True
        residual_headroom = bool(
            float(current_k_n_per_m) > float(lower_stiffness_n_per_m) + 1e-9
        )

    eligible = bool(
        recent_task_qualified
        and qualified_continuous_maintenance
        and no_tracking_override
        and no_reduction_hold
        and residual_headroom
    )
    return {
        "eligible": eligible,
        "recent_task_qualified": recent_task_qualified,
        "recent_window_duration_s": coverage,
        "recent_tracking_sample_count": len(errors),
        "recent_tracking_max_error_m": max(errors) if errors else None,
        "qualified_continuous_maintenance": qualified_continuous_maintenance,
        "no_tracking_override": no_tracking_override,
        "no_reduction_hold": no_reduction_hold,
        "residual_headroom": residual_headroom,
        "condition": selected_condition,
        "outer_mode": outer_mode,
        "selection_branch": selection_branch,
        "reduction_hold_status": reduction_hold_status,
        "requested_delta_k": requested_delta_k,
        "current_k_n_per_m": float(current_k_n_per_m),
    }


def parse_start_quadrant_0811(value: str | int) -> int:
    aliases = {
        "0": 0,
        "+x": 0,
        "1": 1,
        "+y": 1,
        "2": 2,
        "-x": 2,
        "3": 3,
        "-y": 3,
    }
    key = str(value).strip().lower()
    if key not in aliases:
        raise ValueError("start_quadrant must be one of 0,1,2,3,+x,+y,-x,-y")
    return aliases[key]


def validate_event_order_0811(value: str) -> str:
    order = "".join(str(value).upper().split())
    if len(order) != 5 or order.count("M") != 1 or order.count("G") != 2 or order.count("S") != 2:
        raise ValueError("event_order must contain exactly one M, two G and two S events")
    return order


def _event_phases(
    *,
    event_code: str,
    event_position: int,
    sequence_start: int,
    marker_direction: str,
    planned_phase_offset_degrees: float,
) -> list[MGSProtocolPhase0811]:
    if event_code == "M":
        return [
            MGSProtocolPhase0811(
                sequence=sequence_start,
                phase="event_M_mechanical_demand",
                duration_seconds=6.0,
                target_frequency_hz=MGS_MECHANICAL_FREQUENCY_HZ,
                event_code="M",
                event_position=event_position,
                planned_event_phase_offset_degrees=planned_phase_offset_degrees,
            )
        ]
    if event_code == "G":
        return [
            MGSProtocolPhase0811(
                sequence=sequence_start,
                phase="event_G_peripheral_marker",
                duration_seconds=MGS_MARKER_DURATION_SECONDS,
                target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
                event_code="G",
                event_position=event_position,
                marker_mode="peripheral",
                marker_visible=True,
                marker_direction=marker_direction,
                planned_event_phase_offset_degrees=planned_phase_offset_degrees,
                visual_trigger_mode="speed_minimum_window",
                visual_trigger_window_half_width_seconds=(
                    MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
                ),
                visual_trigger_force_at_deadline=True,
            ),
            MGSProtocolPhase0811(
                sequence=sequence_start + 1,
                phase="event_G_free_return_observation",
                duration_seconds=MGS_POST_MARKER_OBSERVATION_SECONDS,
                target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
                event_code="G",
                event_position=event_position,
                planned_event_phase_offset_degrees=planned_phase_offset_degrees,
            ),
        ]
    if event_code == "S":
        return [
            MGSProtocolPhase0811(
                sequence=sequence_start,
                phase="event_S_concentric_sham_marker",
                duration_seconds=MGS_MARKER_DURATION_SECONDS,
                target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
                event_code="S",
                event_position=event_position,
                marker_mode="concentric",
                marker_visible=True,
                planned_event_phase_offset_degrees=planned_phase_offset_degrees,
                visual_trigger_mode="speed_minimum_window",
                visual_trigger_window_half_width_seconds=(
                    MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
                ),
                visual_trigger_force_at_deadline=True,
            ),
            MGSProtocolPhase0811(
                sequence=sequence_start + 1,
                phase="event_S_post_marker_observation",
                duration_seconds=MGS_POST_MARKER_OBSERVATION_SECONDS,
                target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
                event_code="S",
                event_position=event_position,
                planned_event_phase_offset_degrees=planned_phase_offset_degrees,
            ),
        ]
    raise ValueError(f"unsupported event code: {event_code}")


def build_mgs_schedule_0811(
    *, event_order: str, marker_direction: str = "auto"
) -> list[MGSProtocolPhase0811]:
    order = validate_event_order_0811(event_order)
    marker_direction = str(marker_direction).strip().lower()
    if marker_direction not in {"auto", "up", "down", "left", "right"}:
        raise ValueError("marker_direction must be auto, up, down, left or right")

    first_event_alignment = (
        MGS_SPEED_MINIMUM_ALIGNMENT_SECONDS
        if order[0] == "M"
        else MGS_VISUAL_EVENT_ARM_ALIGNMENT_SECONDS
    )
    phases: list[MGSProtocolPhase0811] = [
        MGSProtocolPhase0811(
            sequence=0,
            phase="initial_establishment",
            duration_seconds=15.0,
            target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
        ),
        MGSProtocolPhase0811(
            sequence=1,
            phase="natural_tracking_baseline",
            duration_seconds=15.0 + first_event_alignment,
            target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
        ),
    ]
    sequence = 2
    for event_position, event_code in enumerate(order, start=1):
        event_items = _event_phases(
            event_code=event_code,
            event_position=event_position,
            sequence_start=sequence,
            marker_direction=marker_direction,
            planned_phase_offset_degrees=(
                MGS_FIRST_EVENT_PHASE_OFFSET_DEGREES
                + (event_position - 1) * MGS_EVENT_PHASE_STEP_DEGREES
            )
            % 360.0,
        )
        phases.extend(event_items)
        sequence += len(event_items)
        if event_position < len(order):
            compensation = (
                MGS_POST_M_PHASE_COMPENSATION_SECONDS if event_code == "M" else 0.0
            )
            phases.append(
                MGSProtocolPhase0811(
                    sequence=sequence,
                    phase=f"free_response_after_{event_code}_{event_position}",
                    duration_seconds=MGS_POST_EVENT_FREE_RESPONSE_SECONDS + compensation,
                    target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
                    event_code=event_code,
                    event_position=event_position,
                    phase_compensation_seconds=compensation,
                    next_event_code=order[event_position],
                )
            )
            sequence += 1
    elapsed_before_final = sum(phase.duration_seconds for phase in phases)
    final_duration = MGS_TRIAL_DURATION_SECONDS - elapsed_before_final
    if final_duration <= 0.0:
        raise RuntimeError("M/G/S schedule leaves no final natural-tracking interval")
    phases.append(
        MGSProtocolPhase0811(
            sequence=sequence,
            phase="final_natural_tracking",
            duration_seconds=final_duration,
            target_frequency_hz=MGS_NORMAL_FREQUENCY_HZ,
        )
    )
    total = sum(phase.duration_seconds for phase in phases)
    if not math.isclose(total, MGS_TRIAL_DURATION_SECONDS, rel_tol=0.0, abs_tol=1e-9):
        raise RuntimeError(
            f"M/G/S schedule must total {MGS_TRIAL_DURATION_SECONDS:g} s, got {total}"
        )
    return phases


class MGSProtocolRuntime0811:
    def __init__(
        self,
        *,
        event_order: str,
        start_quadrant: str | int,
        marker_direction: str = "auto",
        ack_timeout_seconds: float = MGS_CUE_ACK_TIMEOUT_SECONDS,
        resend_seconds: float = MGS_CUE_RESEND_SECONDS,
    ) -> None:
        self.event_order = validate_event_order_0811(event_order)
        self.start_quadrant = parse_start_quadrant_0811(start_quadrant)
        self.marker_direction = marker_direction
        self.schedule = build_mgs_schedule_0811(
            event_order=self.event_order,
            marker_direction=marker_direction,
        )
        self.ack_timeout_seconds = float(ack_timeout_seconds)
        self.resend_seconds = float(resend_seconds)
        if self.ack_timeout_seconds <= 0.0 or self.resend_seconds <= 0.0:
            raise ValueError("ack timeout and resend interval must be positive")
        self.current_index: int | None = None
        self.cue_first_sent_s: float | None = None
        self.cue_last_sent_s: float | None = None
        self.phase_started_s: float | None = None
        self.current_phase_duration_s: float | None = None
        self.trial_started_s: float | None = None
        self.latest_visual_trigger_eligibility: dict[str, Any] = {
            "eligible": False,
            "reason": "no_runtime_state_yet",
        }
        self.last_visual_trigger_offset_s: float | None = None
        self.last_visual_trigger_type: str | None = None
        self.terminated = False
        self.termination_reason: str | None = None

    def startup_cue(self) -> dict[str, Any]:
        return {
            "protocol_id": MGS_PROTOCOL_ID,
            "sequence": -1000,
            "phase": "startup_hold",
            "duration_seconds": MGS_STARTUP_COUNTDOWN_SECONDS,
            "target_frequency_hz": MGS_NORMAL_FREQUENCY_HZ,
            "event_code": None,
            "event_position": None,
            "marker_mode": "none",
            "marker_visible": False,
            "marker_direction": self.marker_direction,
            "start_quadrant": self.start_quadrant,
            "instruction": "",
        }

    def _effective_duration(self, phase: MGSProtocolPhase0811, now_s: float) -> float:
        duration = float(phase.duration_seconds)
        if phase.phase.startswith("free_response_after_"):
            if phase.event_code in {"G", "S"}:
                offset = float(self.last_visual_trigger_offset_s or 0.0)
                duration -= offset
                if phase.next_event_code in {"G", "S"}:
                    duration -= MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
            elif phase.event_code == "M" and phase.next_event_code in {"G", "S"}:
                duration -= MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
        if phase.phase == "final_natural_tracking" and self.trial_started_s is not None:
            duration = max(
                0.0,
                MGS_TRIAL_DURATION_SECONDS - (float(now_s) - self.trial_started_s),
            )
        if duration <= 0.0:
            raise RuntimeError(f"non-positive effective duration for {phase.phase}: {duration}")
        return duration

    def _cue(self, phase: MGSProtocolPhase0811) -> dict[str, Any]:
        payload = asdict(phase)
        if self.current_phase_duration_s is not None:
            payload["duration_seconds"] = self.current_phase_duration_s
        if phase.visual_trigger_mode == "speed_minimum_window":
            payload["trigger_eligible"] = bool(
                self.latest_visual_trigger_eligibility.get("eligible", False)
            )
            payload["trigger_eligibility"] = dict(
                self.latest_visual_trigger_eligibility
            )
        payload.update(
            {
                "protocol_id": MGS_PROTOCOL_ID,
                "event_order": self.event_order,
                "start_quadrant": self.start_quadrant,
            }
        )
        return payload

    def _command_current(self, now_s: float) -> MGSProtocolUpdate0811:
        assert self.current_index is not None
        phase = self.schedule[self.current_index]
        self.cue_first_sent_s = float(now_s)
        self.cue_last_sent_s = float(now_s)
        self.phase_started_s = None
        self.current_phase_duration_s = self._effective_duration(phase, now_s)
        payload = self._cue(phase)
        return MGSProtocolUpdate0811(
            cue_payload=payload,
            events=(
                {
                    "event_type": "mgs_phase_cue_sent",
                    "event_monotonic_time_s": float(now_s),
                    **payload,
                },
            ),
        )

    def update(
        self,
        *,
        now_s: float,
        acknowledged_sequences: Iterable[int],
        acknowledgement_details: Mapping[int, Mapping[str, Any]] | None = None,
        visual_trigger_eligibility: Mapping[str, Any] | None = None,
    ) -> MGSProtocolUpdate0811:
        now_s = float(now_s)
        acknowledgements = set(int(value) for value in acknowledged_sequences)
        details = acknowledgement_details or {}
        if visual_trigger_eligibility is not None:
            self.latest_visual_trigger_eligibility = dict(visual_trigger_eligibility)
        if self.terminated:
            return MGSProtocolUpdate0811(
                terminate=True,
                termination_reason=self.termination_reason,
            )
        if self.current_index is None:
            self.current_index = 0
            return self._command_current(now_s)

        phase = self.schedule[self.current_index]
        if self.phase_started_s is None:
            assert self.cue_first_sent_s is not None and self.cue_last_sent_s is not None
            if phase.sequence in acknowledgements:
                self.phase_started_s = now_s
                detail = dict(details.get(phase.sequence, {}))
                if phase.sequence == 0 and self.trial_started_s is None:
                    self.trial_started_s = now_s
                if phase.visual_trigger_mode == "speed_minimum_window":
                    offset = detail.get("actual_speed_phase_from_minimum_s")
                    self.last_visual_trigger_offset_s = (
                        float(offset) if offset is not None else 0.0
                    )
                    self.last_visual_trigger_type = str(
                        detail.get("visual_trigger_type", "unknown")
                    )
                return MGSProtocolUpdate0811(
                    events=(
                        {
                            "event_type": "mgs_phase_started",
                            "event_monotonic_time_s": now_s,
                            **self._cue(phase),
                            "visual_trigger_type": self.last_visual_trigger_type,
                            "actual_speed_phase_from_minimum_s": (
                                self.last_visual_trigger_offset_s
                            ),
                            "unity_ack_detail": detail,
                        },
                    )
                )
            if now_s - self.cue_first_sent_s >= self.ack_timeout_seconds:
                self.terminated = True
                self.termination_reason = "mgs_unity_ack_timeout_30s"
                return MGSProtocolUpdate0811(
                    events=(
                        {
                            "event_type": "mgs_protocol_stopped",
                            "event_monotonic_time_s": now_s,
                            "reason": self.termination_reason,
                            "sequence": phase.sequence,
                            "phase": phase.phase,
                        },
                    ),
                    terminate=True,
                    termination_reason=self.termination_reason,
                )
            if now_s - self.cue_last_sent_s >= self.resend_seconds:
                self.cue_last_sent_s = now_s
                return MGSProtocolUpdate0811(cue_payload=self._cue(phase))
            return MGSProtocolUpdate0811()

        assert self.current_phase_duration_s is not None
        if now_s - self.phase_started_s < self.current_phase_duration_s:
            return MGSProtocolUpdate0811()

        completed_event = {
            "event_type": "mgs_phase_completed",
            "event_monotonic_time_s": now_s,
            **self._cue(phase),
            "actual_duration_seconds": now_s - self.phase_started_s,
        }
        next_index = self.current_index + 1
        if next_index >= len(self.schedule):
            self.terminated = True
            self.termination_reason = "mgs_trial_complete"
            return MGSProtocolUpdate0811(
                cue_payload={
                    "protocol_id": MGS_PROTOCOL_ID,
                    "sequence": 1000,
                    "phase": "finish",
                    "duration_seconds": 0.0,
                    "target_frequency_hz": MGS_NORMAL_FREQUENCY_HZ,
                    "event_code": None,
                    "event_position": None,
                    "marker_mode": "none",
                    "marker_visible": False,
                    "marker_direction": self.marker_direction,
                    "start_quadrant": self.start_quadrant,
                    "instruction": "本试次结束，请保持不动",
                },
                events=(
                    completed_event,
                    {
                        "event_type": "mgs_trial_completed",
                        "event_monotonic_time_s": now_s,
                        "event_order": self.event_order,
                        "start_quadrant": self.start_quadrant,
                    },
                ),
                terminate=True,
                termination_reason=self.termination_reason,
            )

        self.current_index = next_index
        next_update = self._command_current(now_s)
        return MGSProtocolUpdate0811(
            cue_payload=next_update.cue_payload,
            events=(completed_event, *next_update.events),
        )

    def snapshot(self, now_s: float) -> dict[str, Any]:
        phase = self.schedule[self.current_index] if self.current_index is not None else None
        return {
            "experiment_protocol_id": MGS_PROTOCOL_ID,
            "experiment_event_order": self.event_order,
            "experiment_start_quadrant": self.start_quadrant,
            "experiment_phase_sequence": phase.sequence if phase else None,
            "experiment_phase": phase.phase if phase else None,
            "experiment_event_code": phase.event_code if phase else None,
            "experiment_event_position": phase.event_position if phase else None,
            "experiment_marker_mode": phase.marker_mode if phase else None,
            "experiment_marker_visible": phase.marker_visible if phase else None,
            "experiment_target_frequency_hz": phase.target_frequency_hz if phase else None,
            "experiment_phase_elapsed_s": (
                max(0.0, float(now_s) - self.phase_started_s)
                if self.phase_started_s is not None else 0.0
            ),
            "experiment_phase_duration_s": self.current_phase_duration_s,
            "experiment_visual_trigger_eligible": bool(
                self.latest_visual_trigger_eligibility.get("eligible", False)
            ),
            "experiment_last_visual_trigger_type": self.last_visual_trigger_type,
            "experiment_last_visual_trigger_offset_s": self.last_visual_trigger_offset_s,
            "experiment_waiting_for_unity_ack": (
                phase is not None and self.phase_started_s is None
            ),
            "experiment_protocol_terminated": self.terminated,
            "experiment_protocol_termination_reason": self.termination_reason,
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "protocol_id": MGS_PROTOCOL_ID,
            "event_order": self.event_order,
            "start_quadrant": self.start_quadrant,
            "marker_direction": self.marker_direction,
            "normal_frequency_hz": MGS_NORMAL_FREQUENCY_HZ,
            "mechanical_frequency_hz": MGS_MECHANICAL_FREQUENCY_HZ,
            "ack_timeout_seconds": self.ack_timeout_seconds,
            "startup_countdown_seconds": MGS_STARTUP_COUNTDOWN_SECONDS,
            "trial_duration_seconds": MGS_TRIAL_DURATION_SECONDS,
            "event_counts": {"M": 1, "G": 2, "S": 2},
            "normal_event_interval_seconds": MGS_NORMAL_EVENT_INTERVAL_SECONDS,
            "first_event_speed_minimum_seconds": (
                30.0 + MGS_SPEED_MINIMUM_ALIGNMENT_SECONDS
            ),
            "visual_event_arm_alignment_seconds": (
                MGS_VISUAL_EVENT_ARM_ALIGNMENT_SECONDS
            ),
            "post_event_free_response_seconds": MGS_POST_EVENT_FREE_RESPONSE_SECONDS,
            "post_M_phase_compensation_seconds": MGS_POST_M_PHASE_COMPENSATION_SECONDS,
            "event_phase_step_degrees": MGS_EVENT_PHASE_STEP_DEGREES,
            "target_motion_contract": {
                "profile_id": MGS_MOTION_PROFILE_ID,
                "normal_mean_frequency_hz": MGS_NORMAL_FREQUENCY_HZ,
                "mechanical_mean_frequency_hz": MGS_MECHANICAL_FREQUENCY_HZ,
                "speed_modulation_period_seconds": MGS_SPEED_MODULATION_PERIOD_SECONDS,
                "speed_modulation_amplitude_ratio": MGS_SPEED_MODULATION_AMPLITUDE_RATIO,
                "speed_modulation_startup_half_cycle_seconds": MGS_SPEED_MODULATION_STARTUP_HALF_CYCLE_SECONDS,
                "mechanical_ramp_seconds": MGS_MECHANICAL_RAMP_SECONDS,
                "starts_at_slow_endpoint": True,
                "fixed_radius": True,
                "legacy_radius_change_enabled": False,
            },
            "visual_marker_contract": {
                "shape": MGS_MARKER_SHAPE,
                "color_rgba": MGS_MARKER_COLOR_RGBA,
                "size_pixels": MGS_MARKER_SIZE_PIXELS,
                "duration_seconds": MGS_MARKER_DURATION_SECONDS,
                "post_marker_observation_seconds": MGS_POST_MARKER_OBSERVATION_SECONDS,
                "event_block_seconds": MGS_VISUAL_EVENT_BLOCK_SECONDS,
                "G_position": "fixed_peripheral_viewport",
                "S_position": "moving_target_concentric",
            },
            "visual_trigger_contract": {
                "clock": "unity_local_speed_modulation_phase",
                "window_center": "target_speed_minimum",
                "window_half_width_seconds": (
                    MGS_VISUAL_TRIGGER_WINDOW_HALF_WIDTH_SECONDS
                ),
                "eligible_trigger": "first_eligible_frame_inside_window",
                "deadline_trigger": "forced_at_window_end",
                "expected_processed_gaze_after_minimum_seconds": [0.46, 1.23],
                "minimum_marker_acceleration_overlap_seconds": 1.40,
                "following_free_response_compensates_actual_trigger_offset": True,
            },
            "in_trial_instruction_text_enabled": False,
            "schedule": [asdict(phase) for phase in self.schedule],
            "terminated": self.terminated,
            "termination_reason": self.termination_reason,
        }
