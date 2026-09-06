from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


K_NEUTRAL_SEQUENCE_N_PER_M = (600.0, 450.0, 600.0, 300.0, 600.0, 120.0, 600.0, 800.0, 600.0)
K_NEUTRAL_SEGMENT_SECONDS = 20.0
K_NEUTRAL_BASE_D_N_S_PER_M = 225.0
K_NEUTRAL_BASE_K_N_PER_M = 600.0
K_NEUTRAL_M_KG = 100.0
K_NEUTRAL_PARAMETER_RECEIPT_TIMEOUT_SECONDS = 30.0


def coupled_damping_n_s_per_m(k_n_per_m: float) -> float:
    return K_NEUTRAL_BASE_D_N_S_PER_M * math.sqrt(
        float(k_n_per_m) / K_NEUTRAL_BASE_K_N_PER_M
    )


@dataclass(frozen=True)
class KNeutralSegmentSummary0811:
    segment_index: int
    label: str
    role: str
    k_n_per_m: float
    d_n_s_per_m: float
    m_kg: float
    duration_s: float
    opposing_interaction_impulse_n_s: float
    opposing_interaction_impulse_rate_n: float
    interaction_negative_work_j: float
    interaction_negative_power_mean_w: float


@dataclass(frozen=True)
class KNeutralCommissioningUpdate0811:
    command: dict[str, Any] | None = None
    events: tuple[dict[str, Any], ...] = ()
    terminate: bool = False
    termination_reason: str | None = None


def _segment_role(index: int, k_n_per_m: float) -> str:
    if k_n_per_m < K_NEUTRAL_BASE_K_N_PER_M:
        return "lower_k_candidate"
    if k_n_per_m > K_NEUTRAL_BASE_K_N_PER_M:
        return "higher_k_candidate"
    if index == 0:
        return "reference_before_k450"
    if index == 2:
        return "reference_after_k450_before_k300"
    if index == 4:
        return "reference_after_k300_before_k120"
    if index == 6:
        return "reference_after_k120_before_k800"
    return "reference_after_k800"


class KNeutralResistanceCommissioning0811:
    """Fixed engineering sequence for checking whether lower K reduces resistance.

    This class does not communicate with the robot.  It emits uniquely tagged
    parameter commands and consumes time-aligned increments already derived by
    the paper recorder.  A lower-K candidate is judged only after its bracketing
    K600 references have both completed.
    """

    mode = "k_neutral_resistance_0811"

    def __init__(
        self,
        segment_seconds: float = K_NEUTRAL_SEGMENT_SECONDS,
        parameter_receipt_timeout_seconds: float = K_NEUTRAL_PARAMETER_RECEIPT_TIMEOUT_SECONDS,
    ) -> None:
        if not math.isfinite(float(segment_seconds)) or float(segment_seconds) <= 0.0:
            raise ValueError("segment_seconds must be finite and positive")
        self.segment_seconds = float(segment_seconds)
        if (
            not math.isfinite(float(parameter_receipt_timeout_seconds))
            or float(parameter_receipt_timeout_seconds) <= 0.0
        ):
            raise ValueError("parameter_receipt_timeout_seconds must be finite and positive")
        self.parameter_receipt_timeout_seconds = float(parameter_receipt_timeout_seconds)
        self.sequence = K_NEUTRAL_SEQUENCE_N_PER_M
        self.current_index: int | None = None
        self.pending_receipt = False
        self.commanded_at_s: float | None = None
        self.segment_started_at_s: float | None = None
        self.opposing_impulse_n_s = 0.0
        self.negative_work_j = 0.0
        self.summaries: list[KNeutralSegmentSummary0811] = []
        self.low_k_mapping_failed = False
        self.low_k_failure_candidate_n_per_m: float | None = None
        self.terminated = False
        self.termination_reason: str | None = None

    def _segment(self, index: int) -> dict[str, Any]:
        k_value = float(self.sequence[index])
        role = _segment_role(index, k_value)
        label = f"k_neutral_{index:02d}_{role}_k{int(k_value)}"
        source = f"commissioning_{label}"
        return {
            "segment_index": index,
            "label": label,
            "source": source,
            "role": role,
            "K": k_value,
            "D": coupled_damping_n_s_per_m(k_value),
            "M": K_NEUTRAL_M_KG,
        }

    def _command_current_segment(self, now_s: float) -> dict[str, Any]:
        assert self.current_index is not None
        segment = self._segment(self.current_index)
        self.pending_receipt = True
        self.commanded_at_s = float(now_s)
        self.segment_started_at_s = None
        self.opposing_impulse_n_s = 0.0
        self.negative_work_j = 0.0
        return segment

    @staticmethod
    def _same_parameter(actual: float, expected: float) -> bool:
        return math.isfinite(float(actual)) and math.isclose(
            float(actual), float(expected), rel_tol=0.0, abs_tol=1e-6
        )

    def stop(self, reason: str, now_s: float) -> KNeutralCommissioningUpdate0811:
        if self.terminated:
            return KNeutralCommissioningUpdate0811(
                terminate=True,
                termination_reason=self.termination_reason,
            )
        self.terminated = True
        self.termination_reason = str(reason)
        return KNeutralCommissioningUpdate0811(
            events=(
                {
                    "event_type": "k_neutral_commissioning_stopped",
                    "event_monotonic_time_s": float(now_s),
                    "reason": self.termination_reason,
                    "segment_index": self.current_index,
                },
            ),
            terminate=True,
            termination_reason=self.termination_reason,
        )

    def _candidate_worse_than_bracketing_references(self) -> bool:
        if len(self.summaries) < 3:
            return False
        before, candidate, after = self.summaries[-3:]
        if candidate.role != "lower_k_candidate":
            return False
        if before.k_n_per_m != 600.0 or after.k_n_per_m != 600.0:
            raise RuntimeError("lower-K candidate is not bracketed by K600 references")
        opposing_worse = (
            candidate.opposing_interaction_impulse_rate_n
            > before.opposing_interaction_impulse_rate_n
            and candidate.opposing_interaction_impulse_rate_n
            > after.opposing_interaction_impulse_rate_n
        )
        negative_work_worse = (
            candidate.interaction_negative_power_mean_w
            > before.interaction_negative_power_mean_w
            and candidate.interaction_negative_power_mean_w
            > after.interaction_negative_power_mean_w
        )
        if opposing_worse and negative_work_worse:
            self.low_k_mapping_failed = True
            self.low_k_failure_candidate_n_per_m = candidate.k_n_per_m
            return True
        return False

    def _next_index_after_completed_segment(self) -> int | None:
        assert self.current_index is not None
        next_index = self.current_index + 1
        if self.low_k_mapping_failed and next_index < 7:
            # Do not expose the operator to any still-lower candidate.  Retain
            # the already approved K800 check, followed by the final K600.
            next_index = 7
        if next_index >= len(self.sequence):
            return None
        return next_index

    def update(
        self,
        *,
        now_s: float,
        actual_k_n_per_m: float,
        actual_d_n_s_per_m: float,
        actual_m_kg: float,
        parameter_update_source: str | None,
        opposing_interaction_impulse_increment_n_s: float,
        interaction_negative_work_increment_j: float,
        protection_active: bool,
    ) -> KNeutralCommissioningUpdate0811:
        now_s = float(now_s)
        if not math.isfinite(now_s):
            raise ValueError("now_s must be finite")
        if self.terminated:
            return KNeutralCommissioningUpdate0811(
                terminate=True,
                termination_reason=self.termination_reason,
            )
        if protection_active:
            return self.stop("interaction_force_protection_active", now_s)

        if self.current_index is None:
            self.current_index = 0
            command = self._command_current_segment(now_s)
            return KNeutralCommissioningUpdate0811(
                command=command,
                events=(
                    {
                        "event_type": "k_neutral_segment_commanded",
                        "event_monotonic_time_s": now_s,
                        **command,
                    },
                ),
            )

        segment = self._segment(self.current_index)
        if self.pending_receipt:
            if parameter_update_source != segment["source"]:
                assert self.commanded_at_s is not None
                if now_s - self.commanded_at_s >= self.parameter_receipt_timeout_seconds:
                    return self.stop("parameter_receipt_timeout_30s", now_s)
                return KNeutralCommissioningUpdate0811()
            parameters_match = (
                self._same_parameter(actual_k_n_per_m, segment["K"])
                and self._same_parameter(actual_d_n_s_per_m, segment["D"])
                and self._same_parameter(actual_m_kg, segment["M"])
            )
            if not parameters_match:
                return self.stop("parameter_receipt_mismatch", now_s)
            self.pending_receipt = False
            self.commanded_at_s = None
            self.segment_started_at_s = now_s
            return KNeutralCommissioningUpdate0811(
                events=(
                    {
                        "event_type": "k_neutral_segment_started",
                        "event_monotonic_time_s": now_s,
                        **segment,
                    },
                ),
            )

        assert self.segment_started_at_s is not None
        opposing_increment = float(opposing_interaction_impulse_increment_n_s)
        negative_work_increment = float(interaction_negative_work_increment_j)
        if (
            not math.isfinite(opposing_increment)
            or not math.isfinite(negative_work_increment)
            or opposing_increment < 0.0
            or negative_work_increment < 0.0
        ):
            return self.stop("invalid_commissioning_metric_increment", now_s)
        self.opposing_impulse_n_s += opposing_increment
        self.negative_work_j += negative_work_increment

        elapsed_s = max(0.0, now_s - self.segment_started_at_s)
        if elapsed_s < self.segment_seconds:
            return KNeutralCommissioningUpdate0811()

        duration_s = elapsed_s
        summary = KNeutralSegmentSummary0811(
            segment_index=self.current_index,
            label=segment["label"],
            role=segment["role"],
            k_n_per_m=segment["K"],
            d_n_s_per_m=segment["D"],
            m_kg=segment["M"],
            duration_s=duration_s,
            opposing_interaction_impulse_n_s=self.opposing_impulse_n_s,
            opposing_interaction_impulse_rate_n=self.opposing_impulse_n_s / duration_s,
            interaction_negative_work_j=self.negative_work_j,
            interaction_negative_power_mean_w=self.negative_work_j / duration_s,
        )
        self.summaries.append(summary)
        events: list[dict[str, Any]] = [
            {
                "event_type": "k_neutral_segment_completed",
                "event_monotonic_time_s": now_s,
                **asdict(summary),
            }
        ]

        if self._candidate_worse_than_bracketing_references():
            events.append(
                {
                    "event_type": "k_neutral_lower_mapping_failed",
                    "event_monotonic_time_s": now_s,
                    "candidate_k_n_per_m": self.low_k_failure_candidate_n_per_m,
                    "remaining_lower_candidates_skipped": True,
                    "active_A_B_C_blocked": True,
                }
            )

        next_index = self._next_index_after_completed_segment()
        if next_index is None:
            self.terminated = True
            self.termination_reason = "sequence_complete"
            events.append(
                {
                    "event_type": "k_neutral_commissioning_completed",
                    "event_monotonic_time_s": now_s,
                    "low_k_mapping_failed": self.low_k_mapping_failed,
                    "active_A_B_C_blocked": self.low_k_mapping_failed,
                }
            )
            return KNeutralCommissioningUpdate0811(
                events=tuple(events),
                terminate=True,
                termination_reason=self.termination_reason,
            )

        self.current_index = next_index
        command = self._command_current_segment(now_s)
        events.append(
            {
                "event_type": "k_neutral_segment_commanded",
                "event_monotonic_time_s": now_s,
                **command,
            }
        )
        return KNeutralCommissioningUpdate0811(
            command=command,
            events=tuple(events),
        )

    def snapshot(self, now_s: float) -> dict[str, Any]:
        segment = self._segment(self.current_index) if self.current_index is not None else None
        elapsed_s = (
            max(0.0, float(now_s) - self.segment_started_at_s)
            if self.segment_started_at_s is not None
            else 0.0
        )
        return {
            "commissioning_mode": self.mode,
            "commissioning_segment_index": self.current_index,
            "commissioning_segment_label": segment["label"] if segment else None,
            "commissioning_segment_role": segment["role"] if segment else None,
            "commissioning_requested_k_n_per_m": segment["K"] if segment else None,
            "commissioning_requested_d_n_s_per_m": segment["D"] if segment else None,
            "commissioning_requested_m_kg": segment["M"] if segment else None,
            "commissioning_waiting_for_parameter_receipt": self.pending_receipt,
            "commissioning_segment_elapsed_s": elapsed_s,
            "commissioning_opposing_impulse_n_s": self.opposing_impulse_n_s,
            "commissioning_negative_work_j": self.negative_work_j,
            "commissioning_low_k_mapping_failed": self.low_k_mapping_failed,
            "commissioning_low_k_failure_candidate_n_per_m": self.low_k_failure_candidate_n_per_m,
            "commissioning_terminated": self.terminated,
            "commissioning_termination_reason": self.termination_reason,
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "sequence_k_n_per_m": list(self.sequence),
            "segment_seconds": self.segment_seconds,
            "parameter_receipt_timeout_seconds": self.parameter_receipt_timeout_seconds,
            "damping_rule": "D=225*sqrt(K/600)",
            "mass_kg": K_NEUTRAL_M_KG,
            "summaries": [asdict(summary) for summary in self.summaries],
            "low_k_mapping_failed": self.low_k_mapping_failed,
            "low_k_failure_candidate_n_per_m": self.low_k_failure_candidate_n_per_m,
            "terminated": self.terminated,
            "termination_reason": self.termination_reason,
        }
