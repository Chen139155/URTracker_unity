"""Post-run audit of the gaze signal that actually reached condition A."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from v10_candidates.gaze_processor_task_first_sac import (
    DEFAULT_GAZE_WINDOW_STEPS,
    DEFAULT_MILD_GAZE_THRESHOLD,
)
from v10_policy.real_robot_mgs_protocol_0811 import MGS_MARKER_DURATION_SECONDS


AUDIT_SCHEMA_VERSION = "1.0-post-run-gaze-input-audit-0815"


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _as_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
        return None
    return bool(value)


def _duration(rows: Sequence[Mapping[str, Any]]) -> float:
    return float(
        sum(max(_finite_float(row.get("paper_sample_dt_s")) or 0.0, 0.0) for row in rows)
    )


def _longest_invalid_interval(rows: Sequence[Mapping[str, Any]]) -> float:
    longest = 0.0
    current = 0.0
    for row in rows:
        interval = max(_finite_float(row.get("paper_sample_dt_s")) or 0.0, 0.0)
        if _as_bool(row.get("gaze_sample_valid")) is True:
            current = 0.0
        else:
            current += interval
            longest = max(longest, current)
    return float(longest)


def _processed_decisions(
    decision_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    padding = [0.0] * (DEFAULT_GAZE_WINDOW_STEPS - 1)
    policy_history = list(padding)
    valid_history = [False] * len(padding)
    reconstructed: list[dict[str, Any]] = []
    for ordinal, row in enumerate(decision_rows):
        value = _finite_float(row.get("gaze_policy_relative_error"))
        policy_value = float(np.clip(value if value is not None else 0.0, 0.0, 1.0))
        valid = _as_bool(row.get("gaze_sample_valid")) is True
        policy_history.append(policy_value)
        valid_history.append(valid)
        policy_window = policy_history[-DEFAULT_GAZE_WINDOW_STEPS:]
        valid_window = valid_history[-DEFAULT_GAZE_WINDOW_STEPS:]
        processed_value = max(
            float(np.median(np.asarray(policy_window, dtype=float)))
            - DEFAULT_MILD_GAZE_THRESHOLD,
            0.0,
        )
        reconstructed.append(
            {
                "ordinal": ordinal,
                "decision_index": row.get("outer_decision_index"),
                "event_code": row.get("experiment_event_code"),
                "event_position": row.get("experiment_event_position"),
                "experiment_phase": row.get("experiment_phase"),
                "policy_input": policy_value,
                "current_sample_valid": valid,
                "valid_samples_in_processor_window": int(sum(valid_window)),
                "processed_value": processed_value,
                "processed_present": processed_value > 0.0,
                "recorded_processed_present": _as_bool(
                    row.get("outer_processed_gaze_present")
                ),
                "B_fallback_used": _as_bool(row.get("outer_B_fallback_used")),
                "base_B_residual": _finite_float(
                    row.get("outer_base_B_residual_target")
                ),
                "policy_selected_residual": _finite_float(
                    row.get("outer_policy_selected_residual_target")
                ),
                "executed_residual": _finite_float(row.get("outer_requested_delta_k")),
            }
        )
    return reconstructed


def _observed_decision_interval_s(
    decision_rows: Sequence[Mapping[str, Any]],
) -> float | None:
    timestamps = [
        value
        for row in decision_rows
        if (value := _finite_float(row.get("python_monotonic_time_s"))) is not None
    ]
    if len(timestamps) < 2:
        return None
    differences = np.diff(np.asarray(timestamps, dtype=float))
    differences = differences[np.isfinite(differences) & (differences > 0.0)]
    return float(np.median(differences)) if differences.size else None


def _event_windows(
    rows: Sequence[Mapping[str, Any]],
    decisions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    keys: list[tuple[str, int]] = []
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in rows:
        code = str(row.get("experiment_event_code") or "").upper()
        position = _finite_float(row.get("experiment_event_position"))
        if code not in {"G", "S"} or position is None:
            continue
        key = (code, int(position))
        if key not in grouped:
            keys.append(key)
            grouped[key] = []
        grouped[key].append(row)

    result: list[dict[str, Any]] = []
    for code, position in keys:
        event_rows = grouped[(code, position)]
        event_decisions = [
            item
            for item in decisions
            if str(item.get("event_code") or "").upper() == code
            and _finite_float(item.get("event_position")) == float(position)
        ]
        valid_rows = [
            row
            for row in event_rows
            if _as_bool(row.get("gaze_sample_valid")) is True
        ]
        measured_errors = [
            value
            for row in valid_rows
            if (value := _finite_float(row.get("gaze_target_relative_error")))
            is not None
        ]
        processed_ordinals = [
            index
            for index, item in enumerate(event_decisions)
            if item["processed_present"]
        ]
        return_phase = (
            "event_G_free_return_observation"
            if code == "G"
            else "event_S_post_marker_observation"
        )
        return_anchor = next(
            (
                index
                for index, item in enumerate(event_decisions)
                if item.get("experiment_phase") == return_phase
            ),
            None,
        )
        returned_to_normal = False
        if processed_ordinals and return_anchor is not None:
            first = max(processed_ordinals[0] + 1, return_anchor)
            returned_to_normal = any(
                not item["processed_present"]
                and item["current_sample_valid"]
                for item in event_decisions[first:]
            )
        result.append(
            {
                "event_code": code,
                "event_position": position,
                "sample_count": len(event_rows),
                "duration_s": _duration(event_rows),
                "valid_gaze_rows": len(valid_rows),
                "valid_gaze_fraction": (
                    len(valid_rows) / len(event_rows) if event_rows else None
                ),
                "maximum_valid_measured_relative_error": (
                    max(measured_errors) if measured_errors else None
                ),
                "decision_count": len(event_decisions),
                "processed_gaze_decisions": len(processed_ordinals),
                "deviation_detected_by_existing_processor": bool(processed_ordinals),
                "gaze_return_anchor": "marker_disappearance",
                "gaze_return_anchor_seconds_after_event_onset": MGS_MARKER_DURATION_SECONDS,
                "gaze_return_anchor_phase": return_phase,
                "valid_return_to_normal_detected_after_activation": returned_to_normal,
            }
        )
    return result


def build_gaze_input_audit_0815(
    *,
    rows: Sequence[Mapping[str, Any]],
    decision_rows: Sequence[Mapping[str, Any]],
    event_rows: Sequence[Mapping[str, Any]],
    condition: str,
    run_complete: bool | None = None,
) -> dict[str, Any]:
    del event_rows  # Physical rows retain the time-aligned protocol state.
    physical_rows = list(rows)
    decisions = _processed_decisions(list(decision_rows))
    observed_decision_interval_s = _observed_decision_interval_s(decision_rows)
    duration_s = _duration(physical_rows)
    valid_rows = [
        row
        for row in physical_rows
        if _as_bool(row.get("gaze_sample_valid")) is True
    ]
    valid_time_s = _duration(valid_rows)
    eye_counts = Counter(
        int(_finite_float(row.get("gaze_valid_eye_count")) or 0.0)
        for row in physical_rows
    )
    invalid_nonzero_policy_rows = sum(
        1
        for row in physical_rows
        if _as_bool(row.get("gaze_sample_valid")) is not True
        and (_finite_float(row.get("gaze_policy_relative_error")) or 0.0) != 0.0
    )
    reconstructed_present = [item for item in decisions if item["processed_present"]]
    recorded_comparable = [
        item for item in decisions if item["recorded_processed_present"] is not None
    ]
    processor_mismatches = sum(
        item["recorded_processed_present"] != item["processed_present"]
        for item in recorded_comparable
    )
    reductions = [
        item
        for item in decisions
        if item["processed_present"]
        and item["B_fallback_used"] is False
        and item["base_B_residual"] is not None
        and item["policy_selected_residual"] is not None
        and item["policy_selected_residual"] < item["base_B_residual"] - 1e-12
    ]
    executed_reductions = [
        item
        for item in reductions
        if item["executed_residual"] is not None
        and item["executed_residual"] < item["base_B_residual"] - 1e-12
    ]
    no_valid_history_activations = [
        item
        for item in reconstructed_present
        if item["valid_samples_in_processor_window"] == 0
    ]
    fallbacks = [item for item in decisions if item["B_fallback_used"] is True]

    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "condition": str(condition),
        "run_complete": run_complete,
        "processor_contract": {
            "window_steps": DEFAULT_GAZE_WINDOW_STEPS,
            "approved_decision_rate_hz": 10.0,
            "approved_window_seconds": 0.5,
            "observed_decision_interval_s": observed_decision_interval_s,
            "observed_decision_rate_hz": (
                1.0 / observed_decision_interval_s
                if observed_decision_interval_s is not None
                else None
            ),
            "window_seconds_at_observed_rate": (
                DEFAULT_GAZE_WINDOW_STEPS * observed_decision_interval_s
                if observed_decision_interval_s is not None
                else None
            ),
            "mild_relative_error_threshold": DEFAULT_MILD_GAZE_THRESHOLD,
            "operation": "max(trailing_median(clipped_policy_input)-threshold, 0)",
            "new_acceptance_threshold_added": False,
        },
        "physical_input": {
            "sample_count": len(physical_rows),
            "duration_s": duration_s,
            "valid_gaze_rows": len(valid_rows),
            "valid_gaze_fraction": (
                len(valid_rows) / len(physical_rows) if physical_rows else None
            ),
            "valid_gaze_time_s": valid_time_s,
            "valid_gaze_time_fraction": (
                valid_time_s / duration_s if duration_s > 0.0 else None
            ),
            "valid_eye_count_rows": {
                str(count): int(eye_counts.get(count, 0)) for count in (0, 1, 2)
            },
            "longest_invalid_interval_s": _longest_invalid_interval(physical_rows),
            "invalid_sample_nonzero_policy_input_rows": invalid_nonzero_policy_rows,
        },
        "decision_input": {
            "decision_count": len(decisions),
            "decisions_with_valid_current_sample": sum(
                item["current_sample_valid"] for item in decisions
            ),
            "reconstructed_processed_gaze_decisions": len(reconstructed_present),
            "recorded_processed_gaze_decisions": sum(
                item["recorded_processed_present"] is True
                for item in recorded_comparable
            ),
            "recorded_processor_comparable_decisions": len(recorded_comparable),
            "recorded_vs_reconstructed_mismatches": int(processor_mismatches),
            "processed_activations_without_any_valid_sample_in_window": len(
                no_valid_history_activations
            ),
        },
        "condition_a_action_path": {
            "applicable": str(condition).upper() == "A",
            "B_fallback_decisions": len(fallbacks),
            "gaze_selected_reduction_decisions": len(reductions),
            "gaze_reductions_executed_below_B_target": len(executed_reductions),
            "gaze_selected_reductions_without_valid_processor_history": sum(
                item["valid_samples_in_processor_window"] == 0
                for item in reductions
            ),
        },
        "formal_gaze_event_windows": _event_windows(physical_rows, decisions),
        "interpretation": (
            "This audit verifies measured gaze validity, the exact input supplied "
            "to the frozen processor, and A's resulting action path. It does not "
            "treat interface force as voluntary muscle-force ground truth."
        ),
    }


def write_gaze_input_audit_0815(
    *,
    primary_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    decision_rows: Sequence[Mapping[str, Any]],
    event_rows: Sequence[Mapping[str, Any]],
    condition: str,
    run_complete: bool | None = None,
) -> str:
    primary = Path(primary_path).resolve()
    output = Path(f"{primary.with_suffix('')}_gaze_input_audit.json")
    audit = build_gaze_input_audit_0815(
        rows=rows,
        decision_rows=decision_rows,
        event_rows=event_rows,
        condition=condition,
        run_complete=run_complete,
    )
    output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return str(output)
