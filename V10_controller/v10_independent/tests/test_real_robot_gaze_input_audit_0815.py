from __future__ import annotations

import json
from pathlib import Path

from v10_policy.real_robot_gaze_input_audit_0815 import (
    build_gaze_input_audit_0815,
    write_gaze_input_audit_0815,
)


def _row(
    index: int,
    *,
    valid: bool,
    policy_input: float,
    event_code: str = "G",
    processed: bool | None = None,
    fallback: bool | None = None,
    selected: float | None = None,
    base_b: float | None = None,
    phase: str = "event_G_peripheral_marker",
) -> dict[str, object]:
    return {
        "paper_sample_dt_s": 0.1 if index else 0.0,
        "gaze_sample_valid": valid,
        "gaze_valid_eye_count": 1 if valid else 0,
        "gaze_target_relative_error": policy_input if valid else None,
        "gaze_policy_relative_error": policy_input,
        "outer_decision_emitted": True,
        "outer_decision_index": index,
        "outer_processed_gaze_present": processed,
        "outer_B_fallback_used": fallback,
        "outer_base_B_residual_target": base_b,
        "outer_policy_selected_residual_target": selected,
        "outer_requested_delta_k": selected,
        "experiment_event_code": event_code,
        "experiment_event_position": 1,
        "experiment_phase": phase,
    }


def test_invalid_gaze_is_zero_and_cannot_activate_a() -> None:
    rows = [
        _row(index, valid=False, policy_input=0.0, processed=False, fallback=True)
        for index in range(8)
    ]
    audit = build_gaze_input_audit_0815(
        rows=rows,
        decision_rows=rows,
        event_rows=[],
        condition="A",
        run_complete=True,
    )
    assert audit["physical_input"]["valid_gaze_rows"] == 0
    assert audit["physical_input"]["invalid_sample_nonzero_policy_input_rows"] == 0
    assert audit["decision_input"]["reconstructed_processed_gaze_decisions"] == 0
    assert audit["condition_a_action_path"]["gaze_selected_reduction_decisions"] == 0


def test_sustained_valid_gaze_and_return_reconstruct_existing_processor() -> None:
    inputs = [0.0, 0.0, 0.8, 0.8, 0.8, 0.0, 0.0, 0.0]
    rows = []
    for index, value in enumerate(inputs):
        processed = index in {4, 5, 6}
        rows.append(
            _row(
                index,
                valid=True,
                policy_input=value,
                processed=processed,
                fallback=not processed,
                selected=-0.4 if processed else 0.2,
                base_b=0.2,
                phase=(
                    "event_G_peripheral_marker"
                    if index < 5
                    else "event_G_free_return_observation"
                ),
            )
        )
    audit = build_gaze_input_audit_0815(
        rows=rows,
        decision_rows=rows,
        event_rows=[],
        condition="A",
    )
    assert audit["decision_input"]["reconstructed_processed_gaze_decisions"] == 3
    assert audit["decision_input"]["recorded_vs_reconstructed_mismatches"] == 0
    assert audit["condition_a_action_path"]["gaze_selected_reduction_decisions"] == 3
    assert audit["condition_a_action_path"]["gaze_reductions_executed_below_B_target"] == 3
    event = audit["formal_gaze_event_windows"][0]
    assert event["deviation_detected_by_existing_processor"] is True
    assert event["gaze_return_anchor"] == "marker_disappearance"
    assert event["gaze_return_anchor_seconds_after_event_onset"] == 2.0
    assert event["valid_return_to_normal_detected_after_activation"] is True


def test_audit_is_written_beside_primary_record(tmp_path: Path) -> None:
    primary = tmp_path / "trial.xlsx"
    primary.write_bytes(b"record")
    rows = [_row(0, valid=True, policy_input=0.0, processed=False, fallback=True)]
    output = write_gaze_input_audit_0815(
        primary_path=primary,
        rows=rows,
        decision_rows=rows,
        event_rows=[],
        condition="A",
        run_complete=True,
    )
    path = Path(output)
    assert path.name == "trial_gaze_input_audit.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["condition"] == "A"
    assert payload["run_complete"] is True
