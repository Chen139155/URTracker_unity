"""Read-only outcome-conditioned audit of the completed gaze small-A traces."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_GAZE_OUTCOME_CONDITIONED_SMALL_GATE_CONTRACT.md"
ORIGINAL = ROOT / "reports" / "GAZE_CAUSAL_RETURN_SMALL_A_GATE_20260814"
REGISTRATION = (
    ROOT
    / "reports"
    / "E10_V10_10HZ_ABILITY_STRATIFIED_FROZEN_20260813"
    / "registration.json"
)
B_SHARDS = REGISTRATION.parent / "frozen_shards"
TRAINING = ROOT / "reports" / "GAZE_CAUSAL_RETURN_SMALL_A_20260814" / "training_report.json"
OUTPUT = ROOT / "reports" / "GAZE_OUTCOME_CONDITIONED_SMALL_GATE_20260814.json"
FINDINGS = ROOT / "docs" / "V10_GAZE_OUTCOME_CONDITIONED_SMALL_GATE_FINDINGS.md"
GRID_FLOOR = -0.8
WINDOW_SECONDS = 4.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _response_time(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        flags = [bool(value) for value in row["candidate_response_triggered_trace"]]
        if any(flags):
            return float(row["start_time_seconds"]) + 0.02 * (flags.index(True) + 1)
    return None


def _window(rows: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if start <= float(row["start_time_seconds"]) < end
    ]


def _summary(rows: list[dict[str, Any]], start: float, end: float) -> dict[str, float]:
    selected = _window(rows, start, end)
    duration = 0.1 * len(selected)
    if not selected:
        raise RuntimeError("an approved analysis window is empty")
    return {
        "decision_count": len(selected),
        "duration_seconds": duration,
        "mean_requested_delta_k": float(
            np.mean([row["requested_delta_k"] for row in selected])
        ),
        "lower_endpoint_fraction": float(
            np.mean(
                [row["requested_delta_k"] <= GRID_FLOOR + 1e-12 for row in selected]
            )
        ),
        "tracking_override_fraction": float(
            np.mean(
                [
                    "tracking_override" in str(row["selection_mode"])
                    for row in selected
                ]
            )
        ),
        "qualified_fraction": float(
            np.mean(
                [row["block_median_tracking_error_m"] <= 0.020 for row in selected]
            )
        ),
        "median_tracking_error_m": float(
            np.median([row["block_median_tracking_error_m"] for row in selected])
        ),
        "patient_support_impulse_n_s": float(
            sum(
                row["block_patient_active_task_support_impulse_n_s"]
                for row in selected
            )
        ),
        "robot_support_impulse_n_s": float(
            sum(row["block_robot_task_support_impulse_n_s"] for row in selected)
        ),
        "patient_positive_work_j": float(
            sum(row["block_patient_active_task_positive_work_j"] for row in selected)
        ),
        "robot_positive_work_j": float(
            sum(row["block_robot_task_positive_work_j"] for row in selected)
        ),
    }


def _first_half_second_effect(
    a: list[dict[str, Any]], b: list[dict[str, Any]], onset: float
) -> dict[str, float | bool]:
    left = _summary(a, onset, onset + 0.50)
    right = _summary(b, onset, onset + 0.50)
    return {
        "A_minus_B_mean_requested_delta_k": (
            left["mean_requested_delta_k"] - right["mean_requested_delta_k"]
        ),
        "A_minus_B_robot_support_impulse_n_s": (
            left["robot_support_impulse_n_s"] - right["robot_support_impulse_n_s"]
        ),
        "A_minus_B_patient_support_impulse_n_s": (
            left["patient_support_impulse_n_s"] - right["patient_support_impulse_n_s"]
        ),
        "A_minus_B_patient_positive_work_j": (
            left["patient_positive_work_j"] - right["patient_positive_work_j"]
        ),
        "A_minus_B_median_tracking_error_m": (
            left["median_tracking_error_m"] - right["median_tracking_error_m"]
        ),
        "physical_reduction_without_patient_loss": bool(
            left["robot_support_impulse_n_s"] <= right["robot_support_impulse_n_s"]
            and left["patient_support_impulse_n_s"] >= right["patient_support_impulse_n_s"]
        ),
    }


def _post_response_outcome(
    responsive: list[dict[str, Any]], persistent: list[dict[str, Any]], response: float
) -> dict[str, Any]:
    end = min(25.0, response + WINDOW_SECONDS)
    left = _summary(responsive, response, end)
    right = _summary(persistent, response, end)
    both_at_floor = bool(
        left["lower_endpoint_fraction"] == 1.0
        and right["lower_endpoint_fraction"] == 1.0
    )
    both_qualified = bool(
        left["qualified_fraction"] == 1.0
        and right["qualified_fraction"] == 1.0
    )
    persistent_restored = bool(right["tracking_override_fraction"] > 0.0)
    if both_at_floor and both_qualified:
        route = "same_low_action_admissible"
        passed = True
    elif persistent_restored:
        route = "measured_nonresponse_restoration"
        passed = bool(
            left["mean_requested_delta_k"] < right["mean_requested_delta_k"]
            and left["patient_support_impulse_n_s"] > right["patient_support_impulse_n_s"]
            and left["robot_support_impulse_n_s"] <= right["robot_support_impulse_n_s"]
            and left["qualified_fraction"] == 1.0
            and right["qualified_fraction"] == 1.0
        )
    else:
        route = "unresolved_post_response_outcome"
        passed = False
    return {
        "route": route,
        "responsive": left,
        "persistent": right,
        "responsive_minus_persistent": {
            "mean_requested_delta_k": (
                left["mean_requested_delta_k"] - right["mean_requested_delta_k"]
            ),
            "patient_support_impulse_n_s": (
                left["patient_support_impulse_n_s"]
                - right["patient_support_impulse_n_s"]
            ),
            "robot_support_impulse_n_s": (
                left["robot_support_impulse_n_s"]
                - right["robot_support_impulse_n_s"]
            ),
        },
        "passed": passed,
    }


def run() -> dict[str, Any]:
    if OUTPUT.exists() or FINDINGS.exists():
        raise FileExistsError("outcome-conditioned audit artifact already exists")
    original = json.loads((ORIGINAL / "report.json").read_text(encoding="utf-8"))
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    original_events = {row["event_id"]: row for row in original["events"]}
    events = []
    for event in registration["events"]:
        event_id = str(event["event_id"])
        source = int(event["source_index"])
        onset = float(event["event_onset_seconds"])
        responsive = _rows(ORIGINAL / f"source_{source}_{event_id}__A_correct")
        persistent = _rows(ORIGINAL / f"source_{source}_{event_id}__A_persistent")
        frozen_b = _rows(B_SHARDS / f"source_{source}_{event_id}__B_responsive")
        response = _response_time(responsive)
        early = _first_half_second_effect(responsive, frozen_b, onset)
        registered_early = original_events[event_id]["immediate_reduction"]
        if response is not None:
            continuation = _post_response_outcome(responsive, persistent, response)
        else:
            state = _summary(responsive, onset, min(25.0, onset + WINDOW_SECONDS))
            continuation = {
                "route": "task_priority_interruption",
                "response_observed": False,
                "tracking_override_observed": state["tracking_override_fraction"] > 0.0,
                "state": state,
                "passed": bool(
                    state["tracking_override_fraction"] > 0.0
                    and state["qualified_fraction"] == 1.0
                ),
            }
        events.append(
            {
                "event_id": event_id,
                "ability": float(event["ability"]),
                "registered_onset_seconds": onset,
                "response_time_seconds": response,
                "registered_early_timing_passed": bool(registered_early["passed"]),
                "first_half_second_effect": early,
                "continuation": continuation,
                "passed": bool(
                    registered_early["passed"]
                    and early["physical_reduction_without_patient_loss"]
                    and continuation["passed"]
                ),
            }
        )
    gates = {
        "normal_gaze_preserves_B": bool(
            original["gates"]["normal_gaze_A_exactly_matches_frozen_B"]
        ),
        "B_checkpoint_unchanged": bool(
            original["gates"]["frozen_B_checkpoint_hash_unchanged"]
        ),
        "correct_gaze_acts_earlier_on_all_registered_events": all(
            row["registered_early_timing_passed"] for row in events
        ),
        "early_action_reduces_robot_support_without_patient_loss_all_events": all(
            row["first_half_second_effect"]["physical_reduction_without_patient_loss"]
            for row in events
        ),
        "outcome_conditioned_continuation_or_task_priority_passes_all_events": all(
            row["continuation"]["passed"] for row in events
        ),
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "scope": "read-only outcome-conditioned gaze small gate",
        "project": "V10",
        "contract": str(CONTRACT.resolve()),
        "original_gate_remains_failed_under_original_wording": not bool(
            original["all_passed"]
        ),
        "simulation_steps": 0,
        "network_updates": 0,
        "checkpoint_changes": 0,
        "ability_axis_status": "unresolved_by_current_imbalanced_event_set",
        "events": events,
        "gates": gates,
        "gaze_mechanism_supported": all(gates.values()),
        "complete_A_training_authorized": False,
        "next_missing_evidence": (
            "frozen equal-count matched-context ability and participation audit"
        ),
        "source_hashes": {
            "original_report": _sha256(ORIGINAL / "report.json"),
            "registration": _sha256(REGISTRATION),
            "training_report": _sha256(TRAINING),
        },
    }
    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    route_counts: dict[str, int] = {}
    for event in events:
        route = str(event["continuation"]["route"])
        route_counts[route] = route_counts.get(route, 0) + 1
    FINDINGS.write_text(
        "# V10 Gaze Outcome-Conditioned Small Gate Findings\n\n"
        "Date: 2026-08-14  \n"
        "Status: read-only mechanism audit complete; full A training not authorized\n\n"
        "All four registered events passed the corrected outcome-conditioned "
        "mechanism audit. Correctly timed A acted before shifted A/B and reduced "
        "robot support without reducing patient support during the first 0.50 s "
        "in every event. Continuation routes were "
        f"`{json.dumps(route_counts, ensure_ascii=False)}`.\n\n"
        "The original preregistered gate remains failed under its original wording. "
        "This audit establishes gaze use and task-consistent continuation; it does "
        "not establish the ability axis because the retained event set is imbalanced. "
        "No simulator, learner, patient or checkpoint was changed. The next missing "
        "evidence is a frozen equal-count matched-context ability and participation "
        "audit.\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    result = run()
    print(
        json.dumps(
            {
                "events": [
                    {
                        "event_id": row["event_id"],
                        "route": row["continuation"]["route"],
                        "passed": row["passed"],
                    }
                    for row in result["events"]
                ],
                "gates": result["gates"],
                "gaze_mechanism_supported": result["gaze_mechanism_supported"],
                "complete_A_training_authorized": result[
                    "complete_A_training_authorized"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )

