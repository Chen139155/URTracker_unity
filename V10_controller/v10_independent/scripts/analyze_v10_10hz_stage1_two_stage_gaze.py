"""Reanalyse retained 10 Hz Stage-1 traces under the approved two-stage gaze rule."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(
    "reports/E8_V10_10HZ_STAGE1_SMALL_AB_CORRECTED_20260813_R1"
)
CONDITIONS = ("A", "B", "A_shifted")
SOURCES = (49, 60)
CONFIRMATION_SECONDS = 0.50
QUALIFIED_ERROR_M = 0.020


def _load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _last(row: dict[str, Any], key: str, default: Any = None) -> Any:
    values = row.get(key, ())
    return values[-1] if values else default


def _first_true_time(
    decisions: list[dict[str, Any]], key: str
) -> float | None:
    for row in decisions:
        values = row.get(key, ())
        times = row.get("candidate_response_time_seconds_trace", ())
        for index, value in enumerate(values):
            if bool(value):
                if index < len(times) and times[index] is not None:
                    return float(times[index])
                return float(row["end_time_seconds"])
    return None


def _event_time(physical: list[dict[str, Any]], key: str) -> float | None:
    return next(
        (float(row["time_seconds"]) for row in physical if bool(row.get(key))),
        None,
    )


def _analyse_condition(path: Path) -> dict[str, Any]:
    decisions = _load_jsonl_gz(path / "decision.jsonl.gz")
    physical = _load_jsonl_gz(path / "physical.jsonl.gz")
    onset = _event_time(physical, "gaze_event_onset")
    if onset is None:
        raise ValueError(f"no gaze onset in {path}")

    onset_decision = next(
        row
        for row in decisions
        if float(row["start_time_seconds"]) <= onset
        <= float(row["end_time_seconds"]) + 1e-12
    )
    baseline_delta_k = float(
        _last(onset_decision, "candidate_event_baseline_delta_k_trace")
    )
    baseline_robot_support = float(
        _last(onset_decision, "candidate_event_baseline_robot_support_n_trace")
    )

    response_time = _first_true_time(decisions, "candidate_response_triggered_trace")
    challenge_start = (
        response_time - CONFIRMATION_SECONDS if response_time is not None else None
    )
    early_rows = [
        row
        for row in decisions
        if onset <= float(row["end_time_seconds"])
        <= onset + CONFIRMATION_SECONDS + 1e-12
    ]
    maximum_early_condition_elapsed = max(
        (
            max(
                (float(value) for value in row["candidate_condition_elapsed_seconds_trace"]),
                default=0.0,
            )
            for row in early_rows
        ),
        default=0.0,
    )

    override = next(
        (
            row
            for row in decisions
            if float(row["start_time_seconds"]) + 1e-12 >= onset
            and row.get("selection_branch") == "therapy_tracking_override"
        ),
        None,
    )
    first_above_20 = next(
        (
            row
            for row in physical
            if float(row["time_seconds"]) >= onset
            and float(row["tracking_error_m"]) > QUALIFIED_ERROR_M
        ),
        None,
    )
    gaze_recovery = _event_time(physical, "gaze_event_recovery")
    post_onset = [row for row in physical if float(row["time_seconds"]) >= onset]
    minimum_recruitment = min(
        post_onset, key=lambda row: float(row["patient_recruitment_fraction"])
    )

    return {
        "gaze_onset_seconds": onset,
        "event_baseline_delta_k": baseline_delta_k,
        "event_baseline_robot_task_support_n": baseline_robot_support,
        "maximum_condition_elapsed_in_first_0p50s": maximum_early_condition_elapsed,
        "complete_early_challenge": (
            maximum_early_condition_elapsed + 1e-12 >= CONFIRMATION_SECONDS
        ),
        "candidate_response_triggered": response_time is not None,
        "candidate_response_time_seconds": response_time,
        "qualifying_challenge_start_seconds": challenge_start,
        "first_tracking_override_seconds": (
            None if override is None else float(override["start_time_seconds"])
        ),
        "first_tracking_override_requested_delta_k": (
            None if override is None else float(override["requested_delta_k"])
        ),
        "first_above_20mm_seconds": (
            None if first_above_20 is None else float(first_above_20["time_seconds"])
        ),
        "gaze_recovery_seconds": gaze_recovery,
        "minimum_post_onset_recruitment_fraction": float(
            minimum_recruitment["patient_recruitment_fraction"]
        ),
        "minimum_recruitment_time_seconds": float(minimum_recruitment["time_seconds"]),
        "end_recruitment_fraction": float(
            post_onset[-1]["patient_recruitment_fraction"]
        ),
        "maximum_post_onset_tracking_error_m": max(
            float(row["tracking_error_m"]) for row in post_onset
        ),
        "response_was_event_onset_challenge": bool(
            response_time is not None
            and challenge_start is not None
            and challenge_start <= onset + CONFIRMATION_SECONDS + 1e-12
        ),
    }


def analyse(root: Path) -> dict[str, Any]:
    frozen_root = root / "frozen_evaluation"
    sources: dict[str, Any] = {}
    for source in SOURCES:
        conditions = {
            condition: _analyse_condition(frozen_root / f"source_{source}_{condition}")
            for condition in CONDITIONS
        }
        a = conditions["A"]
        b = conditions["B"]
        shifted = conditions["A_shifted"]
        sources[str(source)] = {
            "conditions": conditions,
            "paired_findings": {
                "A_response_earlier_than_B": bool(
                    a["candidate_response_time_seconds"] is not None
                    and b["candidate_response_time_seconds"] is not None
                    and a["candidate_response_time_seconds"]
                    < b["candidate_response_time_seconds"] - 1e-12
                ),
                "correct_timing_response_earlier_than_shifted_A": bool(
                    a["candidate_response_time_seconds"] is not None
                    and shifted["candidate_response_time_seconds"] is not None
                    and a["candidate_response_time_seconds"]
                    < shifted["candidate_response_time_seconds"] - 1e-12
                ),
                "A_tracking_override_earlier_than_B": bool(
                    a["first_tracking_override_seconds"] is not None
                    and b["first_tracking_override_seconds"] is not None
                    and a["first_tracking_override_seconds"]
                    < b["first_tracking_override_seconds"] - 1e-12
                ),
            },
        }

    return {
        "analysis_type": "read_only_two_stage_gaze_mechanism_diagnostic",
        "source_artifact": str(root.resolve()),
        "approved_rule": (
            "gaze opens a response-observation window; retain reduced assistance "
            "after patient response, otherwise restore assistance when prospective "
            "task risk rises"
        ),
        "sources": sources,
        "scope_limitations": [
            "both frozen events are low-ability challenge_responsive sessions",
            "no paired persistent_low event is present",
            "the retained policies were trained with the superseded immediate target",
        ],
        "conclusion": {
            "old_immediate_positive_action_gate_valid": False,
            "existing_A_demonstrates_gaze_specific_two_stage_control": False,
            "patient_response_mechanism_can_trigger": True,
            "complete_training_authorized": False,
            "smallest_missing_learner_change": (
                "carry the complete 0.50 s challenge and delayed response/recovery "
                "consequence into the action-conditioned Critic target before changing "
                "network topology or launching full training"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ROOT / "two_stage_gaze_reanalysis.json",
    )
    args = parser.parse_args()
    result = analyse(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
