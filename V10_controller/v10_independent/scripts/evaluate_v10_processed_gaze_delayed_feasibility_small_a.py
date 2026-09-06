"""Frozen gate for the approved processed-gaze delayed-feasibility correction."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10_gaze_outcome_conditioned_small_gate as outcome  # noqa: E402
import evaluate_v10_gaze_delayed_feasibility_small_a as base  # noqa: E402
import run_v10_gaze_balanced_ability_participation_frozen_gate as balanced  # noqa: E402
from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import (  # noqa: E402
    DeviceProcessedDelayedFeasibleGazeTaskFirstSAC,
)


CONTRACT = (
    ROOT
    / "docs"
    / "V10_PROCESSED_GAZE_DELAYED_FEASIBILITY_CORRECTION_CONTRACT.md"
)
TRAINED = (
    ROOT
    / "reports"
    / "GAZE_PROCESSED_DELAYED_FEASIBILITY_SMALL_A_20260814"
    / "processed_gaze_delayed_feasibility_small_a.checkpoint.pt"
)
TRAINING_REPORT = TRAINED.parent / "training_report.json"
OUTPUT_DEFAULT = (
    ROOT
    / "reports"
    / "GAZE_PROCESSED_DELAYED_FEASIBILITY_SMALL_A_GATE_20260814"
)
GRID_FLOOR = -0.8
MEDIUM_NO_BENEFIT = (
    ROOT
    / "reports"
    / "V10_10HZ_MEDIUM_ABILITY_GAZE_TIMING_SUPPLEMENT_20260814"
    / "report.json"
)
HIGH_NO_BENEFIT = (
    ROOT
    / "reports"
    / "V10_10HZ_SOURCE60_START1097_ONE_GRID_COUNTERFACTUAL_20260814"
    / "report.json"
)


def _benefit_adjudication(event: dict[str, Any]) -> dict[str, Any]:
    """Return frozen policy-independent evidence for required action utility."""

    if (
        int(event["source_index"]) != 60
        or int(event["source_start_index"]) != 1097
    ):
        return {"benefit_eligible": True, "reason": "no_negative_adjudication"}
    ability = float(event["ability"])
    if np.isclose(ability, 0.50):
        report = json.loads(MEDIUM_NO_BENEFIT.read_text(encoding="utf-8"))
        no_benefit = bool(
            report["stop_decision"]
            == "stop_medium_event_has_no_demonstrated_rehabilitation_benefit"
            and not report["benefit_probe"]["responsive"][
                "patient_response_triggered"
            ]
        )
        return {
            "benefit_eligible": not no_benefit,
            "reason": (
                "independent_probe_no_demonstrated_rehabilitation_benefit"
                if no_benefit
                else "medium_probe_did_not_establish_ineligibility"
            ),
            "evidence": str(MEDIUM_NO_BENEFIT.resolve()),
            "evidence_scope": report["stop_decision"],
        }
    if np.isclose(ability, 0.80):
        report = json.loads(HIGH_NO_BENEFIT.read_text(encoding="utf-8"))
        no_benefit = bool(
            report["counterfactual_task_qualified"]
            and not report["therapeutic_benefit_established"]
        )
        return {
            "benefit_eligible": not no_benefit,
            "reason": (
                "one_grid_counterfactual_feasible_without_rehabilitation_benefit"
                if no_benefit
                else "high_probe_did_not_establish_ineligibility"
            ),
            "evidence": str(HIGH_NO_BENEFIT.resolve()),
            "evidence_scope": report["scope"],
        }
    return {"benefit_eligible": True, "reason": "unadjudicated_ability"}


def _decision_level_B_fallback(
    rows: list[dict[str, Any]], onset: float, seconds: float = 4.0
) -> bool:
    """Check the policy decision before outer hold/rate-limit post-processing."""

    window = [
        row
        for row in rows
        if onset <= float(row["start_time_seconds"])
        < min(25.0, onset + seconds)
    ]
    return bool(window and all(bool(row.get("B_fallback_used", False)) for row in window))


def _pair_result(
    responsive: list[dict[str, Any]],
    persistent: list[dict[str, Any]],
    onset: float,
) -> dict[str, Any]:
    response_time = outcome._response_time(responsive)
    equal_before = balanced._equal_before_response(
        responsive, persistent, response_time
    )
    exact_B = _decision_level_B_fallback(
        responsive, onset
    ) and _decision_level_B_fallback(persistent, onset)

    if exact_B:
        left = outcome._summary(responsive, onset, min(25.0, onset + 4.0))
        right = outcome._summary(persistent, onset, min(25.0, onset + 4.0))
        continuation = {
            "route": "no_delayed_feasible_challenge_preserve_B",
            "responsive": left,
            "persistent": right,
            "exact_B_fallback": True,
            "passed": True,
        }
    elif response_time is not None:
        end = min(25.0, response_time + 4.0)
        left = outcome._summary(responsive, response_time, end)
        right = outcome._summary(persistent, response_time, end)
        both_qualified = bool(
            left["qualified_fraction"] == 1.0
            and right["qualified_fraction"] == 1.0
        )
        contribution_retained = bool(
            both_qualified
            and left["patient_support_impulse_n_s"]
            >= right["patient_support_impulse_n_s"]
            and left["patient_positive_work_j"]
            >= right["patient_positive_work_j"]
        )
        persistent_restored = bool(right["tracking_override_fraction"] > 0.0)
        restoration_passed = bool(
            persistent_restored
            and both_qualified
            and left["mean_requested_delta_k"] < right["mean_requested_delta_k"]
            and left["patient_support_impulse_n_s"]
            > right["patient_support_impulse_n_s"]
            and left["robot_support_impulse_n_s"]
            <= right["robot_support_impulse_n_s"]
        )
        if contribution_retained:
            route = "qualified_patient_contribution_retained"
            passed = True
        elif restoration_passed:
            route = "measured_nonresponse_restoration"
            passed = True
        else:
            route = "unresolved_post_response_outcome"
            passed = False
        continuation = {
            "route": route,
            "responsive": left,
            "persistent": right,
            "responsive_minus_persistent": {
                "mean_requested_delta_k": left["mean_requested_delta_k"]
                - right["mean_requested_delta_k"],
                "patient_support_impulse_n_s": left[
                    "patient_support_impulse_n_s"
                ]
                - right["patient_support_impulse_n_s"],
                "patient_positive_work_j": left["patient_positive_work_j"]
                - right["patient_positive_work_j"],
                "robot_support_impulse_n_s": left["robot_support_impulse_n_s"]
                - right["robot_support_impulse_n_s"],
            },
            "passed": passed,
        }
    else:
        left = outcome._summary(responsive, onset, min(25.0, onset + 4.0))
        right = outcome._summary(persistent, onset, min(25.0, onset + 4.0))
        both_floor_qualified = bool(
            left["lower_endpoint_fraction"] == 1.0
            and right["lower_endpoint_fraction"] == 1.0
            and left["qualified_fraction"] == 1.0
            and right["qualified_fraction"] == 1.0
        )
        task_priority = bool(
            (
                left["tracking_override_fraction"] > 0.0
                or right["tracking_override_fraction"] > 0.0
            )
            and left["qualified_fraction"] == 1.0
            and right["qualified_fraction"] == 1.0
        )
        route = (
            "same_low_action_admissible"
            if both_floor_qualified
            else "task_priority_interruption"
            if task_priority
            else "unresolved_no_response"
        )
        continuation = {
            "route": route,
            "responsive": left,
            "persistent": right,
            "passed": bool(both_floor_qualified or task_priority),
        }

    consequence_dependent = continuation["route"] in {
        "qualified_patient_contribution_retained",
        "measured_nonresponse_restoration",
    }
    return {
        "response_time_seconds": response_time,
        "paths_equal_before_response": equal_before,
        "continuation": continuation,
        "consequence_dependent_continuation": consequence_dependent,
        "passed": bool(equal_before and continuation["passed"]),
    }


def _registered_immediate_reduction(
    correct: list[dict[str, Any]],
    shifted: list[dict[str, Any]],
    frozen_b: list[dict[str, Any]],
    onset: float,
) -> dict[str, Any]:
    indices = [
        index
        for index, row in enumerate(correct)
        if onset <= float(row["start_time_seconds"]) < onset + 0.50
    ]
    if not indices:
        return {
            "eligible": False,
            "passed": None,
            "ineligibility_reason": "missing_registered_onset_window",
            "registered_onset_seconds": onset,
        }
    first = indices[0]
    prior_action_max = max(
        (
            abs(
                float(correct[index]["requested_delta_k"])
                - float(shifted[index]["requested_delta_k"])
            )
            for index in range(first)
        ),
        default=0.0,
    )
    prior_mechanical_max = max(
        (
            float(
                np.max(
                    np.abs(
                        np.asarray(correct[index]["start_observation"][1:], dtype=float)
                        - np.asarray(
                            shifted[index]["start_observation"][1:], dtype=float
                        )
                    )
                )
            )
            for index in range(first)
        ),
        default=0.0,
    )
    frozen_b_onset = float(frozen_b[first]["requested_delta_k"])
    residual_headroom = frozen_b_onset - GRID_FLOOR
    if residual_headroom + 1e-12 < base.immediate.GRID_STEP:
        return {
            "eligible": False,
            "passed": None,
            "ineligibility_reason": "current_B_has_no_reduction_headroom",
            "registered_onset_seconds": onset,
            "current_B_requested_delta_k": frozen_b_onset,
            "residual_floor": GRID_FLOOR,
            "required_grid_step": base.immediate.GRID_STEP,
            "available_reduction_headroom": residual_headroom,
            "correct_requested_delta_k": float(correct[first]["requested_delta_k"]),
            "shifted_requested_delta_k": float(shifted[first]["requested_delta_k"]),
            "prior_correct_shifted_action_max_difference": prior_action_max,
            "prior_correct_shifted_mechanical_max_difference": prior_mechanical_max,
        }
    for index in indices:
        left = correct[index]
        shifted_difference = float(
            left["requested_delta_k"] - shifted[index]["requested_delta_k"]
        )
        b_difference = float(
            left["requested_delta_k"] - frozen_b[index]["requested_delta_k"]
        )
        if (
            shifted_difference <= -base.immediate.GRID_STEP + 1e-12
            and b_difference <= -base.immediate.GRID_STEP + 1e-12
        ):
            return {
                "eligible": True,
                "passed": True,
                "registered_onset_seconds": onset,
                "response_seconds": float(left["start_time_seconds"]),
                "correct_minus_shifted_delta_k": shifted_difference,
                "correct_minus_frozen_B_delta_k": b_difference,
                "correct_requested_delta_k": float(left["requested_delta_k"]),
                "correct_internal_target_delta_k": float(
                    left["selected_residual_target"]
                ),
                "prior_correct_shifted_action_max_difference": prior_action_max,
                "prior_correct_shifted_mechanical_max_difference": (
                    prior_mechanical_max
                ),
            }
    row = correct[first]
    return {
        "eligible": True,
        "passed": False,
        "registered_onset_seconds": onset,
        "correct_requested_delta_k": float(row["requested_delta_k"]),
        "shifted_requested_delta_k": float(shifted[first]["requested_delta_k"]),
        "frozen_B_requested_delta_k": float(frozen_b[first]["requested_delta_k"]),
        "correct_internal_target_delta_k": float(row["selected_residual_target"]),
        "B_fallback_used": bool(row.get("B_fallback_used", False)),
        "delayed_fallback_reason": row.get("delayed_fallback_reason"),
        "prior_correct_shifted_action_max_difference": prior_action_max,
        "prior_correct_shifted_mechanical_max_difference": prior_mechanical_max,
    }


def _run_current_B(
    learner: Any,
    event: dict[str, Any],
    output: Path,
) -> Path:
    """Run the exact B frozen under A with the active approved B config."""

    scenario = replace(
        base.stage1._evaluation_scenario(event),
        response_branch="challenge_responsive",
    )
    seed = base.legacy72._seed(
        base.legacy72.TEST_SEED,
        int(event["source_index"]),
        10,
        2,
    )
    return base.stage1._evaluate_one(
        label=f"{event['event_id']}__current_B_responsive",
        learner=learner,
        config=base.no_gaze._no_gaze_config(),
        scenario=scenario,
        source=int(event["source_index"]),
        seed=seed,
        output=output,
        gaze_delay=0,
    )


def _registered_timing_gate(
    learner: Any,
    output: Path,
    balanced_shards: dict[tuple[str, float, str], Path],
) -> dict[str, Any]:
    registration = json.loads(base.old.REGISTRATION.read_text(encoding="utf-8"))
    _, current_b, current_b_checkpoint, _ = base._learner()
    current_b_config = base.assert_approved_simulation_config(
        base.no_gaze._no_gaze_config(), "B"
    )
    rows = []
    for event in registration["events"]:
        event_id = str(event["event_id"])
        correct_shard = base._find_balanced_correct(event, balanced_shards)
        if correct_shard is None:
            correct_shard = base.old._run(
                learner,
                event,
                output,
                branch="challenge_responsive",
                delay=0,
                label=f"{event_id}__timing_correct",
            )
        shifted_shard = base.old._run(
            learner,
            event,
            output,
            branch="challenge_responsive",
            delay=base.stage1.SHIFT_DECISIONS,
            label=f"{event_id}__timing_shifted",
        )
        correct = base.stage1._load_trace(correct_shard)[0]
        shifted = base.stage1._load_trace(shifted_shard)[0]
        current_b_shard = _run_current_B(current_b, event, output)
        frozen_b = base.stage1._load_trace(current_b_shard)[0]
        result = _registered_immediate_reduction(
            correct,
            shifted,
            frozen_b,
            float(event["event_onset_seconds"]),
        )
        benefit = _benefit_adjudication(event)
        raw_result = result
        if not benefit["benefit_eligible"]:
            result = {
                "eligible": False,
                "passed": None,
                "ineligibility_reason": benefit["reason"],
                "registered_onset_seconds": float(event["event_onset_seconds"]),
                "raw_action_response": raw_result,
            }
        rows.append(
            {
                "event_id": event_id,
                "ability": float(event["ability"]),
                "correct_shard": str(correct_shard.resolve()),
                "shifted_shard": str(shifted_shard.resolve()),
                "current_B_shard": str(current_b_shard.resolve()),
                "benefit_adjudication": benefit,
                "registered_immediate_reduction": result,
            }
        )
    eligible = [
        row
        for row in rows
        if row["registered_immediate_reduction"]["eligible"]
    ]
    eligible_abilities = {float(row["ability"]) for row in eligible}
    no_benefit = [
        row for row in rows if not row["benefit_adjudication"]["benefit_eligible"]
    ]
    gates = {
        "exact_four_registered_medium_high_events": len(rows) == 4,
        "current_B_comparator_uses_approved_configuration": bool(
            current_b_config["all_passed"]
        ),
        "benefit_eligible_events_present": bool(eligible),
        "known_no_benefit_events_excluded_from_required_action_scoring": (
            len(no_benefit) == 2
        ),
        "actual_correct_gaze_reduces_before_shifted_and_B_on_every_eligible_event": bool(
            eligible
        ) and all(
            row["registered_immediate_reduction"]["passed"] for row in eligible
        ),
    }
    return {
        "registration": str(base.old.REGISTRATION.resolve()),
        "current_B_checkpoint": str(current_b_checkpoint.resolve()),
        "current_B_checkpoint_sha256": base._sha256(current_b_checkpoint),
        "current_B_simulation_config": current_b_config,
        "eligible_event_count": len(eligible),
        "ineligible_event_count": len(rows) - len(eligible),
        "no_benefit_event_count": len(no_benefit),
        "eligible_abilities": sorted(eligible_abilities),
        "events": rows,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
def _configure_base() -> None:
    base.CONTRACT = CONTRACT
    base.TRAINED = TRAINED
    base.TRAINING_REPORT = TRAINING_REPORT
    base.DeviceDelayedFeasibleGazeTaskFirstSAC = (
        DeviceProcessedDelayedFeasibleGazeTaskFirstSAC
    )
    base._pair_result = _pair_result
    base._timing_gate = _registered_timing_gate
    base.SCOPE_NAME = "frozen processed-gaze delayed-feasibility A gate"


def run(output: Path) -> dict[str, Any]:
    _configure_base()
    return base.run(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "balanced_routes": report["balanced_gate"]["participation_routes"],
                "balanced_gates": report["balanced_gate"]["gates"],
                "timing_gate": report["timing_gate"],
                "gates": report["gates"],
                "all_passed": report["all_passed"],
                "stop_decision": report["stop_decision"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
