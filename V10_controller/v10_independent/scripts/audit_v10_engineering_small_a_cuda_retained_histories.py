"""Recompute retained engineering-A decisions with the CUDA runtime."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_policy.real_robot_engineering_small_a_bridge_0814 import (  # noqa: E402
    RealRobotEngineeringSmallABridge0814,
)


CHECKPOINT = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_A_20260814"
    / "engineering_small_A_10hz.checkpoint.pt"
)
TRACE_STEMS = (
    "experiment_data_20260814_175252_180363",
    "experiment_data_20260814_181659_639631",
    "experiment_data_20260814_182705_389052",
)
REPORT = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_A_20260814"
    / "cuda_retained_history_equivalence.json"
)


def _boolean(value: str) -> bool:
    return value.strip().lower() == "true"


def _base_branch(recorded: str, hold_status: str) -> str | None:
    suffixes = {
        "started_reduction": "_reduction_started",
        "interrupted_by_assistance_increase": "_increase_interrupt",
        "restarted_stronger_reduction": "_stronger_reduction_restart",
    }
    if hold_status == "holding_reduction":
        return None
    suffix = suffixes.get(hold_status)
    if suffix is not None and recorded.endswith(suffix):
        return recorded[: -len(suffix)]
    return recorded


def run() -> dict:
    bridge = RealRobotEngineeringSmallABridge0814(
        condition="A",
        task_center_xy_m=(0.60, -0.05),
        a_checkpoint=CHECKPOINT,
    )
    assert bridge.learner is not None
    initial_counts = (bridge.learner.update_count, bridge.learner.delayed_update_count)
    action_differences: list[float] = []
    latencies: list[float] = []
    branch_mismatches = 0
    feasibility_mismatches = 0
    candidate_count_mismatches = 0
    gaze_flag_mismatches = 0
    fallback_mismatches = 0
    rows_by_trace: dict[str, int] = {}

    for stem in TRACE_STEMS:
        path = WORKSPACE / "data_records" / f"{stem}_decision_trace.csv"
        count = 0
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                history = np.asarray(
                    json.loads(row["outer_history_observations_json"]),
                    dtype=np.float32,
                )
                previous = np.asarray(
                    json.loads(row["outer_history_previous_actions_json"]),
                    dtype=np.float32,
                )[:, None]
                valid = np.asarray(
                    json.loads(row["outer_history_valid_json"]),
                    dtype=np.float32,
                )
                current_residual = bridge.impedance_map.stiffness_to_residual(
                    float(row["K_0"])
                )
                started = time.perf_counter()
                decision = bridge.learner.decide(
                    history,
                    previous,
                    valid,
                    mode=TaskMode(row["outer_task_mode"]),
                    current_applied_residual=current_residual,
                    deterministic=True,
                )
                latencies.append(time.perf_counter() - started)
                action_differences.append(
                    abs(
                        decision.selected_residual_target
                        - float(row["outer_policy_selected_residual_target"])
                    )
                )
                expected_branch = _base_branch(
                    row["outer_selection_branch"], row["outer_reduction_hold_status"]
                )
                if expected_branch is not None and decision.selection_branch != expected_branch:
                    branch_mismatches += 1
                if decision.actor_proposal_feasible != _boolean(
                    row["outer_actor_proposal_feasible"]
                ):
                    feasibility_mismatches += 1
                candidate_count_mismatches += int(
                    decision.short_feasible_candidate_count
                    != int(row["outer_short_feasible_candidate_count"])
                    or decision.delayed_feasible_candidate_count
                    != int(row["outer_delayed_feasible_candidate_count"])
                    or decision.causally_beneficial_candidate_count
                    != int(row["outer_causally_beneficial_candidate_count"])
                )
                gaze_flag_mismatches += int(
                    decision.processed_gaze_present
                    != _boolean(row["outer_processed_gaze_present"])
                )
                fallback_mismatches += int(
                    decision.B_fallback_used != _boolean(row["outer_B_fallback_used"])
                    or decision.delayed_fallback_reason
                    != row["outer_delayed_fallback_reason"]
                )
                count += 1
        rows_by_trace[stem] = count

    latency = np.asarray(latencies, dtype=np.float64)
    max_action_difference = float(max(action_differences, default=0.0))
    counts_unchanged = initial_counts == (
        bridge.learner.update_count,
        bridge.learner.delayed_update_count,
    )
    gates = {
        "cuda_loaded": bridge.learner.device.type == "cuda",
        "warmup_completed_before_audit": bridge.inference_warmup_completed,
        "all_retained_rows_recomputed": sum(rows_by_trace.values()) == 1_027,
        "actions_numerically_equivalent": max_action_difference <= 1e-5,
        "branches_exact": branch_mismatches == 0,
        "feasibility_exact": feasibility_mismatches == 0,
        "candidate_counts_exact": candidate_count_mismatches == 0,
        "processed_gaze_flags_exact": gaze_flag_mismatches == 0,
        "fallback_fields_exact": fallback_mismatches == 0,
        "network_never_updated": counts_unchanged,
    }
    result = {
        "scope": "read-only CUDA recomputation of retained real-robot A histories",
        "checkpoint": str(CHECKPOINT.resolve()),
        "device": str(bridge.learner.device),
        "startup_warmup_latency_seconds": bridge.inference_warmup_latency_s,
        "rows_by_trace": rows_by_trace,
        "decision_count": sum(rows_by_trace.values()),
        "inference_latency_seconds": {
            "median": float(np.median(latency)),
            "p95": float(np.quantile(latency, 0.95)),
            "maximum": float(np.max(latency)),
        },
        "maximum_selected_residual_difference": max_action_difference,
        "mismatch_counts": {
            "branch": branch_mismatches,
            "actor_feasibility": feasibility_mismatches,
            "candidate_counts": candidate_count_mismatches,
            "processed_gaze": gaze_flag_mismatches,
            "fallback": fallback_mismatches,
        },
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    REPORT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    output = run()
    print(json.dumps(output, indent=2, ensure_ascii=False))
    raise SystemExit(0 if output["all_passed"] else 1)
