"""Offline timing and inference validation for the pinned engineering bridge."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_policy.real_robot_engineering_small_b_bridge_0814 import (  # noqa: E402
    ENGINEERING_SMALL_B_CHECKPOINT_SHA256,
    RealRobotEngineeringSmallBBridge0814,
)
from v10_policy.real_robot_outer_bridge_0811 import RealRobotObservableSample  # noqa: E402


CHECKPOINT = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_B_20260814"
    / "engineering_small_B_10hz.checkpoint.pt"
)
REPORT = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_B_20260814"
    / "offline_bridge_validation.json"
)


def run() -> dict:
    bridge = RealRobotEngineeringSmallBBridge0814(
        condition="B",
        task_center_xy_m=(0.60, -0.05),
        b_checkpoint=CHECKPOINT,
    )
    current_k = 450.0
    decisions = []
    for index in range(501):
        timestamp = index / 50.0
        phase = 2.0 * math.pi * timestamp / 8.0
        radial = np.asarray([math.cos(phase), math.sin(phase)])
        target = np.asarray([0.60, -0.05]) + 0.08 * radial
        endpoint = target - 0.01 * radial
        decision = bridge.step(
            RealRobotObservableSample(
                timestamp_s=timestamp,
                target_xy_m=target,
                endpoint_xy_m=endpoint,
                gaze_relative_error=0.0,
                interaction_force_xy_n=np.asarray([1.0, 0.0]),
                robot_command_force_xy_n=np.asarray([2.0, 0.0]),
                current_k_n_per_m=current_k,
            )
        )
        if decision is not None:
            decisions.append((timestamp, decision))
            current_k = float(decision.parameters["K"][0])

    rows = [row for _, row in decisions]
    latencies = np.asarray([row.inference_latency_s for row in rows])
    timestamps = np.asarray([timestamp for timestamp, _ in decisions])
    evidence_indices = [
        row.decision_index
        for row in rows
        if row.block_median_tracking_error_m is not None
    ]
    gates = {
        "checkpoint_hash_pinned": bridge.checkpoint_sha256
        == ENGINEERING_SMALL_B_CHECKPOINT_SHA256,
        "exact_101_decisions_in_ten_seconds": len(decisions) == 101,
        "exact_10hz_decision_grid": bool(
            np.allclose(timestamps, np.arange(101) * 0.1)
        ),
        "exact_half_second_evidence_boundaries": evidence_indices
        == list(range(5, 101, 5)),
        "forty_step_history_filled": int(bridge.history.valid.sum()) == 40,
        "all_outputs_finite": all(
            row.requested_delta_k is not None
            and np.isfinite(row.requested_delta_k)
            and all(np.isfinite(values).all() for values in row.parameters.values())
            for row in rows
        ),
        "all_inference_before_100ms_deadline": bool(np.all(latencies < 0.1)),
        "network_never_updated": bridge.learner is not None
        and bridge.learner.update_count == 2_880,
    }
    result = {
        "scope": "offline only; no Unity, gaze tracker or robot connection",
        "checkpoint": str(CHECKPOINT.resolve()),
        "checkpoint_sha256": bridge.checkpoint_sha256,
        "decision_count": len(decisions),
        "evidence_boundary_indices": evidence_indices,
        "inference_latency_seconds": {
            "median": float(np.median(latencies)),
            "p95": float(np.quantile(latencies, 0.95)),
            "maximum": float(np.max(latencies)),
        },
        "selection_branch_counts": {
            branch: sum(row.selection_branch == branch for row in rows)
            for branch in sorted({row.selection_branch for row in rows})
        },
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    REPORT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result["all_passed"] else 1)
