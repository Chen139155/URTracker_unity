"""Persist a no-robot preflight for the formal complete A/B deployment path."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v10_policy.real_robot_formal_complete_ab_bridge_0815 import (  # noqa: E402
    FORMAL_A_CHECKPOINT,
    FORMAL_A_CHECKPOINT_SHA256,
    FORMAL_B_CHECKPOINT,
    FORMAL_B_CHECKPOINT_SHA256,
    RealRobotFormalCompleteABridge0815,
    RealRobotFormalCompleteBBridge0815,
)
from v10_policy.real_robot_outer_bridge_0811 import (  # noqa: E402
    RealRobotObservableSample,
)


OUTPUT = ROOT / "reports" / "V10_REAL_ROBOT_FORMAL_COMPLETE_AB_PREFLIGHT_0815.json"


def _sample(timestamp: float, gaze: float) -> RealRobotObservableSample:
    return RealRobotObservableSample(
        timestamp_s=timestamp,
        target_xy_m=np.asarray([0.68, -0.05]),
        endpoint_xy_m=np.asarray([0.67, -0.05]),
        gaze_relative_error=gaze,
        interaction_force_xy_n=np.asarray([1.0, 0.0]),
        robot_command_force_xy_n=np.asarray([2.0, 0.0]),
        current_k_n_per_m=450.0,
    )


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("formal complete A/B preflight requires CUDA")
    torch.set_num_threads(2)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    a = RealRobotFormalCompleteABridge0815(
        condition="A",
        task_center_xy_m=(0.60, -0.05),
        a_checkpoint=FORMAL_A_CHECKPOINT,
    )
    b = RealRobotFormalCompleteBBridge0815(
        condition="B",
        task_center_xy_m=(0.60, -0.05),
        b_checkpoint=FORMAL_B_CHECKPOINT,
    )
    a_rows = [a.step(_sample(index * 0.1, 0.0)) for index in range(16)]
    b_rows = [b.step(_sample(index * 0.1, 1.5)) for index in range(16)]
    a_actions = [row.requested_delta_k for row in a_rows]
    b_actions = [row.requested_delta_k for row in b_rows]
    startup_a = a_rows[:5]
    startup_b = b_rows[:5]
    gates = {
        "cuda_available": torch.cuda.is_available(),
        "formal_A_exact_hash": a.checkpoint_sha256 == FORMAL_A_CHECKPOINT_SHA256,
        "formal_B_exact_hash": b.checkpoint_sha256 == FORMAL_B_CHECKPOINT_SHA256,
        "formal_A_cuda_warmup_complete": a.inference_warmup_completed is True,
        "formal_B_cuda_warmup_complete": b.inference_warmup_completed is True,
        "ten_hz_decision_period": a.decision_interval_seconds
        == b.decision_interval_seconds
        == 0.1,
        "four_second_history_shapes": a.history.observations.shape == (40, 13)
        and b.history.observations.shape == (40, 12),
        "normal_gaze_A_exactly_matches_B": a_actions == b_actions
        and [row.selection_branch for row in a_rows]
        == [row.selection_branch for row in b_rows],
        "first_five_decisions_neutral": all(
            row.selection_branch == "startup_neutral_evidence_hold"
            and row.requested_delta_k == 0.0
            and row.parameters["K"][0] == 450.0
            for row in (*startup_a, *startup_b)
        ),
        "inference_audit_fields_present": all(
            row.inference_latency_s is not None
            and row.policy_selected_residual_target is not None
            and row.reduction_hold_status is not None
            for row in (*a_rows, *b_rows)
        ),
        "A_gaze_audit_fields_present": all(
            row.processed_gaze_present is not None
            and row.B_fallback_used is not None
            and row.delayed_fallback_reason is not None
            for row in a_rows
        ),
    }
    report = {
        "project": "V10",
        "scope": "no-robot formal complete A/B deployment preflight",
        "created_at": datetime.now().astimezone().isoformat(),
        "robot_connected": False,
        "unity_started": False,
        "A": {
            "checkpoint": str(FORMAL_A_CHECKPOINT.resolve()),
            "checkpoint_sha256": a.checkpoint_sha256,
            "decision_interval_seconds": a.decision_interval_seconds,
            "history_shape": list(a.history.observations.shape),
            "warmup_latency_seconds": a.inference_warmup_latency_s,
            "maximum_inference_latency_seconds": max(
                row.inference_latency_s for row in a_rows
            ),
        },
        "B": {
            "checkpoint": str(FORMAL_B_CHECKPOINT.resolve()),
            "checkpoint_sha256": b.checkpoint_sha256,
            "decision_interval_seconds": b.decision_interval_seconds,
            "history_shape": list(b.history.observations.shape),
            "warmup_latency_seconds": b.inference_warmup_latency_s,
            "maximum_inference_latency_seconds": max(
                row.inference_latency_s for row in b_rows
            ),
        },
        "gates": gates,
        "all_passed": all(gates.values()),
        "runtime_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
