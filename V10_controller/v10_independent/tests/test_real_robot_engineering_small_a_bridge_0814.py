from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from v10_policy.real_robot_engineering_small_a_bridge_0814 import (
    ENGINEERING_SMALL_A_CHECKPOINT_SHA256,
    RealRobotEngineeringSmallABridge0814,
)
from v10_policy.real_robot_engineering_small_b_bridge_0814 import (
    RealRobotEngineeringSmallBBridge0814,
)
from v10_policy.real_robot_outer_bridge_0811 import RealRobotObservableSample


ROOT = Path(__file__).resolve().parents[1]
A_CHECKPOINT = ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_20260814" / "engineering_small_A_10hz.checkpoint.pt"
B_CHECKPOINT = ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_B_20260814" / "engineering_small_B_10hz.checkpoint.pt"


def _sample(timestamp: float, gaze: float = 0.0) -> RealRobotObservableSample:
    return RealRobotObservableSample(
        timestamp_s=timestamp,
        target_xy_m=np.asarray([0.68, -0.05]),
        endpoint_xy_m=np.asarray([0.67, -0.05]),
        gaze_relative_error=gaze,
        interaction_force_xy_n=np.asarray([1.0, 0.0]),
        robot_command_force_xy_n=np.asarray([2.0, 0.0]),
        current_k_n_per_m=450.0,
    )


def _a() -> RealRobotEngineeringSmallABridge0814:
    return RealRobotEngineeringSmallABridge0814(
        condition="A", task_center_xy_m=(0.60, -0.05), a_checkpoint=A_CHECKPOINT
    )


def _b() -> RealRobotEngineeringSmallBBridge0814:
    return RealRobotEngineeringSmallBBridge0814(
        condition="B", task_center_xy_m=(0.60, -0.05), b_checkpoint=B_CHECKPOINT
    )


def test_engineering_a_loads_pinned_13d_checkpoint() -> None:
    bridge = _a()
    assert bridge.checkpoint_sha256 == ENGINEERING_SMALL_A_CHECKPOINT_SHA256
    assert bridge.history.observations.shape == (40, 13)
    assert bridge.decision_interval_seconds == 0.1
    assert bridge.learner is not None and bridge.learner.device.type == "cuda"
    assert bridge.inference_warmup_completed is True
    assert bridge.inference_warmup_latency_s > 0.0


def test_normal_gaze_engineering_a_exactly_preserves_b_actions() -> None:
    a = _a()
    b = _b()
    a_rows = [a.step(_sample(index * 0.1, 0.0)) for index in range(16)]
    b_rows = [b.step(_sample(index * 0.1, 2.0)) for index in range(16)]
    np.testing.assert_array_equal(
        [row.requested_delta_k for row in a_rows],
        [row.requested_delta_k for row in b_rows],
    )
    assert [row.selection_branch for row in a_rows] == [
        row.selection_branch for row in b_rows
    ]
    assert [row.actor_proposal_feasible for row in a_rows] == [
        row.actor_proposal_feasible for row in b_rows
    ]
    assert "e_c_relative" in a_rows[-1].raw_observation
    assert "e_c_relative" not in b_rows[-1].raw_observation
    assert all(
        row.selection_branch == "startup_neutral_evidence_hold"
        and row.requested_delta_k == 0.0
        for row in a_rows[:5]
    )


def test_engineering_a_runs_10hz_with_finite_latency() -> None:
    bridge = _a()
    rows = []
    for index in range(51):
        row = bridge.step(_sample(index * 0.02, 1.2))
        if row is not None:
            rows.append(row)
    assert len(rows) == 11
    assert all(np.isfinite(row.inference_latency_s) for row in rows)
    assert max(row.inference_latency_s for row in rows) < 0.1


def test_engineering_a_warmup_is_read_only_and_required_before_decisions() -> None:
    bridge = _a()
    assert bridge.learner is not None
    module_names = (
        "actor",
        "tracking_critics",
        "therapeutic_critics",
        "delayed_feasibility_critics",
    )
    before = {
        f"{module_name}.{name}": value.detach().clone()
        for module_name in module_names
        for name, value in getattr(bridge.learner, module_name).state_dict().items()
    }
    counts = (bridge.learner.update_count, bridge.learner.delayed_update_count)
    history_before = bridge.history.snapshot()
    bridge._warmup_frozen_policy()
    after = {
        f"{module_name}.{name}": value.detach()
        for module_name in module_names
        for name, value in getattr(bridge.learner, module_name).state_dict().items()
    }
    assert before.keys() == after.keys()
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert (bridge.learner.update_count, bridge.learner.delayed_update_count) == counts
    for left, right in zip(history_before, bridge.history.snapshot()):
        np.testing.assert_array_equal(left, right)

    bridge.inference_warmup_completed = False
    with pytest.raises(RuntimeError, match="warmup must finish"):
        bridge.step(_sample(0.0))
