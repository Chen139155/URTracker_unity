from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from v10_policy.real_robot_formal_complete_ab_bridge_0815 import (
    FORMAL_A_CHECKPOINT,
    FORMAL_A_CHECKPOINT_SHA256,
    FORMAL_B_CHECKPOINT,
    FORMAL_B_CHECKPOINT_SHA256,
    RealRobotFormalCompleteABBridge0815,
    RealRobotFormalCompleteABridge0815,
    RealRobotFormalCompleteBBridge0815,
)
from v10_policy.real_robot_outer_bridge_0811 import (
    RealRobotObservableSample,
    RealRobotOuterBridge0811,
)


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


def _a() -> RealRobotFormalCompleteABridge0815:
    return RealRobotFormalCompleteABridge0815(
        condition="A",
        task_center_xy_m=(0.60, -0.05),
        a_checkpoint=FORMAL_A_CHECKPOINT,
    )


def _b() -> RealRobotFormalCompleteBBridge0815:
    return RealRobotFormalCompleteBBridge0815(
        condition="B",
        task_center_xy_m=(0.60, -0.05),
        b_checkpoint=FORMAL_B_CHECKPOINT,
    )


def test_formal_dispatch_uses_complete_ab_and_preserves_cd() -> None:
    a = RealRobotFormalCompleteABBridge0815(
        condition="A",
        task_center_xy_m=(0.60, -0.05),
        a_checkpoint=FORMAL_A_CHECKPOINT,
        b_checkpoint=FORMAL_B_CHECKPOINT,
    )
    b = RealRobotFormalCompleteABBridge0815(
        condition="B",
        task_center_xy_m=(0.60, -0.05),
        a_checkpoint=FORMAL_A_CHECKPOINT,
        b_checkpoint=FORMAL_B_CHECKPOINT,
    )
    c = RealRobotFormalCompleteABBridge0815(
        condition="C", task_center_xy_m=(0.60, -0.05)
    )
    d = RealRobotFormalCompleteABBridge0815(
        condition="D", task_center_xy_m=(0.60, -0.05)
    )
    assert isinstance(a, RealRobotFormalCompleteABridge0815)
    assert isinstance(b, RealRobotFormalCompleteBBridge0815)
    assert type(c) is RealRobotOuterBridge0811
    assert type(d) is RealRobotOuterBridge0811
    assert c.decision_interval_seconds == 0.5
    assert d.decision_interval_seconds == 0.5


def test_formal_ab_load_exact_accepted_hashes_and_runtime_contract() -> None:
    a = _a()
    b = _b()
    assert a.checkpoint_sha256 == FORMAL_A_CHECKPOINT_SHA256
    assert b.checkpoint_sha256 == FORMAL_B_CHECKPOINT_SHA256
    assert a.decision_interval_seconds == 0.1
    assert b.decision_interval_seconds == 0.1
    assert a.history.observations.shape == (40, 13)
    assert b.history.observations.shape == (40, 12)
    assert a.inference_warmup_completed is True
    assert b.inference_warmup_completed is True
    assert a.learner is not None and a.learner.device.type == "cuda"
    assert b.learner is not None and b.learner.device.type == "cuda"


def test_formal_normal_gaze_a_preserves_b_and_startup_hold() -> None:
    a = _a()
    b = _b()
    a_rows = [a.step(_sample(index * 0.1, 0.0)) for index in range(16)]
    b_rows = [b.step(_sample(index * 0.1, 1.5)) for index in range(16)]
    np.testing.assert_array_equal(
        [row.requested_delta_k for row in a_rows],
        [row.requested_delta_k for row in b_rows],
    )
    assert [row.selection_branch for row in a_rows] == [
        row.selection_branch for row in b_rows
    ]
    assert all(
        row.selection_branch == "startup_neutral_evidence_hold"
        and row.requested_delta_k == 0.0
        and row.parameters["K"][0] == 450.0
        for row in a_rows[:5]
    )


def test_formal_bridge_rejects_nonaccepted_checkpoint_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="accepted complete checkpoint path"):
        RealRobotFormalCompleteBBridge0815(
            condition="B",
            task_center_xy_m=(0.60, -0.05),
            b_checkpoint=tmp_path / "other.pt",
        )
