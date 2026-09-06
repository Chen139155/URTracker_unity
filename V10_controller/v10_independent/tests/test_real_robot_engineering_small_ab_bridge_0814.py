from __future__ import annotations

from pathlib import Path

from v10_policy.real_robot_engineering_small_a_bridge_0814 import (
    RealRobotEngineeringSmallABridge0814,
)
from v10_policy.real_robot_engineering_small_ab_bridge_0814 import (
    RealRobotEngineeringSmallABBridge0814,
)
from v10_policy.real_robot_engineering_small_b_bridge_0814 import (
    RealRobotEngineeringSmallBBridge0814,
)


ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_20260814" / "engineering_small_A_10hz.checkpoint.pt"
B = ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_B_20260814" / "engineering_small_B_10hz.checkpoint.pt"


def test_unified_bridge_dispatches_only_to_the_selected_condition() -> None:
    a = RealRobotEngineeringSmallABBridge0814(
        condition="A", task_center_xy_m=(0.60, -0.05), a_checkpoint=A, b_checkpoint=B
    )
    b = RealRobotEngineeringSmallABBridge0814(
        condition="B", task_center_xy_m=(0.60, -0.05), a_checkpoint=A, b_checkpoint=B
    )
    assert isinstance(a, RealRobotEngineeringSmallABridge0814)
    assert isinstance(b, RealRobotEngineeringSmallBBridge0814)
    assert a.observation_dimension == 13
    assert b.observation_dimension == 12


def test_a_decision_exposes_gaze_audit_fields() -> None:
    import numpy as np
    from v10_policy.real_robot_outer_bridge_0811 import RealRobotObservableSample

    bridge = RealRobotEngineeringSmallABBridge0814(
        condition="A", task_center_xy_m=(0.60, -0.05), a_checkpoint=A, b_checkpoint=B
    )
    row = bridge.step(
        RealRobotObservableSample(
            timestamp_s=0.0,
            target_xy_m=np.asarray([0.68, -0.05]),
            endpoint_xy_m=np.asarray([0.67, -0.05]),
            gaze_relative_error=1.2,
            interaction_force_xy_n=np.asarray([1.0, 0.0]),
            robot_command_force_xy_n=np.asarray([2.0, 0.0]),
            current_k_n_per_m=450.0,
        )
    )
    assert row.policy_selected_residual_target is not None
    assert row.reduction_hold_status is not None
    assert row.processed_gaze_present is not None
    assert row.B_fallback_used is not None
    assert row.delayed_fallback_reason is not None
