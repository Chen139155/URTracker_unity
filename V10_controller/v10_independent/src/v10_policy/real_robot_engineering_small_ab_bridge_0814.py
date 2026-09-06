"""Unified dispatcher for the pinned engineering-only 10 Hz A/B bridges."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from v10_policy.real_robot_engineering_small_a_bridge_0814 import (
    RealRobotEngineeringSmallABridge0814,
)
from v10_policy.real_robot_engineering_small_b_bridge_0814 import (
    RealRobotEngineeringSmallBBridge0814,
)


class RealRobotEngineeringSmallABBridge0814:
    """Construct the matching isolated bridge after the operator selects A/B."""

    def __new__(
        cls,
        *,
        condition: str,
        task_center_xy_m: Sequence[float],
        task_radius_m: float = 0.08,
        decision_interval_seconds: float = 0.1,
        a_checkpoint: str | Path | None = None,
        b_checkpoint: str | Path | None = None,
    ):
        selected = str(condition).upper()
        if selected == "A":
            return RealRobotEngineeringSmallABridge0814(
                condition="A",
                task_center_xy_m=task_center_xy_m,
                task_radius_m=task_radius_m,
                decision_interval_seconds=decision_interval_seconds,
                a_checkpoint=a_checkpoint,
            )
        if selected == "B":
            return RealRobotEngineeringSmallBBridge0814(
                condition="B",
                task_center_xy_m=task_center_xy_m,
                task_radius_m=task_radius_m,
                decision_interval_seconds=decision_interval_seconds,
                b_checkpoint=b_checkpoint,
            )
        raise ValueError("engineering-small A/B bridge permits only A or B")
