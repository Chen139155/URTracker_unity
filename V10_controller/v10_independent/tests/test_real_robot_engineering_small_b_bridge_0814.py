from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from v10_policy.real_robot_engineering_small_b_bridge_0814 import (
    ENGINEERING_SMALL_B_CHECKPOINT_SHA256,
    RealRobotEngineeringSmallBBridge0814,
)
from v10_policy.real_robot_outer_bridge_0811 import RealRobotObservableSample


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_B_20260814"
    / "engineering_small_B_10hz.checkpoint.pt"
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


def _bridge() -> RealRobotEngineeringSmallBBridge0814:
    return RealRobotEngineeringSmallBBridge0814(
        condition="B",
        task_center_xy_m=(0.60, -0.05),
        b_checkpoint=CHECKPOINT,
    )


def test_engineering_bridge_loads_only_pinned_10hz_checkpoint() -> None:
    bridge = _bridge()
    assert bridge.checkpoint_sha256 == ENGINEERING_SMALL_B_CHECKPOINT_SHA256
    assert bridge.decision_interval_seconds == 0.1
    assert bridge.history.observations.shape == (40, 12)
    assert bridge.learner is not None and bridge.learner.update_count == 2_880
    assert bridge.learner.device.type == "cuda"
    assert bridge.inference_warmup_completed is True
    assert bridge.inference_warmup_latency_s > 0.0


def test_engineering_b_warmup_is_read_only_and_required_before_decisions() -> None:
    bridge = _bridge()
    assert bridge.learner is not None
    before = {
        f"{module_name}.{name}": value.detach().clone()
        for module_name in ("actor", "tracking_critics", "therapeutic_critics")
        for name, value in getattr(bridge.learner, module_name).state_dict().items()
    }
    update_count = bridge.learner.update_count
    history_before = bridge.history.snapshot()
    bridge._warmup_frozen_policy()
    after = {
        f"{module_name}.{name}": value.detach()
        for module_name in ("actor", "tracking_critics", "therapeutic_critics")
        for name, value in getattr(bridge.learner, module_name).state_dict().items()
    }
    assert before.keys() == after.keys()
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert bridge.learner.update_count == update_count
    for left, right in zip(history_before, bridge.history.snapshot()):
        np.testing.assert_array_equal(left, right)

    bridge.inference_warmup_completed = False
    with pytest.raises(RuntimeError, match="warmup must finish"):
        bridge.step(_sample(0.0))


def test_engineering_bridge_decides_at_10hz_and_modes_at_half_second() -> None:
    bridge = _bridge()
    decisions = []
    for index in range(51):
        decision = bridge.step(_sample(index * 0.02))
        if decision is not None:
            decisions.append(decision)
    assert [row.decision_index for row in decisions] == list(range(11))
    assert all(row.mode == "recovery" for row in decisions[:5])
    assert all(
        row.selection_branch == "startup_neutral_evidence_hold"
        and row.requested_delta_k == 0.0
        and row.parameters is not None
        and row.parameters["K"][0] == 450.0
        for row in decisions[:5]
    )
    assert decisions[5].mode == "confirm"
    assert all(row.mode == "confirm" for row in decisions[5:10])
    assert decisions[10].mode == "therapy"
    assert decisions[5].block_median_tracking_error_m is not None
    assert decisions[10].block_median_tracking_error_m is not None
    assert all(
        row.block_median_tracking_error_m is None
        for row in decisions
        if row.decision_index not in (5, 10)
    )


def test_engineering_bridge_enters_recovery_after_unqualified_startup_block() -> None:
    bridge = _bridge()
    decisions = []
    for index in range(26):
        sample = _sample(index * 0.02)
        sample = RealRobotObservableSample(
            timestamp_s=sample.timestamp_s,
            target_xy_m=sample.target_xy_m,
            endpoint_xy_m=np.asarray([0.64, -0.05]),
            gaze_relative_error=sample.gaze_relative_error,
            interaction_force_xy_n=sample.interaction_force_xy_n,
            robot_command_force_xy_n=sample.robot_command_force_xy_n,
            current_k_n_per_m=sample.current_k_n_per_m,
        )
        decision = bridge.step(sample)
        if decision is not None:
            decisions.append(decision)

    assert len(decisions) == 6
    assert all(row.requested_delta_k == 0.0 for row in decisions[:5])
    assert decisions[5].block_median_tracking_error_m is not None
    assert decisions[5].block_median_tracking_error_m > 0.020
    assert decisions[5].mode == "recovery"
    assert decisions[5].selection_branch == "measured_recovery"
    assert decisions[5].requested_delta_k == 0.5


def test_engineering_b_is_gaze_invariant_and_preserves_requested_history() -> None:
    low = _bridge()
    high = _bridge()
    low_rows = [low.step(_sample(index * 0.1, 0.0)) for index in range(3)]
    high_rows = [high.step(_sample(index * 0.1, 2.0)) for index in range(3)]
    assert [row.requested_delta_k for row in low_rows] == [
        row.requested_delta_k for row in high_rows
    ]
    assert low_rows[-1].history_previous_actions is not None
    assert low_rows[-2].requested_normalized_action is not None
    np.testing.assert_allclose(
        low_rows[-1].history_previous_actions[-1],
        low_rows[-2].requested_normalized_action,
    )
    assert "e_c_relative" not in low_rows[-1].raw_observation
