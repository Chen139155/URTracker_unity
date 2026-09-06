from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _learner():
    import train_v10_final_balanced_72_level_no_gaze as no_gaze
    from v10_bridge.action_contract import ActionContract
    from v10_candidates.device_continuous_task_first_sac import (
        DeviceContinuousTaskFirstSAC,
    )
    from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import (
        DeviceProcessedDelayedFeasibleGazeTaskFirstSAC,
    )

    contract = ActionContract(no_gaze._no_gaze_config().action_profile)
    b = DeviceContinuousTaskFirstSAC(
        12,
        action_contract=contract,
        seed=83,
        gamma=0.99,
        hidden_dim=48,
        device="cpu",
    )
    a = DeviceProcessedDelayedFeasibleGazeTaskFirstSAC(
        base_training_state=b.state_dict(),
        action_contract=contract,
        seed=83,
        gamma=0.99**40,
        hidden_dim=48,
        adapter_hidden_dim=16,
        delayed_hidden_dim=16,
        device="cpu",
    )
    return b, a


def test_raw_normal_gaze_cannot_change_processed_delayed_critic_output():
    from v10_candidates.continuous_task_first_sac import _critic_last_values

    _, learner = _learner()
    rng = np.random.default_rng(1)
    mechanics = rng.normal(size=(1, 40, 12)).astype(np.float32)
    first = np.concatenate(
        (np.zeros((1, 40, 1), dtype=np.float32), mechanics), axis=2
    )
    second = first.copy()
    second[..., 0] = 0.34
    previous = torch.zeros((1, 40, 1))
    valid = torch.ones((1, 40))
    action = torch.zeros((1, 1))
    with torch.no_grad():
        a = _critic_last_values(
            learner.delayed_feasibility_critics,
            torch.tensor(first),
            previous,
            valid,
            action,
        )
        b = _critic_last_values(
            learner.delayed_feasibility_critics,
            torch.tensor(second),
            previous,
            valid,
            action,
        )
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])


def test_processed_gaze_is_causal_and_has_no_raw_bypass():
    _, learner = _learner()
    critic = learner.delayed_feasibility_critics
    observations = torch.zeros((1, 40, 13))
    observations[:, 25:, 0] = 1.2
    processed = critic.processed_observations(observations)
    assert torch.count_nonzero(processed[:, :25, -1]) == 0
    assert torch.count_nonzero(processed[:, 29:, -1]) > 0
    changed_raw = observations.clone()
    changed_raw[:, :20, 0] = 0.34
    assert torch.equal(
        processed,
        critic.processed_observations(changed_raw),
    )


def test_update_changes_only_new_processed_delayed_critics():
    from v10_candidates.continuous_task_first import TaskMode
    from v10_candidates.continuous_task_first_sac import (
        ContinuousTaskFirstBatch,
        MODE_TO_INDEX,
    )

    _, learner = _learner()
    parent_before = copy.deepcopy(learner.frozen_parent_states())
    delayed_before = copy.deepcopy(learner.delayed_feasibility_critics.state_dict())
    rng = np.random.default_rng(2)
    n = 18
    observations = rng.normal(size=(n, 40, 13)).astype(np.float32)
    previous = rng.uniform(-1, 1, size=(n, 40, 1)).astype(np.float32)
    valid = np.ones((n, 40), dtype=np.float32)
    actions = rng.uniform(-1, 1, size=(n, 1)).astype(np.float32)
    modes = np.full(n, MODE_TO_INDEX[TaskMode.THERAPY], dtype=np.int64)
    batch = ContinuousTaskFirstBatch(
        observations=observations,
        previous_actions=previous,
        valid=valid,
        actions=actions,
        current_applied_actions=np.zeros((n, 1), dtype=np.float32),
        next_observations=observations.copy(),
        next_previous_actions=previous.copy(),
        next_valid=valid.copy(),
        next_applied_actions=np.zeros((n, 1), dtype=np.float32),
        tracking_signed_margins=rng.normal(size=n).astype(np.float32),
        therapeutic_rewards=np.zeros(n, dtype=np.float32),
        modes=modes,
        next_modes=modes.copy(),
        terminated=np.zeros(n, dtype=np.float32),
        cell_keys=tuple("test" for _ in range(n)),
    )
    result = learner.update_delayed_feasibility(batch)
    assert result.all_finite
    for section, values in parent_before.items():
        for name, tensor in values.items():
            assert torch.equal(tensor, learner.frozen_parent_states()[section][name])
    assert any(
        not torch.equal(delayed_before[name], value)
        for name, value in learner.delayed_feasibility_critics.state_dict().items()
    )


def test_decision_level_B_fallback_ignores_outer_hold_value():
    from evaluate_v10_processed_gaze_delayed_feasibility_small_a import (
        _decision_level_B_fallback,
    )

    rows = [
        {
            "start_time_seconds": 1.0 + 0.1 * index,
            "B_fallback_used": True,
            "base_B_residual_target": -0.2,
            "requested_delta_k": 0.8 - 0.1 * index,
        }
        for index in range(40)
    ]
    assert _decision_level_B_fallback(rows, 1.0)
    rows[17]["B_fallback_used"] = False
    assert not _decision_level_B_fallback(rows, 1.0)


def _timing_rows(action: float) -> list[dict]:
    return [
        {
            "start_time_seconds": 1.0 + 0.1 * index,
            "requested_delta_k": action,
            "selected_residual_target": action,
            "B_fallback_used": True,
            "delayed_fallback_reason": "test",
            "start_observation": [0.0, 0.0],
        }
        for index in range(10)
    ]


def test_registered_timing_marks_floor_B_ineligible_instead_of_failed():
    from evaluate_v10_processed_gaze_delayed_feasibility_small_a import (
        _registered_immediate_reduction,
    )

    result = _registered_immediate_reduction(
        _timing_rows(-0.8),
        _timing_rows(-0.8),
        _timing_rows(-0.8),
        1.0,
    )
    assert not result["eligible"]
    assert result["passed"] is None
    assert result["ineligibility_reason"] == "current_B_has_no_reduction_headroom"


def test_registered_timing_requires_one_grid_reduction_when_B_has_headroom():
    from evaluate_v10_processed_gaze_delayed_feasibility_small_a import (
        _registered_immediate_reduction,
    )

    correct = _timing_rows(-0.55)
    shifted = _timing_rows(-0.50)
    frozen_b = _timing_rows(-0.50)
    result = _registered_immediate_reduction(correct, shifted, frozen_b, 1.0)
    assert result["eligible"]
    assert result["passed"]
