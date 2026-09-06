from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _learners():
    import train_v10_final_balanced_72_level_no_gaze as no_gaze
    from v10_bridge.action_contract import ActionContract
    from v10_candidates.delayed_feasible_gaze_task_first_sac import (
        DeviceDelayedFeasibleGazeTaskFirstSAC,
    )
    from v10_candidates.device_continuous_task_first_sac import (
        DeviceContinuousTaskFirstSAC,
    )

    contract = ActionContract(no_gaze._no_gaze_config().action_profile)
    base = DeviceContinuousTaskFirstSAC(
        12,
        action_contract=contract,
        seed=71,
        gamma=0.99,
        hidden_dim=48,
        device="cpu",
    )
    delayed = DeviceDelayedFeasibleGazeTaskFirstSAC(
        base_training_state=base.state_dict(),
        action_contract=contract,
        seed=71,
        gamma=0.99**40,
        hidden_dim=48,
        adapter_hidden_dim=16,
        delayed_hidden_dim=16,
        device="cpu",
    )
    return base, delayed


def test_absolute_delayed_target_uses_worst_error_and_existing_20mm_boundary():
    from v10_candidates.delayed_feasible_gaze_task_first_sac import (
        absolute_delayed_tracking_exceedance,
    )

    errors = np.full(40, 0.010, dtype=np.float64)
    errors[17] = 0.026
    assert np.isclose(absolute_delayed_tracking_exceedance(errors), 0.3)


def test_normal_gaze_and_nontherapy_paths_exactly_return_B():
    from v10_candidates.continuous_task_first import TaskMode

    base, delayed = _learners()
    rng = np.random.default_rng(17)
    mechanical = rng.normal(0.0, 0.15, size=(40, 12)).astype(np.float32)
    gaze = rng.uniform(0.0, 0.34, size=(40, 1)).astype(np.float32)
    multimodal = np.concatenate((gaze, mechanical), axis=1)
    previous = rng.uniform(-1.0, 1.0, size=(40, 1)).astype(np.float32)
    valid = np.ones(40, dtype=np.float32)
    for mode in (TaskMode.RECOVERY, TaskMode.CONFIRM, TaskMode.THERAPY):
        b = base.decide(
            mechanical,
            previous,
            valid,
            mode=mode,
            current_applied_residual=0.2,
            deterministic=True,
        )
        a = delayed.decide(
            multimodal,
            previous,
            valid,
            mode=mode,
            current_applied_residual=0.2,
            deterministic=True,
        )
        assert a.selected_normalized_target == b.selected_normalized_target
        assert a.selected_residual_target == b.selected_residual_target
        assert a.B_fallback_used


def test_delayed_update_changes_only_delayed_critics():
    from v10_candidates.continuous_task_first import TaskMode
    from v10_candidates.continuous_task_first_sac import (
        ContinuousTaskFirstBatch,
        MODE_TO_INDEX,
    )

    _, learner = _learners()
    before = copy.deepcopy(learner.frozen_parent_states())
    delayed_before = copy.deepcopy(learner.delayed_feasibility_critics.state_dict())
    rng = np.random.default_rng(23)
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
    after = learner.frozen_parent_states()
    for section in before:
        for name in before[section]:
            assert torch.equal(before[section][name], after[section][name])
    assert any(
        not torch.equal(delayed_before[name], value)
        for name, value in learner.delayed_feasibility_critics.state_dict().items()
    )


def test_all_unsafe_delayed_predictions_use_exact_B_fallback():
    from v10_candidates.continuous_task_first import TaskMode

    base, delayed = _learners()
    with torch.no_grad():
        for parameter in delayed.delayed_feasibility_critics.parameters():
            parameter.zero_()
        delayed.delayed_feasibility_critics.first.value[-1].bias.fill_(1.0)
        delayed.delayed_feasibility_critics.second.value[-1].bias.fill_(1.0)
    rng = np.random.default_rng(31)
    mechanical = rng.normal(0.0, 0.1, size=(40, 12)).astype(np.float32)
    gaze = np.full((40, 1), 1.1, dtype=np.float32)
    multimodal = np.concatenate((gaze, mechanical), axis=1)
    previous = np.zeros((40, 1), dtype=np.float32)
    valid = np.ones(40, dtype=np.float32)
    b = base.decide(
        mechanical,
        previous,
        valid,
        mode=TaskMode.THERAPY,
        current_applied_residual=0.0,
        deterministic=True,
    )
    a = delayed.decide(
        multimodal,
        previous,
        valid,
        mode=TaskMode.THERAPY,
        current_applied_residual=0.0,
        deterministic=True,
    )
    assert a.processed_gaze_present
    assert a.B_fallback_used
    assert a.selected_normalized_target == b.selected_normalized_target
    assert a.selected_residual_target == b.selected_residual_target
