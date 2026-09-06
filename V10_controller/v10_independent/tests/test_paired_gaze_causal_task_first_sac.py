from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def test_paired_return_difference_uses_only_the_declared_future_horizon():
    from v10_candidates.paired_gaze_causal_task_first_sac import (
        paired_discounted_return_difference,
    )

    responsive = np.asarray([0.0, 1.0, 2.0, 4.0, 8.0])
    persistent = np.asarray([0.0, 0.5, 1.0, 2.0, 4.0])
    actual = paired_discounted_return_difference(
        responsive, persistent, gamma=0.5, horizon_steps=2
    )
    expected = np.asarray([0.25, 1.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-7)


def test_persistent_target_is_zero_and_normal_gaze_cannot_receive_credit():
    from v10_candidates.paired_gaze_causal_task_first_sac import (
        causal_branch_targets,
    )

    difference = np.asarray([0.3, -0.2, 0.7], dtype=np.float32)
    responsive, persistent = causal_branch_targets(
        difference, np.asarray([True, False, True])
    )
    np.testing.assert_array_equal(
        responsive, np.asarray([0.3, 0.0, 0.7], dtype=np.float32)
    )
    np.testing.assert_array_equal(persistent, np.zeros(3, dtype=np.float32))


def test_causal_update_changes_only_online_gaze_adapters():
    import train_v10_final_balanced_72_level_no_gaze as no_gaze
    from v10_bridge.action_contract import ActionContract
    from v10_candidates.continuous_task_first import TaskMode
    from v10_candidates.continuous_task_first_sac import (
        ContinuousTaskFirstBatch,
        MODE_TO_INDEX,
    )
    from v10_candidates.device_continuous_task_first_sac import (
        DeviceContinuousTaskFirstSAC,
    )
    from v10_candidates.paired_gaze_causal_task_first_sac import (
        DevicePairedGazeCausalTaskFirstSAC,
    )

    contract = ActionContract(no_gaze._no_gaze_config().action_profile)
    base = DeviceContinuousTaskFirstSAC(
        12,
        action_contract=contract,
        seed=41,
        gamma=0.99,
        hidden_dim=48,
        device="cpu",
    )
    learner = DevicePairedGazeCausalTaskFirstSAC(
        base_training_state=base.state_dict(),
        action_contract=contract,
        seed=41,
        gamma=0.99**40,
        hidden_dim=48,
        adapter_hidden_dim=16,
        device="cpu",
    )
    before = copy.deepcopy(learner.frozen_base_states())
    rng = np.random.default_rng(29)
    batch_size = 12
    observations = rng.normal(size=(batch_size, 40, 13)).astype(np.float32)
    observations[..., 0] = rng.uniform(0.4, 1.2, size=(batch_size, 40))
    previous = rng.uniform(-1, 1, size=(batch_size, 40, 1)).astype(np.float32)
    valid = np.ones((batch_size, 40), dtype=np.float32)
    actions = rng.uniform(-1, 1, size=(batch_size, 1)).astype(np.float32)
    modes = np.full(batch_size, MODE_TO_INDEX[TaskMode.THERAPY], dtype=np.int64)
    batch = ContinuousTaskFirstBatch(
        observations=observations,
        previous_actions=previous,
        valid=valid,
        actions=actions,
        current_applied_actions=np.zeros((batch_size, 1), dtype=np.float32),
        next_observations=observations.copy(),
        next_previous_actions=previous.copy(),
        next_valid=valid.copy(),
        next_applied_actions=np.zeros((batch_size, 1), dtype=np.float32),
        tracking_signed_margins=np.full(batch_size, -0.1, dtype=np.float32),
        therapeutic_rewards=rng.normal(size=batch_size).astype(np.float32),
        modes=modes,
        next_modes=modes.copy(),
        terminated=np.zeros(batch_size, dtype=np.float32),
        cell_keys=tuple("test" for _ in range(batch_size)),
    )
    result = learner.update(batch)
    assert result.all_finite
    after = learner.frozen_base_states()
    for section in before:
        for name in before[section]:
            assert torch.equal(before[section][name], after[section][name])
    assert any(
        torch.count_nonzero(parameter).item() > 0
        for parameter in learner.therapeutic_critics.adapter_parameters()
    )
