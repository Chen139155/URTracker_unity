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
    from v10_candidates.device_continuous_task_first_sac import (
        DeviceContinuousTaskFirstSAC,
    )
    from v10_candidates.learned_gaze_history_task_first_sac import (
        DeviceLearnedGazeHistoryTaskFirstSAC,
    )

    config = no_gaze._no_gaze_config()
    contract = ActionContract(config.action_profile)
    base = DeviceContinuousTaskFirstSAC(
        12,
        action_contract=contract,
        seed=31,
        gamma=0.99,
        hidden_dim=48,
        device="cpu",
    )
    gaze = DeviceLearnedGazeHistoryTaskFirstSAC(
        base_training_state=base.state_dict(),
        action_contract=contract,
        seed=31,
        gamma=0.99**20,
        hidden_dim=48,
        adapter_hidden_dim=16,
        device="cpu",
    )
    return base, gaze


def _inputs(seed: int = 5):
    generator = torch.Generator().manual_seed(seed)
    mechanical = torch.randn(4, 40, 12, generator=generator)
    previous = torch.randn(4, 40, 1, generator=generator).tanh()
    actions = torch.randn(4, 40, 1, generator=generator).tanh()
    return mechanical, previous, actions


def _assert_normal_equal(base, gaze, eye, mechanical, previous, actions):
    multimodal = torch.cat((eye, mechanical), dim=-1)
    expected_actor = base.actor.distribution_parameters(mechanical, previous)
    actual_actor = gaze.actor.distribution_parameters(multimodal, previous)
    assert torch.equal(expected_actor[0], actual_actor[0])
    assert torch.equal(expected_actor[1], actual_actor[1])
    for base_twin, gaze_twin in (
        (base.tracking_critics, gaze.tracking_critics),
        (base.therapeutic_critics, gaze.therapeutic_critics),
    ):
        expected = base_twin(mechanical, previous, actions)
        actual = gaze_twin(multimodal, previous, actions)
        assert torch.equal(expected[0], actual[0])
        assert torch.equal(expected[1], actual[1])


def test_all_normal_history_is_exactly_b_before_and_after_adapter_change():
    base, gaze = _learners()
    mechanical, previous, actions = _inputs()
    eye = 0.34 * torch.rand(4, 40, 1, generator=torch.Generator().manual_seed(9))
    _assert_normal_equal(base, gaze, eye, mechanical, previous, actions)
    with torch.no_grad():
        for parameter in gaze.therapeutic_critics.adapter_parameters():
            parameter.uniform_(-0.4, 0.4)
    _assert_normal_equal(base, gaze, eye, mechanical, previous, actions)


def test_future_gaze_cannot_change_an_earlier_value():
    _, gaze = _learners()
    mechanical, previous, actions = _inputs(8)
    normal = torch.cat((torch.zeros(4, 40, 1), mechanical), dim=-1)
    changed = normal.clone()
    changed[:, 25:, 0] = 1.0
    first = gaze.therapeutic_critics(normal, previous, actions)
    second = gaze.therapeutic_critics(changed, previous, actions)
    assert torch.equal(first[0][:, :25], second[0][:, :25])
    assert torch.equal(first[1][:, :25], second[1][:, :25])


def test_nonnormal_gaze_can_change_action_ranking_but_not_tracking():
    _, gaze = _learners()
    mechanical, previous, actions = _inputs(11)
    normal = torch.cat((torch.zeros(4, 40, 1), mechanical), dim=-1)
    deviated = normal.clone()
    deviated[:, 10:, 0] = 1.0
    with torch.no_grad():
        for critic in (
            gaze.therapeutic_critics.first,
            gaze.therapeutic_critics.second,
        ):
            critic.adapter.value[0].weight.zero_()
            critic.adapter.value[0].bias.zero_()
            critic.adapter.value[0].weight[0, -1] = 1.0
            critic.adapter.value[-1].weight.zero_()
            critic.adapter.value[-1].bias.zero_()
            critic.adapter.value[-1].weight[0, 0] = 1.0
    normal_q = gaze.therapeutic_critics(normal, previous, actions)
    deviated_q = gaze.therapeutic_critics(deviated, previous, actions)
    assert not torch.equal(normal_q[0][:, 15:], deviated_q[0][:, 15:])
    normal_tracking = gaze.tracking_critics(normal, previous, actions)
    deviated_tracking = gaze.tracking_critics(deviated, previous, actions)
    assert torch.equal(normal_tracking[0], deviated_tracking[0])
    assert torch.equal(normal_tracking[1], deviated_tracking[1])


def test_adapter_is_action_centred_and_cannot_rank_with_a_constant_offset():
    _, gaze = _learners()
    mechanical, previous, _ = _inputs(13)
    deviated = torch.cat((torch.ones(4, 40, 1), mechanical), dim=-1)
    zero_actions = torch.zeros(4, 40, 1)
    for critic in (
        gaze.therapeutic_critics.first,
        gaze.therapeutic_critics.second,
    ):
        with torch.no_grad():
            for parameter in critic.adapter.parameters():
                parameter.uniform_(-0.5, 0.5)
        correction = critic.adapter(deviated, previous, zero_actions)
        assert torch.equal(correction, torch.zeros_like(correction))


def test_real_update_changes_only_online_and_target_adapters():
    from v10_candidates.continuous_task_first import TaskMode
    from v10_candidates.continuous_task_first_sac import (
        ContinuousTaskFirstBatch,
        MODE_TO_INDEX,
    )

    _, gaze = _learners()
    before = copy.deepcopy(gaze.frozen_base_states())
    rng = np.random.default_rng(17)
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
    result = gaze.update(batch)
    assert result.all_finite
    after = gaze.frozen_base_states()
    for section in before:
        for name in before[section]:
            assert torch.equal(before[section][name], after[section][name])
    assert any(
        torch.count_nonzero(parameter).item() > 0
        for parameter in gaze.therapeutic_critics.adapter_parameters()
    )


def test_only_online_therapeutic_adapters_are_trainable():
    _, gaze = _learners()
    expected = {id(value) for value in gaze.therapeutic_critics.adapter_parameters()}
    actual = {
        id(value)
        for module in (
            gaze.actor,
            gaze.tracking_critics,
            gaze.therapeutic_critics,
            gaze.target_tracking_critics,
            gaze.target_therapeutic_critics,
        )
        for value in module.parameters()
        if value.requires_grad
    }
    assert actual == expected
