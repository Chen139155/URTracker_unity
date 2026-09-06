from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _base_state():
    import train_v10_final_balanced_72_level_no_gaze as no_gaze
    from v10_bridge.action_contract import ActionContract
    from v10_candidates.device_continuous_task_first_sac import (
        DeviceContinuousTaskFirstSAC,
    )

    config = no_gaze._no_gaze_config()
    learner = DeviceContinuousTaskFirstSAC(
        12,
        action_contract=ActionContract(config.action_profile),
        seed=31,
        gamma=0.99,
        hidden_dim=48,
        device="cpu",
    )
    return config, learner


def _gaze_learner(config, base):
    from v10_bridge.action_contract import ActionContract
    from v10_candidates.gaze_processor_task_first_sac import (
        DeviceGazeProcessorTaskFirstSAC,
    )

    return DeviceGazeProcessorTaskFirstSAC(
        base_training_state=base.state_dict(),
        action_contract=ActionContract(config.action_profile),
        seed=31,
        gamma=0.99,
        hidden_dim=48,
        device="cpu",
    )


def _assert_outputs_equal(base, gaze, mechanical, eye, previous, actions) -> None:
    observations = torch.cat((eye, mechanical), dim=-1)
    base_mean, base_log_std, _ = base.actor.distribution_parameters(
        mechanical, previous
    )
    gaze_mean, gaze_log_std, _ = gaze.actor.distribution_parameters(
        observations, previous
    )
    assert torch.allclose(base_mean, gaze_mean, rtol=0.0, atol=3e-8)
    assert torch.allclose(base_log_std, gaze_log_std, rtol=0.0, atol=3e-8)
    for base_twin, gaze_twin in (
        (base.tracking_critics, gaze.tracking_critics),
        (base.therapeutic_critics, gaze.therapeutic_critics),
    ):
        expected = base_twin(mechanical, previous, actions)
        actual = gaze_twin(observations, previous, actions)
        assert torch.allclose(expected[0], actual[0], rtol=0.0, atol=3e-8)
        assert torch.allclose(expected[1], actual[1], rtol=0.0, atol=3e-8)


def test_initial_normal_gaze_is_exactly_the_frozen_b_controller() -> None:
    config, base = _base_state()
    gaze = _gaze_learner(config, base)
    generator = torch.Generator().manual_seed(5)
    mechanical = torch.randn(3, 40, 12, generator=generator)
    eye = 0.34 * torch.rand(3, 40, 1, generator=generator)
    previous = torch.randn(3, 40, 1, generator=generator).tanh()
    actions = torch.randn(3, 40, 1, generator=generator).tanh()
    _assert_outputs_equal(base, gaze, mechanical, eye, previous, actions)


def test_normal_gaze_identity_survives_gaze_column_updates() -> None:
    config, base = _base_state()
    base_before = copy.deepcopy(base.state_dict())
    gaze = _gaze_learner(config, base)
    with torch.no_grad():
        for parameter in (
            gaze.actor.gaze_input_parameter,
            *gaze.tracking_critics.gaze_parameters(),
            *gaze.therapeutic_critics.gaze_parameters(),
        ):
            parameter[:, 12].uniform_(-0.5, 0.5)
    generator = torch.Generator().manual_seed(8)
    mechanical = torch.randn(2, 40, 12, generator=generator)
    eye = 0.34 * torch.rand(2, 40, 1, generator=generator)
    previous = torch.randn(2, 40, 1, generator=generator).tanh()
    actions = torch.randn(2, 40, 1, generator=generator).tanh()
    _assert_outputs_equal(base, gaze, mechanical, eye, previous, actions)
    after = base.state_dict()
    for section in (
        "actor",
        "tracking_critics",
        "therapeutic_critics",
        "target_tracking_critics",
        "target_therapeutic_critics",
    ):
        for name, value in base_before[section].items():
            assert torch.equal(value, after[section][name])


def test_future_gaze_cannot_change_earlier_processor_output() -> None:
    config, base = _base_state()
    gaze = _gaze_learner(config, base)
    with torch.no_grad():
        gaze.actor.gaze_input_parameter[:, 12].fill_(0.2)
    observations = torch.zeros(1, 40, 13)
    previous = torch.zeros(1, 40, 1)
    changed = observations.clone()
    changed[:, 20:, 0] = 1.0
    first, _, _ = gaze.actor.distribution_parameters(observations, previous)
    second, _, _ = gaze.actor.distribution_parameters(changed, previous)
    assert torch.equal(first[:, :20], second[:, :20])


def test_non_normal_gaze_can_affect_output_after_input_column_learns() -> None:
    config, base = _base_state()
    gaze = _gaze_learner(config, base)
    with torch.no_grad():
        gaze.actor.gaze_input_parameter[:, 12].fill_(0.2)
    normal = torch.zeros(1, 40, 13)
    deviated = normal.clone()
    deviated[:, 20:, 0] = 1.0
    previous = torch.zeros(1, 40, 1)
    normal_mean, _, _ = gaze.actor.distribution_parameters(normal, previous)
    deviated_mean, _, _ = gaze.actor.distribution_parameters(deviated, previous)
    assert not torch.equal(normal_mean[:, 22:], deviated_mean[:, 22:])


def test_only_the_five_processed_gaze_input_columns_are_trainable() -> None:
    config, base = _base_state()
    gaze = _gaze_learner(config, base)
    trainable = [
        parameter
        for module in (
            gaze.actor,
            gaze.tracking_critics,
            gaze.therapeutic_critics,
        )
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    expected = [
        gaze.actor.gaze_input_parameter,
        *gaze.tracking_critics.gaze_parameters(),
        *gaze.therapeutic_critics.gaze_parameters(),
    ]
    assert len(trainable) == len(expected) == 5
    assert {id(value) for value in trainable} == {id(value) for value in expected}
    assert all(
        torch.count_nonzero(parameter[:, :12]).item() > 0
        and torch.count_nonzero(parameter[:, 12]).item() == 0
        and torch.count_nonzero(parameter[:, 13]).item() > 0
        for parameter in expected
    )


def test_real_update_preserves_every_copied_b_parameter() -> None:
    from v10_candidates.continuous_task_first_sac import (
        ContinuousTaskFirstBatch,
        MODE_TO_INDEX,
        TaskMode,
    )

    config, base = _base_state()
    gaze = _gaze_learner(config, base)
    before = copy.deepcopy(gaze.state_dict())
    generator = np.random.default_rng(17)
    batch_size, steps = 6, 40
    observations = generator.normal(size=(batch_size, steps, 13)).astype(np.float32)
    observations[..., 0] = generator.uniform(0.4, 1.2, size=(batch_size, steps))
    previous = generator.uniform(-1, 1, size=(batch_size, steps, 1)).astype(np.float32)
    valid = np.ones((batch_size, steps), dtype=np.float32)
    actions = generator.uniform(-1, 1, size=(batch_size, 1)).astype(np.float32)
    modes = np.full(
        batch_size, MODE_TO_INDEX[TaskMode.THERAPY], dtype=np.int64
    )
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
        therapeutic_rewards=generator.normal(size=batch_size).astype(np.float32),
        modes=modes,
        next_modes=modes.copy(),
        terminated=np.zeros(batch_size, dtype=np.float32),
        cell_keys=tuple("test" for _ in range(batch_size)),
    )
    result = gaze.update(batch)
    assert result.all_finite
    after = gaze.state_dict()
    changed_gaze_columns = 0
    for section in (
        "actor",
        "tracking_critics",
        "therapeutic_critics",
        "target_tracking_critics",
        "target_therapeutic_critics",
    ):
        for name, old_value in before[section].items():
            new_value = after[section][name]
            if name.endswith("core.recurrent.weight_ih_l0"):
                assert torch.equal(old_value[:, :12], new_value[:, :12])
                assert torch.equal(old_value[:, 13], new_value[:, 13])
                changed_gaze_columns += int(
                    not torch.equal(old_value[:, 12], new_value[:, 12])
                )
            else:
                assert torch.equal(old_value, new_value), (section, name)
    assert changed_gaze_columns > 0
