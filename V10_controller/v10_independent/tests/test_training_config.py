import pytest

from v10_policy.training import (
    SACTrainingConfig,
    _required_replay_buffer_capacity,
)


def test_named_training_profiles_are_explicit_and_distinct() -> None:
    default = SACTrainingConfig.from_profile("default")
    faster = SACTrainingConfig.from_profile("faster_low_entropy")
    intensive = SACTrainingConfig.from_profile("intensive_low_entropy")
    fixed_entropy = SACTrainingConfig.from_profile("fixed_minimum_entropy")
    structured = SACTrainingConfig.from_profile("structured_prefill_sac")
    assert faster.learning_rate > default.learning_rate
    assert faster.gradient_steps > default.gradient_steps
    assert intensive.gradient_steps > faster.gradient_steps
    assert faster.target_entropy == -1.0
    assert fixed_entropy.ent_coef == 0.01
    assert default.replay_prefill_steps == 0
    assert structured.replay_prefill_steps > 0
    assert structured.gradient_steps == 1
    assert structured.learning_rate < fixed_entropy.learning_rate


def test_paired_branch_profile_records_physical_intervention_window() -> None:
    paired = SACTrainingConfig.from_profile("paired_branch_prefill_sac")
    assert paired.replay_prefill_mode == "paired_branch"
    assert paired.replay_prefill_steps == 8_000
    assert paired.replay_branch_checkpoint_seconds == 2.0
    assert paired.replay_branch_horizon_seconds == 4.0


def test_forty_thousand_prefill_steps_provide_five_groups_per_scenario() -> None:
    paired_branch_steps = int(0.90 * 40_000)
    steps_per_group = 4 * int(4.0 * 50.0)
    assert paired_branch_steps // steps_per_group == 45
    assert 45 // 9 == 5


def test_unknown_training_profile_fails_loudly() -> None:
    with pytest.raises(ValueError):
        SACTrainingConfig.from_profile("mystery")


def test_replay_capacity_preserves_prefill_and_online_data() -> None:
    assert _required_replay_buffer_capacity(
        total_timesteps=10_000,
        replay_prefill_steps=5_000,
    ) == 15_000
    assert _required_replay_buffer_capacity(
        total_timesteps=3_000,
        replay_prefill_steps=5_000,
    ) == 10_000
    assert _required_replay_buffer_capacity(
        total_timesteps=20_000,
        replay_prefill_steps=0,
    ) == 20_000


def test_replay_capacity_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError):
        _required_replay_buffer_capacity(
            total_timesteps=0,
            replay_prefill_steps=5_000,
        )
    with pytest.raises(ValueError):
        _required_replay_buffer_capacity(
            total_timesteps=10_000,
            replay_prefill_steps=-1,
        )
