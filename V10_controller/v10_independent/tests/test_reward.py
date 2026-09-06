import pytest

from v10_env.reward import RewardConfig, compute_aan_reward, tracking_penalty


def _reward(**overrides):
    kwargs = {
        "error_m": 0.01,
        "robot_command_force_n": [8.0, 0.0],
        "action": [0.1, 0.0],
        "previous_action": [0.0, 0.0],
    }
    kwargs.update(overrides)
    return compute_aan_reward(**kwargs)


def test_penalty_terms_never_flip_into_positive_reward() -> None:
    result = _reward()
    assert result.tracking <= 0.0
    assert result.robot_contribution <= 0.0
    assert result.action_smoothness <= 0.0
    assert result.total <= 0.0
    assert result.total == pytest.approx(
        result.tracking
        + result.robot_contribution
        + result.action_smoothness
    )


def test_robot_force_penalty_is_independent_of_hand_designed_need() -> None:
    same_force_low_error = _reward(error_m=0.004)
    same_force_high_error = _reward(error_m=0.08)
    assert same_force_low_error.robot_contribution == pytest.approx(
        same_force_high_error.robot_contribution
    )


def test_tracking_remains_ordered_inside_tolerance() -> None:
    small_error = _reward(error_m=0.004)
    near_boundary = _reward(error_m=0.018)
    assert near_boundary.tracking < small_error.tracking


def test_tracking_is_gentle_inside_and_accelerates_outside_tolerance() -> None:
    config = RewardConfig()
    assert tracking_penalty(0.0, config) == pytest.approx(0.0)
    assert tracking_penalty(0.01, config) == pytest.approx(-0.175)
    assert tracking_penalty(0.02, config) == pytest.approx(-0.70)
    assert tracking_penalty(0.021, config) == pytest.approx(-0.7716)
    assert tracking_penalty(0.03, config) == pytest.approx(-1.56)


def test_reward_does_not_accept_latent_patient_supervision() -> None:
    with pytest.raises(TypeError, match="nominal_ability"):
        _reward(nominal_ability=0.8)


def test_action_smoothness_penalizes_larger_normalized_action_changes() -> None:
    unchanged = _reward(action=[0.0, 0.0], previous_action=[0.0, 0.0])
    changed = _reward(action=[0.5, -0.25], previous_action=[0.0, 0.0])
    assert unchanged.action_smoothness == 0.0
    assert changed.action_smoothness < unchanged.action_smoothness


@pytest.mark.parametrize(
    "field",
    (
        "w_tracking_within_tolerance",
        "w_tracking_excess",
        "w_robot_contribution",
        "w_action_smoothness",
    ),
)
def test_negative_reward_weights_are_rejected(field: str) -> None:
    config = RewardConfig(**{field: -1.0})
    with pytest.raises(ValueError, match=field):
        _reward(config=config)
