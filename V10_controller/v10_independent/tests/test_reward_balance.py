from v10_env.reward import RewardConfig, compute_aan_reward


def test_calibrated_robot_force_penalty_is_visible_but_tracking_dominates_violation() -> None:
    config = RewardConfig(robot_force_scale_n=10.850979408344735)
    good = compute_aan_reward(
        error_m=0.01,
        robot_command_force_n=[0.5, 0.0],
        action=[0.0, 0.0],
        previous_action=[0.0, 0.0],
        config=config,
    )
    violating = compute_aan_reward(
        error_m=0.05,
        robot_command_force_n=[0.5, 0.0],
        action=[0.0, 0.0],
        previous_action=[0.0, 0.0],
        config=config,
    )
    assert abs(good.robot_contribution) > 0.01
    assert abs(violating.tracking) > abs(violating.robot_contribution)
    assert violating.total < good.total
