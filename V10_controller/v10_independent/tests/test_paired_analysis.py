import pytest

from v10_policy.paired_analysis import (
    paired_bootstrap_estimate,
    paired_controller_summary,
)


def test_paired_bootstrap_uses_episode_level_differences() -> None:
    estimate = paired_bootstrap_estimate(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [0.5, 1.5, 2.5, 3.5, 4.5],
        resamples=1000,
        seed=7,
    )
    assert estimate.n_pairs == 5
    assert estimate.mean_difference == pytest.approx(-0.5)
    assert estimate.interval_lower == pytest.approx(-0.5)
    assert estimate.interval_upper == pytest.approx(-0.5)


def _metrics(force: float, tracking: float) -> dict[str, float]:
    return {
        "discounted_total_reward": -force,
        "mean_error_m": 0.01,
        "time_in_tolerance_fraction": tracking,
        "mean_robot_force_n": force,
        "robot_force_impulse_n_s": force * 10.0,
        "positive_robot_work_j": force * 0.2,
        "action_saturation_fraction": 0.0,
        "longest_action_saturation_seconds": 0.0,
    }


def test_no_noninferiority_decision_without_registered_margin() -> None:
    reference = {seed: _metrics(1.0, 0.95) for seed in range(5)}
    candidate = {seed: _metrics(0.8, 0.94) for seed in range(5)}
    report = paired_controller_summary(
        reference,
        candidate,
        resamples=1000,
    )
    assert report["tracking_noninferiority"]["status"] == "not_evaluated"
    assert (
        report["estimates"]["mean_robot_force_n"]["mean_difference"]
        == pytest.approx(-0.2)
    )


def test_registered_margin_controls_noninferiority_decision() -> None:
    reference = {seed: _metrics(1.0, 0.95) for seed in range(5)}
    candidate = {seed: _metrics(0.8, 0.94) for seed in range(5)}
    report = paired_controller_summary(
        reference,
        candidate,
        tracking_noninferiority_margin=0.02,
        resamples=1000,
    )
    assert report["tracking_noninferiority"]["status"] == "evaluated"
    assert report["tracking_noninferiority"]["passes"]
