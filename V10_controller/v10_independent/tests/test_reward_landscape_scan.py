from __future__ import annotations

import pytest

from scripts.scan_reward_landscape_v10 import _load_config, _residual_grid


def test_reward_landscape_can_load_exported_training_config(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"outer_hz": 50.0, "inner_hz": 500.0, '
        '"reward_discount_gamma": 0.9965, '
        '"observation_scales": {}, '
        '"trajectory": {"center_x_m": 0.32, "center_y_m": -0.2, '
        '"radius_m": 0.08, "period_seconds": 10.0, '
        '"training_period_range_seconds": [6.0, 12.0]}, '
        '"disturbance": {"trigger_probability_per_step": 0.0, '
        '"duration_steps": 15, "force_min_n": 4.0, '
        '"force_max_n": 10.0}, "patient": {}, "gaze": {}, '
        '"visual_motor": {}}',
        encoding="utf-8",
    )

    config = _load_config(config_path)

    assert config.reward_discount_gamma == pytest.approx(0.9965)


def test_residual_grid_defaults_to_cartesian_product() -> None:
    assert _residual_grid(
        ("delta_k", "delta_d"),
        {"delta_k": (0.0, 0.4), "delta_d": (-0.1, 0.2)},
        paired=False,
    ) == (
        {"delta_k": 0.0, "delta_d": -0.1},
        {"delta_k": 0.0, "delta_d": 0.2},
        {"delta_k": 0.4, "delta_d": -0.1},
        {"delta_k": 0.4, "delta_d": 0.2},
    )


def test_residual_grid_can_preserve_physical_pairing() -> None:
    assert _residual_grid(
        ("delta_k", "delta_d", "delta_m"),
        {
            "delta_k": (0.0, 0.4),
            "delta_d": (0.0, 0.183),
            "delta_m": (0.0,),
        },
        paired=True,
    ) == (
        {"delta_k": 0.0, "delta_d": 0.0, "delta_m": 0.0},
        {"delta_k": 0.4, "delta_d": 0.183, "delta_m": 0.0},
    )


def test_paired_residuals_require_equal_non_singleton_lengths() -> None:
    with pytest.raises(ValueError, match="equal non-singleton"):
        _residual_grid(
            ("delta_k", "delta_d"),
            {"delta_k": (0.0, 0.4), "delta_d": (0.0, 0.1, 0.2)},
            paired=True,
        )


def test_single_action_profile_ignores_unused_grids() -> None:
    assert _residual_grid(
        ("delta_k",),
        {
            "delta_k": (-0.4, 0.0, 1.0),
            "delta_d": (-0.15, 0.30),
        },
        paired=False,
    ) == (
        {"delta_k": -0.4},
        {"delta_k": 0.0},
        {"delta_k": 1.0},
    )
