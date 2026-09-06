from __future__ import annotations

import numpy as np

from v10_policy.paired_block_advantage import (
    PairedBlockAdvantageDataset,
    action_selection_summary,
    center_action_returns,
    coverage_weights_from_codes,
    empirical_summary,
    load_paired_block_advantage_dataset,
)
from v10_policy.centered_critic_selection import (
    quarter_phase_fold_ids,
    select_checkpoint_by_oof_gain,
    validate_group_folds,
)


def _dataset() -> PairedBlockAdvantageDataset:
    returns = np.asarray(
        [
            [1, 2, 3, 4, 5, 6, 7],
            [7, 6, 5, 4, 3, 2, 1],
            [1, 1, 2, 2, 3, 3, 4],
            [4, 3, 3, 2, 2, 1, 1],
        ],
        dtype=np.float64,
    )
    joint_codes = np.arange(4, dtype=np.int8)
    arrays = {
        "observations": np.zeros((4, 14), dtype=np.float32),
        "empirical_returns": returns,
        "centered_returns": center_action_returns(returns),
        "sampling_weights": coverage_weights_from_codes(joint_codes),
        "episode_ids": np.arange(4, dtype=np.int32),
        "scenario_ids": np.arange(4, dtype=np.int32),
        "checkpoint_blocks": np.full(4, 8, dtype=np.int16),
        "checkpoint_steps": np.full(4, 200, dtype=np.int16),
        "joint_state_codes": joint_codes,
        "abilities": np.ones(4, dtype=np.float32),
        "behavior_profile_codes": np.zeros(4, dtype=np.int8),
        "participation_low": np.asarray([False, True, True, False]),
        "gaze_grade_codes": np.asarray([0, 1, 0, 1], dtype=np.int8),
        "gaze_source_sequence_indices": np.arange(4, dtype=np.int16),
        "normalized_action_grid": np.linspace(-1, 1, 7, dtype=np.float32)[
            :, None
        ],
        "residual_action_grid": np.asarray(
            [-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0], dtype=np.float64
        ),
    }
    return PairedBlockAdvantageDataset(arrays=arrays, manifest={"split": "train"})


def test_centered_returns_remove_state_difficulty() -> None:
    returns = np.asarray([[10.0, 11.0, 12.0], [110.0, 111.0, 112.0]])
    centered = returns - np.mean(returns, axis=1, keepdims=True)

    np.testing.assert_array_equal(centered[0], centered[1])
    np.testing.assert_allclose(np.sum(centered, axis=1), 0.0)


def test_empirical_oracle_cannot_be_below_best_shared() -> None:
    dataset = _dataset()
    summary = empirical_summary(
        dataset.arrays["empirical_returns"],
        dataset.arrays["sampling_weights"],
        dataset.arrays["residual_action_grid"],
    )

    assert summary["weighted_mean_oracle_gain_over_shared"] >= 0.0
    assert summary["best_shared_delta_k"] in dataset.arrays["residual_action_grid"]


def test_paired_dataset_round_trip(tmp_path) -> None:
    dataset = _dataset()
    validation = dataset.validate()
    destination = tmp_path / "paired.npz"

    dataset.save(destination)
    loaded = load_paired_block_advantage_dataset(destination)

    assert validation["state_count"] == 4
    assert validation["maximum_centering_error"] == 0.0
    np.testing.assert_array_equal(
        loaded.arrays["centered_returns"], dataset.arrays["centered_returns"]
    )


def test_action_selection_summary_uses_dynamic_shared_action() -> None:
    dataset = _dataset()
    predicted = dataset.arrays["empirical_returns"].copy()
    summary = action_selection_summary(
        returns=dataset.arrays["empirical_returns"],
        predicted_values=predicted,
        weights=dataset.arrays["sampling_weights"],
        joint_state_codes=dataset.arrays["joint_state_codes"],
        residual_grid=dataset.arrays["residual_action_grid"],
    )

    assert summary["weighted_mean_gain_over_best_shared"] >= 0.0
    assert summary["exact_empirical_optimum_fraction"] == 1.0
    assert summary["unsupported_boundary_fraction"] == 0.0


def test_quarter_phase_folds_keep_complete_root_groups_together() -> None:
    phases = np.repeat(
        np.asarray([0.0, np.pi / 2, np.pi, 3 * np.pi / 2]), 3
    )
    groups = np.repeat(np.arange(4), 3)
    folds = quarter_phase_fold_ids(phases)

    validate_group_folds(groups, folds)

    np.testing.assert_array_equal(folds, np.repeat(np.arange(4), 3))


def test_checkpoint_selection_uses_oof_gain_and_earliest_tie() -> None:
    summaries = {
        150: {"weighted_mean_gain_over_best_shared": 0.1},
        300: {"weighted_mean_gain_over_best_shared": 0.2},
        450: {"weighted_mean_gain_over_best_shared": 0.2},
        600: {"weighted_mean_gain_over_best_shared": -0.1},
    }

    assert select_checkpoint_by_oof_gain(summaries) == 300
