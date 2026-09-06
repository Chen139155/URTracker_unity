from pathlib import Path

import numpy as np
import pytest

from v10_candidates.second_stage_dataset import (
    SecondStageResponseDataset,
    load_second_stage_response_dataset,
    save_second_stage_response_dataset,
)


GRID = np.asarray([-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0], dtype=np.float32)


def _dataset() -> SecondStageResponseDataset:
    residuals = np.tile(GRID, 2)
    return SecondStageResponseDataset(
        observations=np.zeros((14, 20), dtype=np.float32),
        normalized_actions=np.zeros((14, 1), dtype=np.float32),
        residual_actions=residuals,
        discounted_returns=np.linspace(-2.0, -1.0, 14, dtype=np.float32),
        maximum_tracking_errors_m=np.full(14, 0.02, dtype=np.float32),
        robot_force_limited=np.zeros(14, dtype=np.bool_),
        numerical_failure=np.zeros(14, dtype=np.bool_),
        group_indices=np.zeros(14, dtype=np.int64),
        group_seeds=np.full(14, 123, dtype=np.int64),
        state_ids=np.repeat([0, 1], 7),
        pair_ids=np.zeros(14, dtype=np.int64),
        profile_names=tuple(["recovery"] * 7 + ["persistent"] * 7),
        abilities=np.full(14, 0.8, dtype=np.float32),
        low_recruitment_fractions=np.full(14, 0.5, dtype=np.float32),
        initial_phases_rad=np.zeros(14, dtype=np.float32),
        checkpoint_tracking_errors_m=np.full(14, 0.02, dtype=np.float32),
    )


def test_second_stage_dataset_round_trip(tmp_path: Path) -> None:
    dataset = _dataset()
    dataset.validate(GRID)
    path = tmp_path / "dataset.npz"
    save_second_stage_response_dataset(dataset, path)
    loaded = load_second_stage_response_dataset(path)
    loaded.validate(GRID)
    assert loaded.sample_count == 14
    assert loaded.state_count == 2
    assert loaded.pair_count == 1


def test_second_stage_dataset_rejects_incomplete_action_grid() -> None:
    dataset = _dataset()
    broken = SecondStageResponseDataset(
        **{
            **dataset.__dict__,
            "residual_actions": np.concatenate([GRID[:-1], GRID]),
        }
    )
    with pytest.raises(ValueError, match="arrays must align|complete action grid"):
        broken.validate(GRID)
