import numpy as np
import pytest

from v10_policy.session_learnability import (
    compressed_path,
    contiguous_run_lengths,
    unchanged_window_fraction,
)


def test_contiguous_run_lengths_and_compressed_path() -> None:
    values = np.asarray([1, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(contiguous_run_lengths(values), [2, 3, 1])
    assert compressed_path(values) == (1, 0, 1)


def test_action_run_tolerance_is_explicit() -> None:
    values = np.asarray([0.0, 1e-7, 0.2])
    np.testing.assert_array_equal(
        contiguous_run_lengths(values, atol=1e-6), [2, 1]
    )
    with pytest.raises(ValueError):
        contiguous_run_lengths(values, atol=-1.0)


def test_unchanged_windows_never_cross_episode_boundaries() -> None:
    actions = np.asarray([0.0, 0.0, 1.0, 1.0])
    episode_ids = np.asarray([0, 0, 1, 1])
    fraction, count = unchanged_window_fraction(
        actions, episode_ids, window_blocks=2
    )
    assert fraction == 1.0
    assert count == 2
