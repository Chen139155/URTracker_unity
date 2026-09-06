"""Pure helpers for complete-session learnability audits."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def contiguous_run_lengths(
    values: Sequence[float] | np.ndarray,
    *,
    atol: float = 0.0,
) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("run-length input must be one non-empty dimension")
    if atol < 0.0:
        raise ValueError("run-length tolerance must be non-negative")
    if np.issubdtype(array.dtype, np.number):
        changes = ~np.isclose(array[1:], array[:-1], rtol=0.0, atol=atol)
    else:
        changes = array[1:] != array[:-1]
    boundaries = np.concatenate(
        ([0], np.flatnonzero(changes) + 1, [array.size])
    )
    return np.diff(boundaries).astype(np.int64)


def compressed_path(values: Sequence[object] | np.ndarray) -> tuple[object, ...]:
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("path input must be one non-empty dimension")
    keep = np.concatenate(([True], array[1:] != array[:-1]))
    return tuple(array[keep].tolist())


def unchanged_window_fraction(
    actions: np.ndarray,
    episode_ids: np.ndarray,
    *,
    window_blocks: int,
    atol: float = 1e-6,
) -> tuple[float, int]:
    action_array = np.asarray(actions, dtype=np.float64).reshape(-1)
    ids = np.asarray(episode_ids).reshape(-1)
    if action_array.shape != ids.shape:
        raise ValueError("actions and episode ids must align")
    if window_blocks <= 0:
        raise ValueError("window_blocks must be positive")
    unchanged = 0
    valid = 0
    for episode_id in np.unique(ids):
        episode_actions = action_array[ids == episode_id]
        if len(episode_actions) < window_blocks:
            continue
        for start in range(len(episode_actions) - window_blocks + 1):
            window = episode_actions[start : start + window_blocks]
            unchanged += int(
                np.all(np.isclose(window, window[0], rtol=0.0, atol=atol))
            )
            valid += 1
    return (float(unchanged / valid) if valid else 0.0, valid)
