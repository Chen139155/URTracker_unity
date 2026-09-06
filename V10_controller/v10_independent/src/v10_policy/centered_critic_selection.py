"""Pure grouping and checkpoint-selection rules for centered Critic fitting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


REGISTERED_CHECKPOINTS = (150, 300, 450, 600)
QUARTER_PHASES = np.asarray(
    [0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0], dtype=np.float64
)


def quarter_phase_fold_ids(phases_rad: np.ndarray) -> np.ndarray:
    """Map registered quarter-circle phases to four deterministic folds."""

    phases = np.mod(np.asarray(phases_rad, dtype=np.float64), 2.0 * np.pi)
    distances = np.abs(
        np.angle(np.exp(1j * (phases[:, None] - QUARTER_PHASES[None, :])))
    )
    fold_ids = np.argmin(distances, axis=1).astype(np.int8)
    if np.any(distances[np.arange(len(phases)), fold_ids] > 1e-6):
        raise ValueError("training phase is outside the registered quarter phases")
    return fold_ids


def validate_group_folds(group_ids: np.ndarray, fold_ids: np.ndarray) -> None:
    """Require every physical root group to remain in exactly one fold."""

    groups = np.asarray(group_ids)
    folds = np.asarray(fold_ids)
    if groups.shape != folds.shape or groups.ndim != 1:
        raise ValueError("group and fold identifiers must be aligned vectors")
    for group in np.unique(groups):
        if len(np.unique(folds[groups == group])) != 1:
            raise ValueError(f"physical root group {group} crosses folds")
    if set(np.unique(folds).tolist()) != {0, 1, 2, 3}:
        raise ValueError("all four phase folds must be present")


def select_checkpoint_by_oof_gain(
    summaries: Mapping[int, Mapping[str, float]],
    *,
    checkpoints: Sequence[int] = REGISTERED_CHECKPOINTS,
) -> int:
    """Select maximum out-of-fold gain, resolving exact ties to earlier time."""

    ordered = tuple(int(value) for value in checkpoints)
    if set(summaries) != set(ordered):
        raise ValueError("checkpoint summaries do not match the registered set")
    gains = np.asarray(
        [summaries[value]["weighted_mean_gain_over_best_shared"] for value in ordered],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(gains)):
        raise ValueError("out-of-fold gains must be finite")
    return ordered[int(np.argmax(gains))]
