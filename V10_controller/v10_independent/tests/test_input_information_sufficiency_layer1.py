from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_k30_input_information_sufficiency_layer1_v10 as diagnostic  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402


def test_current_four_second_feature_matches_registered_ordered_history() -> None:
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(51, 13)).astype(np.float32)
    velocities = rng.normal(size=(51, 2)).astype(np.float32)
    actions = rng.integers(0, len(base.RESIDUAL_GRID), size=50)
    decision_index = 19
    history = OrderedHistory(13, len(base.RESIDUAL_GRID), 8)
    for state_index in range(decision_index + 1):
        history.append(
            observations[state_index],
            None if state_index == 0 else int(actions[state_index - 1]),
        )
    expected = diagnostic._history_feature(
        observations=observations,
        endpoint_velocities=velocities,
        actions=actions,
        decision_index=decision_index,
        history_steps=8,
        include_endpoint_velocity=False,
    )
    actual_observations, actual_actions, valid = history.snapshot()
    residuals = np.zeros(8, dtype=np.float64)
    mask = valid.astype(bool) & (actual_actions < len(base.RESIDUAL_GRID))
    residuals[mask] = base.RESIDUAL_GRID[actual_actions[mask]]
    actual = np.concatenate(
        [actual_observations.reshape(-1), residuals, valid.astype(np.float64)]
    )
    np.testing.assert_allclose(expected, actual)


def test_task_local_velocity_uses_registered_radial_and_tangent_sign() -> None:
    result = diagnostic._task_local_endpoint_velocity(
        endpoint_velocity_xy=np.asarray([0.0, 0.5]),
        target_position_xy=np.asarray([1.0, 0.0]),
        target_velocity_xy=np.asarray([0.0, 1.0]),
        center_xy=np.asarray([0.0, 0.0]),
        velocity_scale=1.0,
    )
    np.testing.assert_allclose(result, [0.0, 0.5])


def test_neighbours_exclude_same_gaze_source() -> None:
    features = np.arange(48, dtype=np.float64).reshape(8, 6)
    actions = np.zeros(8, dtype=np.int64)
    sources = np.arange(8, dtype=np.int64)
    indices, _ = diagnostic._nearest_indices(features, actions, sources, 5)
    for row_index, selected in enumerate(indices):
        assert np.all(sources[selected] != sources[row_index])

