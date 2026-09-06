from __future__ import annotations

import numpy as np
import pytest

from v10_policy.sequential_replay import (
    eligible_sequence_start_mask,
    migrate_legacy_gaze_scale,
    project_to_mixed_task_frame,
    select_rotating_timeline_positions,
)


def test_projection_keeps_global_target_and_rotates_motion_fields() -> None:
    observation = np.zeros((1, 19), dtype=np.float32)
    observation[0, 1:7] = [1.0, 0.0, 0.0, 0.5, 0.2, -0.4]
    projected = project_to_mixed_task_frame(observation)
    np.testing.assert_allclose(projected[0, 1:7], [1.0, 0.0, 0.0, 0.5, 0.2, -0.4])

    rotated = observation.copy()
    rotated[0, 1:7] = [0.0, 1.0, -0.5, 0.0, 0.4, 0.2]
    rotated_projected = project_to_mixed_task_frame(rotated)
    np.testing.assert_allclose(projected[0, 3:7], rotated_projected[0, 3:7])
    assert not np.allclose(projected[0, 1:3], rotated_projected[0, 1:3])


def test_projection_rejects_undefined_local_frame() -> None:
    with pytest.raises(ValueError, match="task-local frame"):
        project_to_mixed_task_frame(np.zeros((1, 19), dtype=np.float32))


def test_projection_clips_rotated_components_to_contract_bounds() -> None:
    observation = np.zeros((1, 19), dtype=np.float32)
    observation[0, 1:7] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    projected = project_to_mixed_task_frame(observation)
    assert np.max(np.abs(projected)) <= 1.0


def test_legacy_gaze_fields_are_recovered_to_relative_scale() -> None:
    observation = np.zeros((1, 19), dtype=np.float32)
    observation[0, [0, 16, 17]] = [0.04, 0.08, 0.16]
    migrated = migrate_legacy_gaze_scale(observation)
    np.testing.assert_allclose(migrated[0, [0, 16, 17]], [0.5, 1.0, 1.0])


def test_one_rotating_row_is_selected_per_base_scenario() -> None:
    base_ids = np.repeat(np.arange(3), 7)
    rows = np.tile(np.arange(7), 3)
    positions = select_rotating_timeline_positions(base_ids, rows)
    np.testing.assert_array_equal(positions, [0, 8, 16])


def test_eligible_window_contains_change_and_four_response_steps() -> None:
    episode_ids = np.zeros(16, dtype=np.int32)
    steps = np.arange(16)
    actions = np.zeros((16, 1), dtype=np.float32)
    actions[5:] = 1.0
    changed = np.zeros(16, dtype=bool)
    changed[5] = True
    mask = eligible_sequence_start_mask(
        episode_ids,
        steps,
        actions,
        changed,
        sequence_steps=12,
        response_steps=4,
    )
    np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(5))
