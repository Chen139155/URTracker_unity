"""Utilities for one-timeline recurrent replay construction."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


OBSERVATION_DIMENSION = 19
LEGACY_GAZE_TASK_PLANE_SCALE = 4.0 * 0.02
GAZE_COLUMNS = (0, 16, 17)


def project_to_mixed_task_frame(observations: np.ndarray) -> np.ndarray:
    """Project global velocity/error fields while retaining global target position."""

    source = np.asarray(observations, dtype=np.float32)
    if source.ndim != 2 or source.shape[1] != OBSERVATION_DIMENSION:
        raise ValueError("observations must have shape (n, 19)")
    target = source[:, 1:3].astype(np.float64)
    radius = np.linalg.norm(target, axis=1)
    if np.any(radius <= np.finfo(np.float64).eps):
        raise ValueError("target position cannot define the task-local frame")
    radial = target / radius[:, None]
    tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
    velocity = source[:, 3:5].astype(np.float64)
    reverse = np.sum(tangent * velocity, axis=1) < 0.0
    tangent[reverse] *= -1.0
    error = source[:, 5:7].astype(np.float64)

    projected = source.copy()
    projected[:, 3] = np.clip(np.sum(velocity * radial, axis=1), -1.0, 1.0)
    projected[:, 4] = np.clip(np.sum(velocity * tangent, axis=1), -1.0, 1.0)
    projected[:, 5] = np.clip(np.sum(error * radial, axis=1), -1.0, 1.0)
    projected[:, 6] = np.clip(np.sum(error * tangent, axis=1), -1.0, 1.0)
    return projected


def migrate_legacy_gaze_scale(observations: np.ndarray) -> np.ndarray:
    """Recover relative gaze fields written with the legacy task-plane scale."""

    source = np.asarray(observations, dtype=np.float32)
    if source.ndim != 2 or source.shape[1] != OBSERVATION_DIMENSION:
        raise ValueError("observations must have shape (n, 19)")
    migrated = source.copy()
    migrated[:, GAZE_COLUMNS] = np.clip(
        migrated[:, GAZE_COLUMNS] / LEGACY_GAZE_TASK_PLANE_SCALE,
        0.0,
        1.0,
    )
    return migrated


def select_rotating_timeline_positions(
    episode_base_scenario_ids: np.ndarray,
    episode_schedule_rows: np.ndarray,
) -> np.ndarray:
    """Choose one deterministic schedule row for each base scenario."""

    base_ids = np.asarray(episode_base_scenario_ids)
    rows = np.asarray(episode_schedule_rows)
    if base_ids.ndim != 1 or rows.shape != base_ids.shape:
        raise ValueError("episode base identifiers and schedule rows must align")
    selected: list[int] = []
    for offset, base_id in enumerate(np.unique(base_ids)):
        wanted_row = offset % 7
        matches = np.flatnonzero((base_ids == base_id) & (rows == wanted_row))
        if len(matches) != 1:
            raise ValueError(
                "each base scenario must contain exactly one selected schedule row"
            )
        selected.append(int(matches[0]))
    return np.asarray(selected, dtype=np.int64)


def subset_single_timeline_arrays(
    arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Keep one complete episode per base scenario and migrate its observation."""

    episode_ids = np.asarray(arrays["episode_episode_ids"])
    selected_positions = select_rotating_timeline_positions(
        arrays["episode_base_scenario_ids"],
        arrays["episode_action_schedule_rows"],
    )
    selected_old_ids = episode_ids[selected_positions]
    transition_mask = np.isin(arrays["episode_ids"], selected_old_ids)
    episode_count = len(episode_ids)
    transition_count = len(arrays["rewards"])
    result: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        if name == "episode_ids":
            selected = array[transition_mask].copy()
        elif name.startswith("episode_"):
            if len(array) != episode_count:
                raise ValueError(f"unexpected episode array length for {name}")
            selected = array[selected_positions].copy()
        else:
            if len(array) != transition_count:
                raise ValueError(f"unexpected transition array length for {name}")
            selected = array[transition_mask].copy()
        result[name] = selected

    id_map = {
        int(old_id): new_id for new_id, old_id in enumerate(selected_old_ids)
    }
    result["episode_ids"] = np.asarray(
        [id_map[int(value)] for value in result["episode_ids"]],
        dtype=arrays["episode_ids"].dtype,
    )
    result["episode_episode_ids"] = np.arange(
        len(selected_old_ids), dtype=arrays["episode_episode_ids"].dtype
    )
    result["observations"] = migrate_legacy_gaze_scale(
        project_to_mixed_task_frame(result["observations"])
    )
    result["next_observations"] = migrate_legacy_gaze_scale(
        project_to_mixed_task_frame(result["next_observations"])
    )
    result["previous_commanded_actions"] = previous_actions_by_episode(
        result["episode_ids"], result["commanded_actions"]
    )
    result["sequence_start_eligible"] = eligible_sequence_start_mask(
        result["episode_ids"],
        result["step_indices"],
        result["commanded_actions"],
        result["action_changed"],
    )
    return result


def previous_actions_by_episode(
    episode_ids: np.ndarray, commanded_actions: np.ndarray
) -> np.ndarray:
    episode_ids = np.asarray(episode_ids)
    actions = np.asarray(commanded_actions, dtype=np.float32)
    previous = np.zeros_like(actions)
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        previous[indices[1:]] = actions[indices[:-1]]
    return previous


def eligible_sequence_start_mask(
    episode_ids: np.ndarray,
    step_indices: np.ndarray,
    commanded_actions: np.ndarray,
    action_changed: np.ndarray,
    *,
    sequence_steps: int = 12,
    response_steps: int = 4,
) -> np.ndarray:
    """Mark windows containing a change followed by a complete response hold."""

    if sequence_steps <= response_steps or response_steps <= 0:
        raise ValueError("sequence must be longer than its response interval")
    episode_ids = np.asarray(episode_ids)
    step_indices = np.asarray(step_indices)
    actions = np.asarray(commanded_actions)
    changed = np.asarray(action_changed, dtype=bool)
    if not (
        len(episode_ids) == len(step_indices) == len(actions) == len(changed)
    ):
        raise ValueError("transition arrays must share one axis")
    eligible = np.zeros(len(episode_ids), dtype=bool)
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        order = np.argsort(step_indices[indices])
        indices = indices[order]
        local_changed = np.flatnonzero(changed[indices])
        for start in range(len(indices) - sequence_steps + 1):
            stop = start + sequence_steps
            for change in local_changed:
                response_stop = change + response_steps
                if start <= change and response_stop <= stop:
                    response = actions[indices[change:response_stop]]
                    if np.allclose(response, response[0], rtol=0.0, atol=1e-7):
                        eligible[indices[start]] = True
                        break
            if eligible[indices[start]]:
                continue
    return eligible
