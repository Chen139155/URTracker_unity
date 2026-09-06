"""Deterministic planning and merge guards for parallel complete episodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class EpisodeWorkItem:
    global_episode_index: int
    level_key: str
    environment_seed: int
    policy_seed: int
    payload: Any = None


@dataclass(frozen=True)
class CollectedTransition:
    global_episode_index: int
    decision_index: int
    level_key: str
    payload: dict[str, Any]


def partition_complete_episodes(
    items: Sequence[EpisodeWorkItem], worker_count: int
) -> tuple[tuple[EpisodeWorkItem, ...], ...]:
    """Assign whole episodes round-robin while retaining declared order."""

    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    indices = [item.global_episode_index for item in items]
    if len(indices) != len(set(indices)):
        raise ValueError("global episode indices must be unique")
    workers: list[list[EpisodeWorkItem]] = [[] for _ in range(worker_count)]
    for offset, item in enumerate(items):
        workers[offset % worker_count].append(item)
    return tuple(tuple(worker) for worker in workers if worker)


def merge_transitions_in_declared_order(
    items: Sequence[EpisodeWorkItem],
    worker_results: Iterable[Iterable[CollectedTransition]],
    *,
    decisions_per_episode: int,
) -> tuple[CollectedTransition, ...]:
    """Make worker completion order irrelevant to replay insertion order."""

    if decisions_per_episode <= 0:
        raise ValueError("decisions_per_episode must be positive")
    declared = {item.global_episode_index: item for item in items}
    rows = [row for result in worker_results for row in result]
    keys = [(row.global_episode_index, row.decision_index) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("parallel collection returned duplicate transitions")
    expected = {
        (item.global_episode_index, decision)
        for item in items
        for decision in range(decisions_per_episode)
    }
    if set(keys) != expected:
        missing = len(expected - set(keys))
        unexpected = len(set(keys) - expected)
        raise ValueError(
            f"parallel collection coverage mismatch: missing={missing}, "
            f"unexpected={unexpected}"
        )
    for row in rows:
        item = declared[row.global_episode_index]
        if row.level_key != item.level_key:
            raise ValueError("transition level does not match the declared episode")
    order = {item.global_episode_index: offset for offset, item in enumerate(items)}
    return tuple(
        sorted(rows, key=lambda row: (order[row.global_episode_index], row.decision_index))
    )


def merge_indexed_transitions_in_declared_order(
    items: Sequence[EpisodeWorkItem],
    worker_results: Iterable[Iterable[CollectedTransition]],
    *,
    replay_decision_indices: Sequence[int],
) -> tuple[CollectedTransition, ...]:
    """Merge a declared subset when trailing decisions are trace-only.

    The 10 Hz profile logs 250 decisions, but the final four cannot receive a
    complete following 0.5-second tracking target and therefore cannot enter
    replay.  Keeping the eligible indices explicit prevents decision count
    from being confused with replay-transition count.
    """

    indices = tuple(int(value) for value in replay_decision_indices)
    if not indices or len(indices) != len(set(indices)) or min(indices) < 0:
        raise ValueError("replay decision indices must be unique and non-negative")
    declared = {item.global_episode_index: item for item in items}
    rows = [row for result in worker_results for row in result]
    keys = [(row.global_episode_index, row.decision_index) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("parallel collection returned duplicate transitions")
    expected = {
        (item.global_episode_index, decision)
        for item in items
        for decision in indices
    }
    if set(keys) != expected:
        raise ValueError(
            "parallel collection coverage mismatch: "
            f"missing={len(expected - set(keys))}, "
            f"unexpected={len(set(keys) - expected)}"
        )
    for row in rows:
        item = declared.get(row.global_episode_index)
        if item is None or row.level_key != item.level_key:
            raise ValueError("transition level does not match the declared episode")
    order = {item.global_episode_index: offset for offset, item in enumerate(items)}
    return tuple(
        sorted(rows, key=lambda row: (order[row.global_episode_index], row.decision_index))
    )
