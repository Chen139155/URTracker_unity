from __future__ import annotations

import numpy as np
import pytest

from v10_candidates.balanced_recurrent_replay import (
    BalancedEpisodeSequenceReplay,
)


def _episode(index: int) -> dict[str, np.ndarray]:
    observations = np.full((51, 13), float(index), dtype=np.float32)
    actions = np.zeros((50, 1), dtype=np.float32)
    components = np.zeros((50, 3), dtype=np.float64)
    terminated = np.zeros(50, dtype=bool)
    truncated = np.zeros(50, dtype=bool)
    truncated[-1] = True
    return {
        "observations": observations,
        "commanded_actions": actions,
        "executed_actions": actions.copy(),
        "rewards": components.sum(axis=1),
        "reward_components": components,
        "terminated": terminated,
        "truncated": truncated,
    }


def test_balanced_replay_requires_complete_episode_set() -> None:
    replay = BalancedEpisodeSequenceReplay(13, 1, expected_episode_count=2)
    replay.add_episode(
        session_id="episode-0", scenario_group_id="group", **_episode(0)
    )
    with pytest.raises(RuntimeError, match="complete declared episode set"):
        replay.sample(1)


def test_balanced_replay_cycles_episodes_and_starts() -> None:
    replay = BalancedEpisodeSequenceReplay(
        13, 1, expected_episode_count=3, seed=17
    )
    for index in range(3):
        replay.add_episode(
            session_id=f"episode-{index}",
            scenario_group_id="group",
            **_episode(index),
        )
    batches = [replay.sample(7) for _ in range(19)]
    audit = replay.sampling_audit()
    assert audit["total_draw_count"] == 133
    assert audit["episode_draw_count_span"] <= 1
    assert audit["maximum_within_episode_start_count_span"] <= 1
    assert all(
        np.all(np.diff(batch.decision_indices, axis=1) == 1)
        for batch in batches
    )
    for batch in batches:
        for row, session_id in zip(
            batch.observations, batch.session_ids, strict=True
        ):
            assert np.all(row == float(session_id.split("-")[-1]))


def test_balanced_replay_freezes_episode_membership_after_sampling() -> None:
    replay = BalancedEpisodeSequenceReplay(13, 1, expected_episode_count=1)
    replay.add_episode(
        session_id="episode-0", scenario_group_id="group", **_episode(0)
    )
    replay.sample(1)
    with pytest.raises(RuntimeError, match="after balanced sampling starts"):
        replay.add_episode(
            session_id="episode-1", scenario_group_id="group", **_episode(1)
        )
