from __future__ import annotations

import numpy as np

from v10_candidates.balanced_recurrent_replay import FactorBalancedEpisodeReplay


def _episode(seed: int) -> dict[str, np.ndarray | str]:
    rng = np.random.default_rng(seed)
    rewards = rng.normal(size=50)
    components = np.column_stack((rewards, np.zeros((50, 2))))
    return {
        "session_id": f"session-{seed}",
        "scenario_group_id": f"group-{seed}",
        "observations": rng.normal(size=(51, 3)),
        "commanded_actions": rng.uniform(-1.0, 1.0, size=(50, 1)),
        "executed_actions": rng.uniform(-1.0, 1.0, size=(50, 1)),
        "rewards": rewards,
        "reward_components": components,
        "terminated": np.zeros(50, dtype=bool),
        "truncated": np.asarray([False] * 49 + [True]),
    }


def test_factor_replay_draws_each_patient_cell_equally() -> None:
    keys = tuple(f"patient-{index}" for index in range(6))
    replay = FactorBalancedEpisodeReplay(keys, 3, 1, seed=7)
    for index, key in enumerate(keys):
        replay.add_episode(key, **_episode(index))

    batch = replay.sample(per_factor_batch_size=6)
    audit = replay.audit()

    assert batch.observations.shape[0] == 36
    assert audit["episode_count_span"] == 0
    assert audit["sequence_draw_count_span"] == 0
    assert set(audit["episode_counts"].values()) == {1}
    assert set(audit["sequence_draw_counts"].values()) == {6}
