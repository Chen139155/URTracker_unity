from __future__ import annotations

import numpy as np

from v10_candidates.robust_recurrent_sac import (
    RobustRecurrentSACLearner,
    StratifiedBalancedEpisodeReplay,
)


STRATA = ("stable", "responsive", "persistent")


def _episode(value: float) -> dict[str, np.ndarray]:
    observations = np.full((51, 13), value, dtype=np.float32)
    actions = np.full((50, 1), value / 10.0, dtype=np.float32)
    components = -np.full((50, 3), 0.01 + abs(value) * 0.001)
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


def _replay() -> StratifiedBalancedEpisodeReplay:
    replay = StratifiedBalancedEpisodeReplay(
        13,
        1,
        expected_episode_count=6,
        expected_strata=STRATA,
        seed=17,
    )
    for stratum_index, stratum in enumerate(STRATA):
        for episode_index in range(2):
            replay.add_episode(
                session_id=f"{stratum}-{episode_index}",
                scenario_group_id=stratum,
                **_episode(float(stratum_index + episode_index)),
            )
    return replay


def test_stratified_replay_balances_every_batch_and_full_draw_history() -> None:
    replay = _replay()
    for _ in range(11):
        batch = replay.sample(6)
        assert {name: batch.scenario_group_ids.count(name) for name in STRATA} == {
            name: 2 for name in STRATA
        }
    audit = replay.sampling_audit()
    assert audit["stratum_draw_count_span"] == 0
    assert set(audit["stratum_draw_counts"]) == set(STRATA)


def test_stratified_replay_rejects_nonmultiple_batch_size() -> None:
    replay = _replay()
    with np.testing.assert_raises(ValueError):
        replay.sample(5)


def test_robust_recurrent_update_uses_every_stratum_and_is_finite() -> None:
    replay = _replay()
    learner = RobustRecurrentSACLearner(
        13,
        1,
        expected_strata=STRATA,
        seed=23,
    )
    result = learner.update(replay.sample(6))
    assert result.all_finite
    assert learner.update_count == 1
    assert set(learner.last_robust_summary["critic_group_losses"]) == set(STRATA)
    assert set(learner.last_robust_summary["actor_group_losses"]) == set(STRATA)
    assert learner.last_robust_summary["worst_critic_stratum"] in STRATA
    assert learner.last_robust_summary["worst_actor_stratum"] in STRATA
