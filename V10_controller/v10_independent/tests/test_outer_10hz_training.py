from __future__ import annotations

import inspect
import json
from pathlib import Path
import numpy as np
import pytest

from v10_policy.outer_timing import (
    OUTER_10HZ_HISTORY_4S_OUTCOME_0P5S,
    OuterTimingProfile,
)
from v10_policy.synchronous_episode_collection import (
    CollectedTransition,
    EpisodeWorkItem,
    merge_indexed_transitions_in_declared_order,
)


def test_10hz_profile_preserves_physical_time_semantics() -> None:
    timing = OUTER_10HZ_HISTORY_4S_OUTCOME_0P5S
    assert timing.physical_samples_per_decision == 5
    assert timing.history_steps == 40
    assert timing.evidence_decisions == 5
    assert timing.evidence_physical_samples == 25
    assert timing.episode_decisions == 250
    assert timing.physical_samples_per_episode == 1_250
    assert timing.replay_decisions == 246
    assert timing.replay_decision_indices == tuple(range(246))
    assert timing.exploration_hold_decisions == 20
    assert timing.learner_gamma == pytest.approx(0.9897937816869885)
    assert timing.environment_gamma == pytest.approx(0.9979919516614258)


def test_non_integral_scheduler_is_rejected() -> None:
    with pytest.raises(ValueError, match="physical samples per decision"):
        OuterTimingProfile(
            name="invalid20hz",
            physical_hz=50.0,
            policy_hz=20.0,
            episode_seconds=25.0,
            history_seconds=4.0,
            evidence_seconds=0.5,
            exploration_hold_seconds=2.0,
        )


def test_indexed_merge_accepts_only_full_horizon_transitions() -> None:
    items = (
        EpisodeWorkItem(4, "first", 1, 2),
        EpisodeWorkItem(7, "second", 3, 4),
    )
    indices = tuple(range(6))
    results = [
        tuple(
            CollectedTransition(
                item.global_episode_index,
                decision,
                item.level_key,
                {"value": (item.global_episode_index, decision)},
            )
            for item in reversed(items)
            for decision in reversed(indices)
        )
    ]
    merged = merge_indexed_transitions_in_declared_order(
        items, results, replay_decision_indices=indices
    )
    assert [row.payload["value"] for row in merged] == [
        (episode, decision) for episode in (4, 7) for decision in indices
    ]


def test_indexed_merge_rejects_trace_only_tail() -> None:
    item = EpisodeWorkItem(0, "level", 1, 2)
    rows = [
        CollectedTransition(0, decision, "level", {"value": decision})
        for decision in range(7)
    ]
    with pytest.raises(ValueError, match="unexpected=1"):
        merge_indexed_transitions_in_declared_order(
            (item,), (rows,), replay_decision_indices=range(6)
        )


def test_exploration_holds_each_target_for_two_seconds() -> None:
    import train_v10_10hz_common as common

    targets = common.persistent_exploration_targets(0)
    timing = common.TIMING
    assert targets.shape == (250,)
    assert np.isfinite(targets).all()
    assert np.max(np.abs(targets)) <= 1.0
    for start in range(0, 250, timing.exploration_hold_decisions):
        assert np.allclose(
            targets[start : min(start + timing.exploration_hold_decisions, 250)],
            targets[start],
        )


def test_therapy_reduction_is_held_for_exactly_five_decisions() -> None:
    import train_v10_10hz_common as common
    from v10_candidates.continuous_task_first import TaskMode

    hold = common.AssistanceReductionHold(5)
    outputs = [
        hold.apply(
            mode=TaskMode.THERAPY,
            proposed_residual=-0.2 - 0.1 * index,
            current_applied_residual=0.0,
        )
        for index in range(5)
    ]
    assert [value for value, _ in outputs] == [-0.2] * 5
    assert [status for _, status in outputs] == [
        "started_reduction",
        "holding_reduction",
        "holding_reduction",
        "holding_reduction",
        "holding_reduction",
    ]
    value, status = hold.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=-0.7,
        current_applied_residual=-0.2,
    )
    assert value == -0.7
    assert status == "started_reduction"


def test_therapy_reduction_hold_allows_immediate_assistance_increase() -> None:
    import train_v10_10hz_common as common
    from v10_candidates.continuous_task_first import TaskMode

    hold = common.AssistanceReductionHold(5)
    hold.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=-0.5,
        current_applied_residual=0.0,
    )
    value, status = hold.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=0.4,
        current_applied_residual=-0.5,
    )
    assert value == 0.4
    assert status == "interrupted_by_assistance_increase"
    assert hold.remaining == 0


def test_only_authorized_gaze_reduction_can_replace_and_restart_active_hold() -> None:
    import train_v10_10hz_common as common
    from v10_candidates.continuous_task_first import TaskMode

    ordinary = common.AssistanceReductionHold(5)
    ordinary.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=0.4,
        current_applied_residual=0.6,
    )
    value, status = ordinary.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=-0.8,
        current_applied_residual=0.4,
    )
    assert value == 0.4
    assert status == "holding_reduction"

    gaze = common.AssistanceReductionHold(5)
    gaze.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=0.4,
        current_applied_residual=0.6,
    )
    value, status = gaze.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=-0.8,
        current_applied_residual=0.4,
        allow_stronger_reduction_restart=True,
    )
    assert value == -0.8
    assert status == "restarted_stronger_reduction"
    assert gaze.target_residual == -0.8
    assert gaze.remaining == 4

    held, held_status = gaze.apply(
        mode=TaskMode.THERAPY,
        proposed_residual=-0.8,
        current_applied_residual=-0.8,
        allow_stronger_reduction_restart=True,
    )
    assert held == -0.8
    assert held_status == "holding_reduction"


def _replay_row(dim: int, history: int, level: str, role: str) -> dict:
    from v10_candidates.continuous_task_first import TaskMode

    return {
        "observations": np.zeros((history, dim), dtype=np.float32),
        "previous_actions": np.zeros((history, 1), dtype=np.float32),
        "valid": np.ones(history, dtype=np.float32),
        "action": 0.0,
        "current_applied_action": 0.0,
        "next_observations": np.zeros((history, dim), dtype=np.float32),
        "next_previous_actions": np.zeros((history, 1), dtype=np.float32),
        "next_valid": np.ones(history, dtype=np.float32),
        "next_applied_action": 0.0,
        "tracking_signed_margin": 0.0,
        "therapeutic_reward": 0.0,
        "mode": TaskMode.THERAPY,
        "next_mode": TaskMode.THERAPY,
        "terminated": False,
        "cell_key": level,
        "replay_role": role,
    }


def test_b_replay_does_not_retain_gaze_roles() -> None:
    from v10_policy.outer_10hz_replay import Outer10HzLevelReplay

    replay = Outer10HzLevelReplay(3, ("level",), condition="B", seed=2, capacity=8)
    replay.add(**_replay_row(3, 40, "level", "gaze_actionable"))
    assert replay.counts_by_role() == {
        "gaze_actionable": 0,
        "gaze_consequence": 0,
        "ordinary_closed_loop": 1,
    }


def test_mild_onset_starts_actionable_window_before_same_event_becomes_severe() -> None:
    import train_v10_10hz_common as common

    deadline, consequence = common.gaze_role_updates(
        (
            {
                "time_seconds": 0.80,
                "gaze_event_onset": True,
                "gaze_attention_state": "mild",
                "candidate_response_triggered": False,
            },
            {
                "time_seconds": 0.82,
                "gaze_event_onset": False,
                "gaze_attention_state": "severe",
                "candidate_response_triggered": False,
            },
        ),
        reaction_delay_seconds=0.08,
    )
    assert deadline == pytest.approx(0.88)
    assert not consequence


def test_response_consequence_uses_the_wrappers_physical_trigger_array() -> None:
    import train_v10_10hz_common as common

    _, consequence = common.gaze_role_updates(
        ({"time_seconds": 1.0, "gaze_event_onset": False},),
        reaction_delay_seconds=0.08,
        response_triggered=(False, True, True),
    )
    assert consequence


def test_episode_role_marker_reads_the_wrappers_merged_physical_trace_key() -> None:
    import train_v10_10hz_common as common

    source = inspect.getsource(common.run_episode)
    assert 'info.get("macro_paper_physical_trace"' in source


def test_real_wrapped_episode_produces_actionable_and_consequence_gaze_roles(
    tmp_path: Path,
) -> None:
    import run_v10_10hz_stage1_small_ab as stage1
    import train_k30_continuous_nine_cell_reproduction_v10 as mechanism
    import train_v10_10hz_common as common
    import train_v10_final_balanced_72_level_rehabilitation as legacy72
    from v10_bridge.action_contract import ActionContract

    event = json.loads(stage1.EVENT_REGISTRATION.read_text(encoding="utf-8"))[
        "events"
    ][0]
    scenario = stage1._evaluation_scenario(event)
    config = legacy72.k30._temporary_k30_config()
    env = common.single_scenario_env(
        config,
        scenario,
        scheduler_seed=17,
        allowed_gaze_trials={int(event["source_index"])},
        record=True,
    )

    class Collector:
        def __init__(self) -> None:
            self.rows = []

        def add(self, **kwargs) -> None:
            self.rows.append(dict(kwargs))

    collector = Collector()
    recorder = mechanism.RunRecorder(root=tmp_path)
    contract = ActionContract(config.action_profile)
    neutral = float(contract.residual_to_normalized([0.0])[0])
    reduced = float(contract.residual_to_normalized([-0.8])[0])
    targets = np.full(common.TIMING.episode_decisions, neutral, dtype=np.float64)
    onset_decision = int(round(float(event["event_onset_seconds"]) * 10.0))
    targets[onset_decision:] = reduced
    try:
        common.run_episode(
            env=env,
            config=config,
            learner=None,
            replay=collector,
            recorder=recorder,
            episode_index=0,
            split="real_wrapper_gaze_role_integration",
            exploration_targets=targets,
            deterministic=False,
            reset_seed=17,
        )
    finally:
        env.close()
        recorder.close()

    roles = [row["replay_role"] for row in collector.rows]
    assert "gaze_actionable" in roles
    assert "gaze_consequence" in roles
