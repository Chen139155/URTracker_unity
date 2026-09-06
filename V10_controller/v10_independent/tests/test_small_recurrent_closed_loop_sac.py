from pathlib import Path

from scripts.train_small_recurrent_closed_loop_sac_v10 import (
    ABILITIES,
    EVALUATION_SEED,
    _ability_pairing_audit,
    _scenario_set,
)
from v10_env.behavior import BEHAVIOR_PROFILE_NAMES
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import make_complete_session_env


def test_small_recurrent_training_scenarios_cover_only_independent_profiles() -> None:
    training = _scenario_set(validation=False)
    validation = _scenario_set(validation=True)

    assert len(training) == 24
    assert len(validation) == 12
    assert {scenario.ability for scenario in training} == set(ABILITIES)
    assert {scenario.behavior_profile for scenario in training} == set(
        BEHAVIOR_PROFILE_NAMES
    )
    assert {scenario.trajectory_period_seconds for scenario in training} == {
        8.0,
        11.0,
    }
    assert {scenario.trajectory_period_seconds for scenario in validation} == {
        9.5
    }
    assert not {
        (scenario.initial_phase_rad, scenario.trajectory_period_seconds)
        for scenario in training
    }.intersection(
        {
            (scenario.initial_phase_rad, scenario.trajectory_period_seconds)
            for scenario in validation
        }
    )


def test_small_recurrent_scenarios_pair_abilities_by_task_and_behavior() -> None:
    for validation in (False, True):
        scenarios = _scenario_set(validation=validation)
        groups: dict[int, list] = {}
        for scenario in scenarios:
            groups.setdefault(scenario.group_id, []).append(scenario)

        expected_group_count = 4 if validation else 8
        assert len(groups) == expected_group_count
        for selected in groups.values():
            assert len(selected) == len(ABILITIES)
            assert {scenario.ability for scenario in selected} == set(ABILITIES)
            assert len({scenario.seed for scenario in selected}) == 1
            assert len({scenario.behavior_profile for scenario in selected}) == 1
            assert len({scenario.initial_phase_rad for scenario in selected}) == 1
            assert len(
                {scenario.trajectory_period_seconds for scenario in selected}
            ) == 1


def test_validation_resets_preserve_exact_ability_pair_provenance() -> None:
    root = Path(__file__).parents[1]
    config = V10EnvConfig.from_yaml(root / "configs" / "v10_default.yaml")
    scenarios = _scenario_set(validation=True)
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48, 56)),
    )
    rows = []
    try:
        for episode_index in range(2 * len(scenarios)):
            _, info = env.reset(
                seed=EVALUATION_SEED if episode_index == 0 else None
            )
            rows.append(
                {
                    "scenario_group_id": int(
                        info["training_scenario_group_id"]
                    ),
                    "schedule_epoch": int(info["training_schedule_epoch"]),
                    "declared_scenario_seed": int(
                        info["training_declared_scenario_seed"]
                    ),
                    "episode_seed": int(info["training_episode_seed"]),
                    "gaze_source_sequence_index": int(
                        info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        info["training_gaze_source_start_index"]
                    ),
                    "ability": float(info["episode_initial_ability"]),
                    "behavior_profile": str(info["episode_behavior_profile"]),
                    "initial_phase_rad": float(info["initial_phase_rad"]),
                    "trajectory_period_seconds": float(
                        info["trajectory_period_seconds"]
                    ),
                }
            )
    finally:
        env.close()

    audit = _ability_pairing_audit(rows)
    assert audit["pair_group_count"] == 8
    assert audit["failed_pair_group_count"] == 0
    assert audit["all_ability_pairs_exact"]

    by_group_epoch = {
        (row["scenario_group_id"], row["schedule_epoch"]): row["episode_seed"]
        for row in rows
    }
    for group_id in {row["scenario_group_id"] for row in rows}:
        assert by_group_epoch[(group_id, 0)] != by_group_epoch[(group_id, 1)]
