from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import confirm_v10_frozen_final_policy as confirmation  # noqa: E402


def test_confirmation_declares_nine_patients_across_four_contexts() -> None:
    cases = confirmation.confirmation_cases()
    patients = Counter(
        confirmation.final.patient_key(
            case.scenario.ability, case.scenario.response_branch
        )
        for case in cases
    )

    assert len(cases) == 36
    assert len(patients) == 9
    assert set(patients.values()) == {4}
    assert {case.context.name for case in cases} == {"C1", "C2", "C3", "C4"}


def test_confirmation_job_order_is_complete_and_balanced() -> None:
    jobs = confirmation.ordered_confirmation_jobs()

    assert len(jobs) == 108
    assert len(set(jobs)) == 108
    for case_index in range(36):
        assert Counter(
            controller for index, controller in jobs if index == case_index
        ) == Counter(confirmation.CONTROLLERS)


def test_confirmation_and_long_sources_are_disjoint_from_prior_partitions() -> None:
    prior = (
        confirmation.SOURCE_TRAIN
        | confirmation.SOURCE_VALIDATION
        | confirmation.SOURCE_TEST
    )

    assert confirmation.CONFIRMATION_SOURCES.isdisjoint(prior)
    assert confirmation.LONG_SOURCES.isdisjoint(prior)
    assert confirmation.CONFIRMATION_STABLE_SOURCES.isdisjoint(
        confirmation.LONG_STABLE_SOURCES
    )
    assert confirmation.CONFIRMATION_LAPSE_SOURCES == frozenset({51, 61})
    assert confirmation.LONG_LAPSE_SOURCES == frozenset({51, 61})


def test_each_context_has_compatible_registered_source_class() -> None:
    assert [context.stable_gaze_sources for context in confirmation.CONTEXTS] == [
        frozenset({36, 40}),
        frozenset({42, 45}),
        frozenset({46, 47}),
        frozenset({53, 58}),
    ]
    assert [context.lapse_gaze_sources for context in confirmation.CONTEXTS] == [
        frozenset({51}),
        frozenset({51}),
        frozenset({61}),
        frozenset({61}),
    ]


def test_preflight_and_checkpoint_identity_pass() -> None:
    result = confirmation.preflight()

    assert result["all_passed"]
    assert all(result["gates"].values())
    assert result["source_checkpoint_sha256"] == (
        confirmation.EXPECTED_CHECKPOINT_SHA256
    )


def test_long_stage_has_one_scenario_per_patient() -> None:
    scenarios = confirmation.long_scenarios()
    patients = {
        confirmation.final.patient_key(value.ability, value.response_branch)
        for value in scenarios
    }

    assert len(scenarios) == 9
    assert len(patients) == 9
    assert len({value.initial_phase_rad for value in scenarios}) == 9


def test_long_completion_uses_decision_budget_not_truncation_flag() -> None:
    episodes = [
        {"decision_count": 600, "completed_by_time_limit": False}
        for _ in range(9)
    ]

    assert confirmation._long_decision_budget_complete(episodes)
