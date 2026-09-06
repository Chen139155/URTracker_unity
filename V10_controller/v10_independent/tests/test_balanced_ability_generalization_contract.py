from __future__ import annotations

from scripts.train_balanced_ability_generalization_sac_v10 import (
    INITIAL_TRACKING_ERROR_M,
    TEST_FACTOR_KEYS,
    TRAIN_EPISODES_PER_FACTOR,
    TRAIN_FACTOR_KEYS,
    test_scenarios as ability_test_scenarios,
    training_scenarios,
    validation_scenarios,
)


def test_balanced_ability_contract_is_six_train_three_unseen() -> None:
    training = training_scenarios()
    validation = validation_scenarios()
    test = ability_test_scenarios()

    assert len(TRAIN_FACTOR_KEYS) == 6
    assert len(TEST_FACTOR_KEYS) == 3
    assert len(training) == 48
    assert len(validation) == 12
    assert len(test) == 6
    assert TRAIN_EPISODES_PER_FACTOR == 24
    assert {scenario.ability for scenario in training} == {0.2, 0.8}
    assert {scenario.ability for scenario in test} == {0.5}
    assert all(
        scenario.initial_tracking_error_m == INITIAL_TRACKING_ERROR_M
        for scenario in (*training, *validation, *test)
    )


def test_training_cells_have_equal_task_context_coverage() -> None:
    counts = {key: 0 for key in TRAIN_FACTOR_KEYS}
    for scenario in training_scenarios():
        key = f"ability={scenario.ability:.2f}__behavior={scenario.response_branch}"
        counts[key] += 1
    assert set(counts.values()) == {8}
