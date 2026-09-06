from __future__ import annotations

import pytest

from v10_policy.evaluation_guard import assert_patient_specific_primary_gates


def test_patient_specific_primary_gates_accept_per_history_metrics() -> None:
    assert_patient_specific_primary_gates(
        {
            "validation_mean_regret_to_per_history_best_below_approved_limit": True,
            "test_per_history_selection_accuracy_above_approved_floor": True,
        }
    )


@pytest.mark.parametrize(
    "name",
    [
        "selection_beats_best_shared",
        "selection_beats_fixed_action",
        "selection_beats_uniform_random",
        "selection_beats_random_baseline",
    ],
)
def test_patient_specific_primary_gates_reject_baseline_gates(name: str) -> None:
    with pytest.raises(ValueError, match="descriptive only"):
        assert_patient_specific_primary_gates({name: True})
