from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_final_balanced_72_level_rehabilitation as final  # noqa: E402


def test_final_contract_declares_all_72_unique_levels() -> None:
    scenarios = final.declared_training_scenarios(0)
    keys = [final.level_key(value) for value in scenarios]
    patients = Counter(
        final.patient_key(value.ability, value.response_branch)
        for value in scenarios
    )

    assert len(scenarios) == 72
    assert len(set(keys)) == 72
    assert len(patients) == 9
    assert set(patients.values()) == {8}


def test_persistent_exploration_is_bounded_and_holds_for_two_seconds() -> None:
    values = final.persistent_exploration_targets(7)

    assert values.shape == (50,)
    assert np.isfinite(values).all()
    assert np.max(np.abs(values)) <= 1.0
    for start in range(0, 50, 4):
        assert np.allclose(values[start : min(start + 4, 50)], values[start])


def test_preflight_budget_and_partitions_pass() -> None:
    result = final.preflight()

    assert result["all_passed"]
    assert all(result["gates"].values())


def test_level_schedule_changes_random_instances_but_not_declared_levels() -> None:
    first = final.declared_training_scenarios(0)
    second = final.declared_training_scenarios(1)

    assert {final.level_key(value) for value in first} == {
        final.level_key(value) for value in second
    }
    assert [value.seed for value in first] != [value.seed for value in second]
