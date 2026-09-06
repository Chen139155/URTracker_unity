from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_deployment_dynamics_transfer_pilot as pilot


def test_deployment_config_matches_approved_anchors_and_limits() -> None:
    config = pilot._deployment_config()
    result = pilot._preflight(config)
    assert result["all_passed"]
    assert result["anchors"] == {"-0.8": 300.0, "0.0": 450.0, "1.2": 800.0}


def test_nine_cells_are_equal_and_phase_balanced() -> None:
    scenarios = pilot._scenarios(pilot.TRAIN_SCENARIO_SEED)
    assert len(scenarios) == 9
    assert len({pilot._cell_key(row.ability, row.response_branch) for row in scenarios}) == 9
    phase_counts = {phase: 0 for phase in pilot.PHASES}
    for scenario in scenarios:
        phase = next(value for value in pilot.PHASES if np.isclose(value, scenario.initial_phase_rad))
        phase_counts[phase] += 1
    assert sorted(phase_counts.values()) == [2, 2, 2, 3]


def test_persistent_exploration_holds_four_decisions() -> None:
    targets = pilot._persistent_exploration(0)
    assert targets.shape == (50,)
    assert np.max(np.abs(targets)) <= 1.0
    assert all(
        np.allclose(targets[start : min(start + 4, 50)], targets[start])
        for start in range(0, 50, 4)
    )
