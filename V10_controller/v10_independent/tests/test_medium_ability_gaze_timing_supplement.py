from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_medium_ability_gaze_timing_supplement as supplement


def test_fixed_targets_change_only_declared_probe_window():
    config = supplement.legacy72.approved_simulation_config("A")
    baseline = supplement.fixed_targets(config)
    probe = supplement.fixed_targets(config, probe_start=188)
    changed = np.flatnonzero(~np.isclose(baseline, probe))
    np.testing.assert_array_equal(changed, np.arange(188, 193))


def test_medium_registration_axes_are_frozen_and_training_disjoint():
    assert supplement.ABILITY == 0.50
    assert supplement.SOURCE == 60
    assert supplement.SOURCE not in supplement.legacy72.TRAIN_GAZE
    assert supplement.PHASES == (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0)
