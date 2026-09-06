from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_v10_10hz_a_compile as benchmark


def test_compile_benchmark_uses_active_ten_hz_workload():
    assert benchmark.base.OBSERVATION_DIM == 13
    assert benchmark.base.BATCH_SIZE == 72
    assert benchmark.base.HISTORY_STEPS == 40
    assert benchmark.common.TIMING.policy_hz == 10.0
    assert benchmark.common.TIMING.episode_decisions == 250
    assert benchmark.common.TIMING.replay_decisions == 246


def test_compile_changes_only_forward_execution_of_existing_critics():
    assert benchmark.COMPILED_ATTRIBUTES == (
        "tracking_critics",
        "therapeutic_critics",
        "target_tracking_critics",
        "target_therapeutic_critics",
    )
    assert benchmark.MIN_ACCEPTED_SPEEDUP == 1.10
