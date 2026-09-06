from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_corrected_closed_loop_learnability_restart_v10 as restart


def _candidate(index: int, *, qualified: bool, margin: float, value: float):
    return {
        "first_action_index": index,
        "first_block_qualified": qualified,
        "first_block_signed_tracking_margin": margin,
        "discounted_therapeutic_return": value,
        "robot_task_support_impulse_n_s": float(index),
    }


def test_measured_best_uses_therapeutic_return_only_inside_qualified_set() -> None:
    candidates = [
        _candidate(0, qualified=False, margin=0.1, value=100.0),
        _candidate(1, qualified=True, margin=-0.1, value=2.0),
        _candidate(2, qualified=True, margin=-0.2, value=3.0),
    ]
    assert restart._measured_best_index(candidates) == (
        2,
        "qualified_therapeutic_return",
    )


def test_measured_best_uses_signed_margin_when_none_qualified() -> None:
    candidates = [
        _candidate(0, qualified=False, margin=0.3, value=100.0),
        _candidate(1, qualified=False, margin=0.1, value=-100.0),
        _candidate(2, qualified=False, margin=0.2, value=200.0),
    ]
    assert restart._measured_best_index(candidates) == (
        1,
        "recovery_tracking_margin",
    )


def test_branch_contract_is_two_checkpoints_eight_second_continuation() -> None:
    assert restart.BRANCH_DECISION_INDICES == (8, 24)
    assert restart.BRANCH_TOTAL_DECISIONS == 16
    assert (
        restart.BRANCH_TOTAL_DECISIONS
        * restart.THERAPEUTIC_DECISION_SECONDS
        == 8.0
    )
