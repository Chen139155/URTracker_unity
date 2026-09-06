from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "train_v10_10hz_final_b",
    ROOT / "scripts" / "train_v10_10hz_final_b.py",
)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _row(action: float, mode: str = "qualified_continuous_actor") -> dict:
    return {
        "requested_delta_k": action,
        "selection_mode": mode,
        "start_time_seconds": 0.0,
        "end_time_seconds": 0.1,
    }


def _episode() -> dict:
    return {
        "ability": 0.5,
        "response_branch": "stable",
        "initial_phase_rad": 0.0,
        "trajectory_period_seconds": 8.0,
    }


def test_phase_correct_gate_accepts_actor_maintenance_with_headroom() -> None:
    rows = [
        _row(-0.2),
        _row(0.0),
        _row(0.3, "therapy_reduction_hold"),
        _row(1.2, "measured_recovery"),
        _row(1.2, "therapy_tracking_override"),
    ]
    result = runner._scientific_gate_from_episode_rows([(_episode(), rows)])

    assert result["all_passed"]
    assert result["distribution"]["count"] == 3
    assert result["distribution"]["exact_maximum_count"] == 0
    assert result["actor_path_count"] == 2


def test_historical_endpoint_collapse_is_persisted_before_stop(tmp_path: Path) -> None:
    rows = [_row(1.2) for _ in range(94)] + [_row(0.0) for _ in range(6)]
    result = runner._scientific_gate_from_episode_rows([(_episode(), rows)])

    assert not result["all_passed"]
    assert not result["gates"]["historical_endpoint_collapse_not_reproduced"]
    with pytest.raises(runner.ScientificEarlyStop):
        runner._persist_and_enforce_epoch_scientific_gate(
            tmp_path,
            epoch_number=2,
            result=result,
        )
    assert (tmp_path / "epoch_02_pre_update_scientific_gate.json").is_file()
    assert (tmp_path / "scientific_stop.json").is_file()
