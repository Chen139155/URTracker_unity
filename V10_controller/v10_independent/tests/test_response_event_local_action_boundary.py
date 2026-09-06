from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_k30_response_event_local_action_boundary_v10.py"
SPEC = importlib.util.spec_from_file_location("response_boundary", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_actor_branch_is_never_overridden() -> None:
    assert module.intervention_target(
        target_residual=None, decision_index=10, start_decision=10
    ) is None


def test_fixed_branch_covers_exactly_two_decisions() -> None:
    values = [
        module.intervention_target(
            target_residual=-0.4, decision_index=index, start_decision=7
        )
        for index in range(6, 11)
    ]
    assert values == [None, -0.4, -0.4, None, None]


def test_fixed_branch_waits_for_event_boundary() -> None:
    assert module.intervention_target(
        target_residual=-0.8, decision_index=4, start_decision=None
    ) is None


def test_prefix_hash_ignores_branch_metadata() -> None:
    actor = [{"decision_index": 0, "value": 1.0, "diagnostic_branch": "actor"}]
    fixed = [
        {
            "decision_index": 0,
            "value": 1.0,
            "diagnostic_branch": "residual_m0p8",
            "diagnostic_target_residual": -0.8,
        }
    ]
    assert module._prefix_hash(actor, 1) == module._prefix_hash(fixed, 1)


def test_response_time_comes_from_ordered_trace() -> None:
    trace = [
        {"candidate_response_time_seconds_trace": [None, None]},
        {"candidate_response_time_seconds_trace": [4.72, 4.72]},
    ]
    assert module._response_time_seconds(trace) == 4.72
