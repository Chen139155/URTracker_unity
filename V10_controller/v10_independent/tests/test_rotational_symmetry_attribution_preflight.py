from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_k30_rotational_symmetry_attribution_preflight_v10.py"
SPEC = importlib.util.spec_from_file_location("rotational_symmetry_preflight", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_fixed_target_has_exactly_two_intervention_decisions() -> None:
    values = [
        module.fixed_residual_target(
            target_residual=-0.6, decision_index=index, start_decision=5
        )
        for index in range(4, 9)
    ]
    assert values == [0.0, -0.6, -0.6, 0.0, 0.0]


def test_fixed_target_stays_at_k30_before_event() -> None:
    assert (
        module.fixed_residual_target(
            target_residual=-0.8, decision_index=10, start_decision=None
        )
        == 0.0
    )


def test_cartesian_impedance_is_rotation_equivariant() -> None:
    config = module.k30._temporary_k30_config()
    result = module.algebraic_rotation_check(config)
    assert result["passed"]
    assert result["maximum_absolute_error_n"] <= 1e-12


def test_declared_scenarios_share_gaze_mapping_and_seed() -> None:
    specs = [module._spec(phase) for phase in module.PHASES]
    assert {row["episode_seed"] for row in specs} == {module.PHYSICAL_SEED}
    assert {row["source_sequence_index"] for row in specs} == {module.GAZE_SOURCE}
    assert {row["source_start_index"] for row in specs} == {module.GAZE_START}


def test_response_support_uses_mechanical_task_basis() -> None:
    sample = {
        "mechanical_task_support_basis": "motion",
        "mechanical_robot_motion_support_n": 1.25,
        "mechanical_robot_correction_support_n": 2.5,
        "robot_task_support_n": 99.0,
    }
    assert module.boundary._mechanical_response_robot_support_n(sample) == 1.25
    sample["mechanical_task_support_basis"] = "correction"
    assert module.boundary._mechanical_response_robot_support_n(sample) == 2.5


def test_response_metrics_do_not_use_instantaneous_support_trace() -> None:
    row = {
        "applied_residual_trace": [-0.2, -0.2],
        "candidate_response_robot_support_n_trace": [2.0, 2.0],
        "robot_task_support_trace_n": [0.0, 0.0],
        "tracking_error_trace_m": [0.01, 0.01],
        "candidate_event_baseline_delta_k_trace": [0.0, 0.0],
        "candidate_event_baseline_robot_support_n_trace": [1.0, 1.0],
        "candidate_condition_elapsed_seconds_trace": [0.0, 0.0],
    }
    metrics = module.boundary._response_metrics([row, row], 0)
    assert metrics["residual_below_fraction"] == 1.0
    assert metrics["robot_support_below_fraction"] == 0.0
    assert metrics["joint_condition_fraction"] == 0.0
