import numpy as np
import pytest

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_safety.safety_layer import SafetyConfig, SafetyLayer, SafetyState


BASE = ImpedanceParameters(
    k=np.array([600.0, 600.0]),
    d=np.array([225.0, 225.0]),
    m=np.array([100.0, 100.0]),
)


def _layer() -> SafetyLayer:
    contract = ActionContract(
        "kd_v1",
        rate_limits_per_second={"delta_k": 100.0, "delta_d": 100.0},
    )
    return SafetyLayer(
        action_contract=contract,
        base_parameters=BASE,
        config=SafetyConfig(
            force_threshold_n=30.0,
            protect_hold_seconds=1.0,
            recovery_seconds=0.5,
            protective_stiffness_multiplier=4.0,
        ),
    )


def test_protection_is_not_overwritten_and_recovers_to_latest_policy() -> None:
    layer = _layer()
    normal = layer.step(
        timestamp_seconds=0.0,
        dt_seconds=0.02,
        measured_force_xy_n=[0.0, 0.0],
        raw_policy_action=[0.1, 0.0],
    )
    np.testing.assert_allclose(normal.applied_parameters.k, [660.0, 660.0])

    triggered = layer.step(
        timestamp_seconds=0.02,
        dt_seconds=0.02,
        measured_force_xy_n=[31.0, 0.0],
        raw_policy_action=[0.2, 0.0],
    )
    assert triggered.state is SafetyState.PROTECT_HOLD
    np.testing.assert_allclose(triggered.policy_parameters.k, [720.0, 720.0])
    np.testing.assert_allclose(triggered.applied_parameters.k, [2880.0, 2880.0])

    held = layer.step(
        timestamp_seconds=0.50,
        dt_seconds=0.48,
        measured_force_xy_n=[0.0, 0.0],
        raw_policy_action=[-0.1, 0.0],
    )
    assert held.state is SafetyState.PROTECT_HOLD
    assert held.policy_command_suppressed
    np.testing.assert_allclose(held.policy_parameters.k, [540.0, 540.0])
    np.testing.assert_allclose(held.applied_parameters.k, [2880.0, 2880.0])

    recovering = layer.step(
        timestamp_seconds=1.03,
        dt_seconds=0.53,
        measured_force_xy_n=[0.0, 0.0],
        raw_policy_action=[-0.1, 0.0],
    )
    assert recovering.state is SafetyState.RECOVER
    np.testing.assert_allclose(recovering.applied_parameters.k, [2880.0, 2880.0])

    recovered = layer.step(
        timestamp_seconds=1.54,
        dt_seconds=0.51,
        measured_force_xy_n=[0.0, 0.0],
        raw_policy_action=[-0.1, 0.0],
    )
    assert recovered.state is SafetyState.NORMAL
    np.testing.assert_allclose(recovered.applied_parameters.k, [540.0, 540.0])


def test_force_during_hold_extends_hold_deadline() -> None:
    layer = _layer()
    layer.step(
        timestamp_seconds=0.0,
        dt_seconds=0.02,
        measured_force_xy_n=[31.0, 0.0],
        raw_policy_action=[0.0, 0.0],
    )
    extended = layer.step(
        timestamp_seconds=0.8,
        dt_seconds=0.8,
        measured_force_xy_n=[35.0, 0.0],
        raw_policy_action=[0.0, 0.0],
    )
    assert extended.hold_remaining_seconds == pytest.approx(1.0)
    still_held = layer.step(
        timestamp_seconds=1.2,
        dt_seconds=0.4,
        measured_force_xy_n=[0.0, 0.0],
        raw_policy_action=[0.0, 0.0],
    )
    assert still_held.state is SafetyState.PROTECT_HOLD


def test_model_failure_falls_back_to_baseline() -> None:
    layer = _layer()
    decision = layer.step(
        timestamp_seconds=0.0,
        dt_seconds=0.02,
        measured_force_xy_n=[0.0, 0.0],
        raw_policy_action=None,
        model_valid=False,
    )
    assert decision.state is SafetyState.MODEL_DISABLED
    np.testing.assert_allclose(decision.applied_parameters.k, BASE.k)
