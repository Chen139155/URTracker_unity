import numpy as np
import pytest

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_env.impedance import compute_impedance_wrench


PARAMETERS = ImpedanceParameters(
    k=np.array([100.0, 100.0]),
    d=np.array([10.0, 10.0]),
    m=np.array([5.0, 5.0]),
)


def test_impedance_terms_sum_to_pre_limit_command() -> None:
    result = compute_impedance_wrench(
        parameters=PARAMETERS,
        target_position_m=[1.0, 0.0],
        endpoint_position_m=[0.0, 0.0],
        target_velocity_mps=[0.0, 0.0],
        endpoint_velocity_mps=[-1.0, 0.0],
        target_acceleration_mps2=[2.0, 0.0],
        endpoint_acceleration_mps2=[0.0, 0.0],
        include_inertia=True,
        axis_force_limit_n=[110.0, 110.0],
    )
    np.testing.assert_allclose(result.position_term_n, [100.0, 0.0])
    np.testing.assert_allclose(result.damping_term_n, [10.0, 0.0])
    np.testing.assert_allclose(result.inertia_term_n, [10.0, 0.0])
    np.testing.assert_allclose(
        result.pre_limit_n,
        result.position_term_n + result.damping_term_n + result.inertia_term_n,
    )
    np.testing.assert_allclose(result.pre_limit_n, [120.0, 0.0])
    np.testing.assert_allclose(result.applied_n, [110.0, 0.0])
    assert result.was_limited


def test_kd_branch_excludes_inertia_explicitly() -> None:
    result = compute_impedance_wrench(
        parameters=PARAMETERS,
        target_position_m=[0.0, 0.0],
        endpoint_position_m=[0.0, 0.0],
        target_velocity_mps=[0.0, 0.0],
        endpoint_velocity_mps=[0.0, 0.0],
        include_inertia=False,
    )
    np.testing.assert_allclose(result.inertia_term_n, [0.0, 0.0])


def test_kdm_branch_requires_acceleration_states() -> None:
    with pytest.raises(ValueError, match="acceleration states"):
        compute_impedance_wrench(
            parameters=PARAMETERS,
            target_position_m=[0.0, 0.0],
            endpoint_position_m=[0.0, 0.0],
            target_velocity_mps=[0.0, 0.0],
            endpoint_velocity_mps=[0.0, 0.0],
            include_inertia=True,
        )


def test_experimental_delta_m_changes_inertia_force_when_enabled() -> None:
    contract = ActionContract("kdm_experimental_v1")
    base = ImpedanceParameters(
        k=np.array([100.0, 100.0]),
        d=np.array([10.0, 10.0]),
        m=np.array([5.0, 5.0]),
    )
    nominal = contract.map_to_parameters([0.0, 0.0, 0.0], base)
    increased = contract.map_to_parameters([0.0, 0.0, 0.4], base)

    common = {
        "target_position_m": [0.0, 0.0],
        "endpoint_position_m": [0.0, 0.0],
        "target_velocity_mps": [0.0, 0.0],
        "endpoint_velocity_mps": [0.0, 0.0],
        "target_acceleration_mps2": [2.0, 0.0],
        "endpoint_acceleration_mps2": [0.0, 0.0],
        "include_inertia": True,
    }
    nominal_force = compute_impedance_wrench(parameters=nominal, **common)
    increased_force = compute_impedance_wrench(parameters=increased, **common)

    assert increased_force.inertia_term_n[0] > nominal_force.inertia_term_n[0]
    assert increased_force.pre_limit_n[0] > nominal_force.pre_limit_n[0]


def test_impedance_force_rate_limit_uses_physical_dt() -> None:
    result = compute_impedance_wrench(
        parameters=PARAMETERS,
        target_position_m=[1.0, -1.0],
        endpoint_position_m=[0.0, 0.0],
        target_velocity_mps=[0.0, 0.0],
        endpoint_velocity_mps=[0.0, 0.0],
        axis_force_limit_n=[15.0, 15.0],
        previous_applied_n=[0.0, 0.0],
        max_force_rate_nps=200.0,
        force_rate_dt_s=0.002,
    )
    np.testing.assert_allclose(result.applied_n, [0.4, -0.4])
    assert result.was_limited
    assert result.was_rate_limited
