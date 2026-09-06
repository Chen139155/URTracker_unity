import numpy as np
import pytest

from v10_bridge.action_contract import ActionContract, ImpedanceParameters


BASE = ImpedanceParameters(
    k=np.array([600.0, 600.0]),
    d=np.array([225.0, 225.0]),
    m=np.array([100.0, 100.0]),
)


def test_kd_profile_keeps_inertia_fixed() -> None:
    contract = ActionContract("kd_v1")
    mapped = contract.map_to_parameters([0.5, -0.1], BASE)
    np.testing.assert_allclose(mapped.k, [900.0, 900.0])
    np.testing.assert_allclose(mapped.d, [202.5, 202.5])
    np.testing.assert_allclose(mapped.m, BASE.m)
    assert contract.dimension == 2
    assert not contract.includes_inertia


def test_experimental_kdm_profile_changes_inertia() -> None:
    contract = ActionContract("kdm_experimental_v1")
    mapped = contract.map_to_parameters([0.0, 0.0, 0.25], BASE)
    np.testing.assert_allclose(mapped.m, [125.0, 125.0])
    assert contract.includes_inertia


def test_fixed_inertia_profile_enables_inertia_without_delta_m() -> None:
    contract = ActionContract("kd_fixed_inertia_v1")
    mapped = contract.map_to_parameters([0.5, -0.1], BASE)
    np.testing.assert_allclose(mapped.k, [900.0, 900.0])
    np.testing.assert_allclose(mapped.d, [202.5, 202.5])
    np.testing.assert_allclose(mapped.m, BASE.m)
    assert contract.dimension == 2
    assert contract.includes_inertia


def test_coupled_damping_profile_preserves_baseline_damping_ratio() -> None:
    contract = ActionContract("k_damping_coupled_fixed_inertia_v1")
    mapped = contract.map_to_parameters([0.44], BASE)
    np.testing.assert_allclose(mapped.k, BASE.k * 1.44)
    np.testing.assert_allclose(mapped.d, BASE.d * 1.2)
    np.testing.assert_allclose(mapped.m, BASE.m)
    np.testing.assert_allclose(
        mapped.d / (2.0 * np.sqrt(mapped.k * mapped.m)),
        BASE.d / (2.0 * np.sqrt(BASE.k * BASE.m)),
    )
    assert contract.dimension == 1
    assert contract.includes_inertia


def test_range_calibrated_profile_expands_only_the_stiffness_lower_bound() -> None:
    legacy = ActionContract("k_damping_coupled_fixed_inertia_v1")
    current = ActionContract("k_coupled_d_fixed_m_dk_m080_p100")
    assert legacy.bounds["delta_k"] == (-0.40, 1.00)
    assert current.bounds["delta_k"] == (-0.80, 1.00)
    assert legacy.calibration_residual_grid == (
        -0.40,
        -0.20,
        0.0,
        0.50,
        1.00,
    )
    assert current.calibration_residual_grid == (
        -0.80,
        -0.60,
        -0.40,
        -0.20,
        0.0,
        0.50,
        1.00,
    )
    np.testing.assert_allclose(
        current.normalized_to_residual([-1.0]),
        [-0.80],
    )
    mapped = current.map_to_parameters([-0.60], BASE)
    np.testing.assert_allclose(mapped.k, BASE.k * 0.40)
    np.testing.assert_allclose(mapped.d, BASE.d * np.sqrt(0.40))
    np.testing.assert_allclose(mapped.m, BASE.m)


def test_upper_range_profile_extends_only_positive_stiffness_headroom() -> None:
    previous = ActionContract("k_coupled_d_fixed_m_dk_m080_p100")
    current = ActionContract("k_coupled_d_fixed_m_dk_m080_p120")
    assert previous.bounds["delta_k"] == (-0.80, 1.00)
    assert current.bounds["delta_k"] == (-0.80, 1.20)
    assert current.calibration_residual_grid == (
        -0.80,
        -0.60,
        -0.40,
        -0.20,
        0.0,
        0.50,
        1.00,
        1.20,
    )
    np.testing.assert_allclose(
        current.normalized_to_residual([-1.0]),
        [-0.80],
    )
    np.testing.assert_allclose(
        current.normalized_to_residual([1.0]),
        [1.20],
    )
    np.testing.assert_allclose(
        current.residual_to_normalized([1.20]),
        [1.0],
    )
    mapped = current.map_to_parameters([1.20], BASE)
    np.testing.assert_allclose(mapped.k, BASE.k * 2.20)
    np.testing.assert_allclose(mapped.d, BASE.d * np.sqrt(2.20))
    np.testing.assert_allclose(mapped.m, BASE.m)


def test_action_is_clipped_then_rate_limited_using_measured_dt() -> None:
    contract = ActionContract(
        "kd_v1",
        rate_limits_per_second={"delta_k": 1.0, "delta_d": 0.5},
    )
    result = contract.process(
        [2.0, 0.3],
        previous_action=[0.0, 0.0],
        dt_seconds=0.02,
    )
    np.testing.assert_allclose(result.clipped, [1.0, 0.3])
    np.testing.assert_allclose(result.applied, [0.02, 0.01])
    assert result.was_clipped
    assert result.was_rate_limited


@pytest.mark.parametrize(
    ("previous", "target", "expected"),
    [
        (-0.3217883348464966, 1.20, 1.20),
        (1.0897, -0.80, -0.80),
    ],
)
def test_rate_limited_endpoint_transition_remains_inside_residual_bounds(
    previous: float,
    target: float,
    expected: float,
) -> None:
    contract = ActionContract("k_coupled_d_fixed_m_dk_m080_p120")
    result = contract.process(
        [target],
        previous_action=[previous],
        dt_seconds=0.5,
    )

    assert result.applied[0] == expected
    normalized = contract.residual_to_normalized(result.applied)
    assert -1.0 <= normalized[0] <= 1.0


def test_residual_to_normalized_still_rejects_true_out_of_range_values() -> None:
    contract = ActionContract("k_coupled_d_fixed_m_dk_m080_p120")

    with pytest.raises(ValueError, match="delta_k lies outside its residual bounds"):
        contract.residual_to_normalized([1.200001])
    with pytest.raises(ValueError, match="delta_k lies outside its residual bounds"):
        contract.residual_to_normalized([-0.800001])


@pytest.mark.parametrize(
    ("residual", "expected_k"),
    [(-0.8, 300.0), (0.0, 450.0), (1.2, 800.0)],
)
def test_stage3_deployment_parameter_mapping_preserves_approved_anchors(
    residual: float, expected_k: float
) -> None:
    contract = ActionContract(
        "k_coupled_d_fixed_m_dk_m080_p120",
        parameter_mapping="stage3_piecewise_k300_k450_k800",
    )
    mapped = contract.map_to_parameters([residual], BASE)
    np.testing.assert_allclose(mapped.k, expected_k)
    np.testing.assert_allclose(mapped.d, 225.0 * np.sqrt(expected_k / 600.0))
    np.testing.assert_allclose(mapped.m, 100.0)


@pytest.mark.parametrize(
    ("residual", "expected_k"),
    [(-0.8, 6.0), (0.0, 30.0), (1.2, 60.0)],
)
def test_effect_aligned_simulation_mapping_preserves_native_anchors(
    residual: float, expected_k: float
) -> None:
    base = ImpedanceParameters(
        k=np.array([30.0, 30.0]),
        d=np.array([4.488365792853191, 4.488365792853191]),
        m=np.array([0.16787856242045548, 0.16787856242045548]),
    )
    contract = ActionContract(
        "k_coupled_d_fixed_m_dk_m080_p120",
        parameter_mapping="simulation_piecewise_k6_k30_k60",
    )
    mapped = contract.map_to_parameters([residual], base)
    np.testing.assert_allclose(mapped.k, expected_k)
    np.testing.assert_allclose(mapped.d, base.d * np.sqrt(expected_k / 30.0))
    np.testing.assert_allclose(mapped.m, base.m)


def test_action_contract_rejects_wrong_shape_and_nonfinite_values() -> None:
    contract = ActionContract("kd_v1")
    with pytest.raises(ValueError):
        contract.validate([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        contract.validate([np.nan, 0.0])


def test_normalized_policy_action_maps_to_asymmetric_residual_bounds() -> None:
    contract = ActionContract("kd_v1")
    positive = contract.normalized_to_residual([1.0, 1.0])
    negative = contract.normalized_to_residual([-1.0, -1.0])
    np.testing.assert_allclose(positive, [1.0, 0.30])
    np.testing.assert_allclose(negative, [-0.40, -0.15])
    np.testing.assert_allclose(
        contract.residual_to_normalized(positive), [1.0, 1.0]
    )
    np.testing.assert_allclose(
        contract.residual_to_normalized(negative), [-1.0, -1.0]
    )
