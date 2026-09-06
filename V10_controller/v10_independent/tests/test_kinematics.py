import numpy as np

from v10_env.kinematics import AdjacentStepKinematics
from v10_env.timebase import FixedRateTimebase


def test_velocity_and_acceleration_use_adjacent_measured_dt() -> None:
    clock = FixedRateTimebase(50.0)
    estimator = AdjacentStepKinematics(2)

    first = estimator.update([0.0, 0.0], clock.update(100.0))
    second = estimator.update([0.02, 0.0], clock.update(100.02))
    third = estimator.update([0.05, 0.0], clock.update(100.05))

    assert not first.velocity_valid
    np.testing.assert_allclose(second.velocity_mps, [1.0, 0.0])
    assert second.velocity_valid and not second.acceleration_valid
    np.testing.assert_allclose(third.velocity_mps, [1.0, 0.0])
    np.testing.assert_allclose(third.acceleration_mps2, [0.0, 0.0], atol=1e-10)
    assert third.acceleration_valid


def test_invalid_timing_resets_derivative_chain() -> None:
    clock = FixedRateTimebase(50.0)
    estimator = AdjacentStepKinematics(2)
    estimator.update([0.0, 0.0], clock.update(0.0))
    estimator.update([0.02, 0.0], clock.update(0.02))
    late = estimator.update([1.0, 0.0], clock.update(1.0))
    assert not late.velocity_valid
    assert not late.acceleration_valid
