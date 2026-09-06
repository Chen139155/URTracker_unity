import numpy as np

from v10_env.dynamics import PlanarTwoLinkArm


def test_endpoint_acceleration_matches_stationary_joint_mapping() -> None:
    arm = PlanarTwoLinkArm()
    arm.reset([0.2, 0.7], [0.0, 0.0])
    qdd = np.array([0.4, -0.1])

    np.testing.assert_allclose(
        arm.endpoint_acceleration(qdd),
        arm.jacobian() @ qdd,
    )


def test_endpoint_acceleration_includes_centripetal_term() -> None:
    arm = PlanarTwoLinkArm()
    arm.reset([0.0, 0.0], [1.0, 0.0])

    np.testing.assert_allclose(
        arm.endpoint_acceleration([0.0, 0.0]),
        [-(arm.p.upper_arm_length_m + arm.p.forearm_length_m), 0.0],
    )
