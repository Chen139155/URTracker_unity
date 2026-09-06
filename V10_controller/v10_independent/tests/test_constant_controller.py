import numpy as np

from v10_bridge.action_contract import ActionContract
from v10_policy.controllers import ConstantResidualController


def test_constant_controller_returns_declared_physical_residual() -> None:
    contract = ActionContract("kd_v1")
    residual = np.array([-0.2, 0.15])
    controller = ConstantResidualController(contract, residual)
    normalized = controller.predict(np.zeros(9), {})
    np.testing.assert_allclose(
        contract.normalized_to_residual(normalized),
        residual,
        atol=1e-8,
    )
