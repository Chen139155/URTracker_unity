import numpy as np

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_bridge.deployment_adapter import DeploymentAdapter
from v10_bridge.observation_contract import ObservationContract
from v10_bridge.replay_vectors import REPLAY_VECTORS


def _predictor(observation: np.ndarray) -> np.ndarray:
    return np.tanh(
        np.array(
            [
                0.7 * observation[0] - 0.2 * observation[6],
                0.5 * observation[2] + 0.1 * observation[7],
            ]
        )
    )


def test_training_and_deployment_contract_path_match_exactly() -> None:
    observation_contract = ObservationContract()
    action_contract = ActionContract("kd_v1")
    base = ImpedanceParameters(
        k=np.array([600.0, 600.0]),
        d=np.array([225.0, 225.0]),
        m=np.array([100.0, 100.0]),
    )
    adapter = DeploymentAdapter(
        observation_contract=observation_contract,
        action_contract=action_contract,
        base_parameters=base,
        predictor=_predictor,
    )
    for raw in REPLAY_VECTORS:
        training_observation = observation_contract.normalize(raw)
        training_normalized_action = _predictor(training_observation)
        training_residual = action_contract.normalized_to_residual(
            training_normalized_action
        )
        deployment = adapter.infer(raw)
        np.testing.assert_array_equal(
            deployment.observation, training_observation
        )
        np.testing.assert_allclose(
            deployment.normalized_action, training_normalized_action, atol=0.0
        )
        np.testing.assert_allclose(
            deployment.residual_action, training_residual, atol=0.0
        )
