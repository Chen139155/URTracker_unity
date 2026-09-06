"""Deployment-side adapter using the same contracts as the training env."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from .action_contract import ActionContract, ImpedanceParameters
from .observation_contract import ObservationContract


@dataclass(frozen=True)
class AdapterOutput:
    observation: np.ndarray
    normalized_action: np.ndarray
    residual_action: np.ndarray
    parameters: ImpedanceParameters


class DeploymentAdapter:
    """Convert raw fields to an applied residual without silent defaults."""

    def __init__(
        self,
        *,
        observation_contract: ObservationContract,
        action_contract: ActionContract,
        base_parameters: ImpedanceParameters,
        predictor: Callable[[np.ndarray], Sequence[float]],
    ) -> None:
        self.observation_contract = observation_contract
        self.action_contract = action_contract
        self.base_parameters = base_parameters
        self.predictor = predictor

    def infer(self, raw_observation: Mapping[str, float]) -> AdapterOutput:
        observation = self.observation_contract.normalize(raw_observation)
        normalized_action = np.asarray(
            self.predictor(observation), dtype=np.float64
        )
        residual_action = self.action_contract.normalized_to_residual(
            normalized_action
        )
        parameters = self.action_contract.map_to_parameters(
            residual_action, self.base_parameters
        )
        return AdapterOutput(
            observation=observation,
            normalized_action=normalized_action,
            residual_action=residual_action,
            parameters=parameters,
        )
