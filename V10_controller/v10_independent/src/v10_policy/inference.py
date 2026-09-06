"""Validated deterministic inference and actual-model parity checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from stable_baselines3 import SAC

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_bridge.deployment_adapter import DeploymentAdapter
from v10_bridge.observation_contract import (
    ObservationContract,
    ObservationProfile,
    ObservationScales,
)
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)

from .model_metadata import sha256_file, sha256_mapping


def load_validated_sac(
    *,
    model_path: str | Path,
    metadata_path: str | Path,
    expected_observation_profile: str,
    expected_action_profile: str,
    expected_observation_contract_version: str = (
        OBSERVATION_CONTRACT_VERSION
    ),
    expected_action_contract_version: str = ACTION_CONTRACT_VERSION,
    config_path: str | Path | None = None,
    device: str = "cpu",
) -> tuple[SAC, dict[str, Any]]:
    model_file = Path(model_path)
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if metadata["model_sha256"] != sha256_file(model_file):
        raise ValueError("model hash does not match metadata")
    if metadata["observation_profile"] != expected_observation_profile:
        raise ValueError("observation profile does not match exported model")
    if metadata["action_profile"] != expected_action_profile:
        raise ValueError("action profile does not match exported model")
    if (
        metadata["observation_contract_version"]
        != expected_observation_contract_version
    ):
        raise ValueError(
            "observation contract version does not match exported model"
        )
    if (
        metadata["action_contract_version"]
        != expected_action_contract_version
    ):
        raise ValueError(
            "action contract version does not match exported model"
        )
    if metadata["deterministic_inference"] is not True:
        raise ValueError("deployment metadata must require deterministic inference")
    if config_path is not None:
        config_mapping = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if metadata["config_sha256"] != sha256_mapping(config_mapping):
            raise ValueError("config hash does not match model metadata")
    return SAC.load(str(model_file), device=device), metadata


def actual_model_parity(
    *,
    model: SAC,
    raw_observations: Iterable[Mapping[str, float]],
    observation_profile: str,
    action_profile: str,
    base_parameters: ImpedanceParameters,
    observation_scales: ObservationScales | None = None,
) -> dict[str, Any]:
    observation_contract = ObservationContract(
        ObservationProfile(observation_profile),
        scales=observation_scales,
    )
    action_contract = ActionContract(action_profile)

    def predictor(observation: np.ndarray) -> np.ndarray:
        action, _ = model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float64)

    adapter = DeploymentAdapter(
        observation_contract=observation_contract,
        action_contract=action_contract,
        base_parameters=base_parameters,
        predictor=predictor,
    )
    rows: list[dict[str, Any]] = []
    maximum_action_difference = 0.0
    maximum_observation_difference = 0.0
    for index, raw in enumerate(raw_observations):
        training_observation = observation_contract.normalize(raw)
        training_action = predictor(training_observation)
        deployment = adapter.infer(raw)
        observation_difference = float(
            np.max(np.abs(training_observation - deployment.observation))
        )
        action_difference = float(
            np.max(np.abs(training_action - deployment.normalized_action))
        )
        maximum_observation_difference = max(
            maximum_observation_difference, observation_difference
        )
        maximum_action_difference = max(
            maximum_action_difference, action_difference
        )
        rows.append(
            {
                "index": index,
                "observation_max_abs_difference": observation_difference,
                "action_max_abs_difference": action_difference,
                "normalized_action": training_action.tolist(),
                "residual_action": deployment.residual_action.tolist(),
            }
        )
    return {
        "row_count": len(rows),
        "maximum_observation_abs_difference": maximum_observation_difference,
        "maximum_action_abs_difference": maximum_action_difference,
        "rows": rows,
    }
