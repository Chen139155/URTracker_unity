"""Validated weighted access to frozen behavior-patient replay data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from v10_bridge.action_contract import ActionContract
from v10_bridge.observation_contract import ObservationContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig

from .model_metadata import sha256_file
from .replay_testbench import (
    DEFAULT_JOINT_STATE_QUOTAS,
    JOINT_STATE_NAMES,
    ReplayTestbench,
    load_replay_testbench,
)


@dataclass(frozen=True)
class FrozenReplayBatch:
    """Learner-visible fields from one weighted replay sample."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminal_masks: np.ndarray
    indices: np.ndarray


@dataclass(frozen=True)
class FrozenReplaySummary:
    path: str
    split: str
    dataset_sha256: str
    transition_count: int
    observation_dimension: int
    action_dimension: int
    action_source: str
    weighted_joint_state_shares: Mapping[str, float]


class FrozenBehaviorReplay:
    """Frozen replay with contract validation and coverage-weighted sampling."""

    def __init__(
        self,
        *,
        source: Path,
        split: str,
        dataset: ReplayTestbench,
        config: V10EnvConfig,
    ) -> None:
        self.source = source
        self.split = split
        self.dataset = dataset
        self.config = config
        self._probabilities = self._validate_and_probabilities()

    @property
    def size(self) -> int:
        return self.dataset.size

    @property
    def probabilities(self) -> np.ndarray:
        return self._probabilities.copy()

    def weighted_joint_state_shares(self) -> dict[str, float]:
        codes = self.dataset.arrays["joint_state_codes"].astype(np.int64)
        return {
            name: float(np.sum(self._probabilities[codes == index]))
            for index, name in enumerate(JOINT_STATE_NAMES)
        }

    def summary(self) -> FrozenReplaySummary:
        arrays = self.dataset.arrays
        return FrozenReplaySummary(
            path=str(self.source.resolve()),
            split=self.split,
            dataset_sha256=sha256_file(self.source),
            transition_count=self.size,
            observation_dimension=int(arrays["observations"].shape[1]),
            action_dimension=int(arrays["commanded_actions"].shape[1]),
            action_source="commanded_actions",
            weighted_joint_state_shares=self.weighted_joint_state_shares(),
        )

    def sample(
        self,
        batch_size: int,
        *,
        rng: np.random.Generator,
    ) -> FrozenReplayBatch:
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        indices = rng.choice(
            self.size,
            size=int(batch_size),
            replace=True,
            p=self._probabilities,
        )
        arrays = self.dataset.arrays
        return FrozenReplayBatch(
            observations=np.asarray(arrays["observations"][indices], dtype=np.float32),
            actions=np.asarray(arrays["commanded_actions"][indices], dtype=np.float32),
            rewards=np.asarray(arrays["rewards"][indices], dtype=np.float32).reshape(-1, 1),
            next_observations=np.asarray(
                arrays["next_observations"][indices], dtype=np.float32
            ),
            terminal_masks=np.asarray(
                arrays["terminated"][indices], dtype=np.float32
            ).reshape(-1, 1),
            indices=np.asarray(indices, dtype=np.int64),
        )

    def _validate_and_probabilities(self) -> np.ndarray:
        manifest = self.dataset.manifest
        arrays = self.dataset.arrays
        expected_manifest = {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": self.config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": self.config.action_profile,
            "split": self.split,
        }
        mismatches = {
            name: (manifest.get(name), expected)
            for name, expected in expected_manifest.items()
            if manifest.get(name) != expected
        }
        if mismatches:
            raise ValueError(f"frozen replay manifest mismatch: {mismatches}")

        actual_hash = sha256_file(self.source)
        if manifest.get("dataset_sha256") != actual_hash:
            raise ValueError("frozen replay dataset hash does not match its manifest")

        validation = self.dataset.validate()
        if validation["numerical_failure_count"] != 0:
            raise ValueError("frozen replay contains numerical failures")
        if validation["robot_force_limited_count"] != 0:
            raise ValueError("frozen replay contains robot-force limiting")

        observation_contract = ObservationContract(
            self.config.observation_profile,
            scales=self.config.observation_scales,
        )
        action_contract = ActionContract(self.config.action_profile)
        expected_observation_shape = (self.size, observation_contract.dimension)
        expected_action_shape = (self.size, action_contract.dimension)
        if arrays["observations"].shape != expected_observation_shape:
            raise ValueError("frozen replay observation shape does not match contract")
        if arrays["next_observations"].shape != expected_observation_shape:
            raise ValueError("frozen replay next-observation shape does not match contract")
        if arrays["commanded_actions"].shape != expected_action_shape:
            raise ValueError("frozen replay commanded-action shape does not match contract")
        if arrays["actions"].shape != expected_action_shape:
            raise ValueError("frozen replay executed-action shape does not match contract")
        if list(manifest.get("observation_order", ())) != list(
            observation_contract.order
        ):
            raise ValueError("frozen replay observation order does not match contract")

        weights = np.asarray(arrays["sampling_weights"], dtype=np.float64)
        if weights.shape != (self.size,) or np.any(weights <= 0.0):
            raise ValueError("frozen replay sampling weights must be positive")
        probabilities = weights / np.sum(weights)

        manifest_quotas = np.asarray(
            manifest.get("joint_state_sampling_quotas", ()), dtype=np.float64
        )
        expected_quotas = np.asarray(DEFAULT_JOINT_STATE_QUOTAS, dtype=np.float64)
        if manifest_quotas.shape != expected_quotas.shape or not np.allclose(
            manifest_quotas, expected_quotas, rtol=0.0, atol=1e-12
        ):
            raise ValueError("frozen replay joint-state quotas do not match contract")
        codes = arrays["joint_state_codes"].astype(np.int64)
        realized_shares = np.asarray(
            [np.sum(probabilities[codes == index]) for index in range(4)]
        )
        if not np.allclose(
            realized_shares, expected_quotas, rtol=0.0, atol=1e-6
        ):
            raise ValueError("frozen replay weights do not realize declared quotas")
        return probabilities


def load_frozen_behavior_replay(
    path: str | Path,
    *,
    split: str,
    config: V10EnvConfig,
) -> FrozenBehaviorReplay:
    if split not in {"train", "validation"}:
        raise ValueError("frozen replay split must be train or validation")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return FrozenBehaviorReplay(
        source=source,
        split=split,
        dataset=load_replay_testbench(source),
        config=config,
    )
