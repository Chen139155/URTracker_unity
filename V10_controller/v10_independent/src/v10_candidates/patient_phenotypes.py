"""Isolated patient-level mechanical phenotypes for observability audits."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from v10_env.config import V10EnvConfig


class PhenotypeSplit(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True)
class JointCapacityPhenotype:
    """Persistent shoulder/elbow capacity fractions for one virtual patient."""

    name: str
    split: PhenotypeSplit
    shoulder_capacity_fraction: float
    elbow_capacity_fraction: float

    def __post_init__(self) -> None:
        fractions = self.capacity_fractions
        if not self.name:
            raise ValueError("phenotype name must not be empty")
        if not np.all(np.isfinite(fractions)) or np.any(
            (fractions <= 0.0) | (fractions > 1.0)
        ):
            raise ValueError("joint capacity fractions must be inside (0, 1]")

    @property
    def capacity_fractions(self) -> np.ndarray:
        return np.asarray(
            [
                self.shoulder_capacity_fraction,
                self.elbow_capacity_fraction,
            ],
            dtype=np.float64,
        )

    def apply(self, config: V10EnvConfig) -> V10EnvConfig:
        """Return an audit configuration without mutating the active default."""

        baseline = np.asarray(
            config.patient.maximum_active_joint_torque_n_m,
            dtype=np.float64,
        )
        capacities = baseline * self.capacity_fractions
        return replace(
            config,
            patient=replace(
                config.patient,
                maximum_active_joint_torque_n_m=tuple(float(v) for v in capacities),
            ),
        )


def build_joint_capacity_phenotypes() -> tuple[JointCapacityPhenotype, ...]:
    """Nine symmetric coverage anchors using the existing ability levels."""

    return (
        JointCapacityPhenotype(
            "balanced_low", PhenotypeSplit.TRAIN, 0.20, 0.20
        ),
        JointCapacityPhenotype(
            "balanced_mid", PhenotypeSplit.TRAIN, 0.50, 0.50
        ),
        JointCapacityPhenotype(
            "balanced_high", PhenotypeSplit.TRAIN, 0.80, 0.80
        ),
        JointCapacityPhenotype(
            "shoulder_low_elbow_mid", PhenotypeSplit.TRAIN, 0.20, 0.50
        ),
        JointCapacityPhenotype(
            "shoulder_mid_elbow_low", PhenotypeSplit.TRAIN, 0.50, 0.20
        ),
        JointCapacityPhenotype(
            "shoulder_mid_elbow_high", PhenotypeSplit.VALIDATION, 0.50, 0.80
        ),
        JointCapacityPhenotype(
            "shoulder_high_elbow_mid", PhenotypeSplit.VALIDATION, 0.80, 0.50
        ),
        JointCapacityPhenotype(
            "shoulder_low_elbow_high", PhenotypeSplit.TEST, 0.20, 0.80
        ),
        JointCapacityPhenotype(
            "shoulder_high_elbow_low", PhenotypeSplit.TEST, 0.80, 0.20
        ),
    )
