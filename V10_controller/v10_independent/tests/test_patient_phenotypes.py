from dataclasses import replace

import numpy as np
import pytest

from v10_candidates.patient_phenotypes import (
    JointCapacityPhenotype,
    PhenotypeSplit,
    build_joint_capacity_phenotypes,
)
from v10_env.config import V10EnvConfig


def test_joint_capacity_phenotypes_form_frozen_disjoint_splits() -> None:
    phenotypes = build_joint_capacity_phenotypes()
    assert len(phenotypes) == 9
    assert len({phenotype.name for phenotype in phenotypes}) == 9
    assert {
        tuple(phenotype.capacity_fractions) for phenotype in phenotypes
    } == {
        (shoulder, elbow)
        for shoulder in (0.20, 0.50, 0.80)
        for elbow in (0.20, 0.50, 0.80)
    }
    assert sum(p.split is PhenotypeSplit.TRAIN for p in phenotypes) == 5
    assert sum(p.split is PhenotypeSplit.VALIDATION for p in phenotypes) == 2
    assert sum(p.split is PhenotypeSplit.TEST for p in phenotypes) == 2


def test_phenotype_changes_only_active_joint_capacity() -> None:
    config = V10EnvConfig.from_yaml("configs/v10_default.yaml")
    phenotype = next(
        item
        for item in build_joint_capacity_phenotypes()
        if item.name == "shoulder_low_elbow_high"
    )
    candidate = phenotype.apply(config)
    np.testing.assert_allclose(
        candidate.patient.maximum_active_joint_torque_n_m,
        np.asarray(config.patient.maximum_active_joint_torque_n_m)
        * [0.20, 0.80],
    )
    assert replace(
        candidate.patient,
        maximum_active_joint_torque_n_m=(
            config.patient.maximum_active_joint_torque_n_m
        ),
    ) == config.patient
    assert replace(candidate, patient=config.patient) == config


def test_invalid_phenotype_capacity_fails_loudly() -> None:
    with pytest.raises(ValueError, match="capacity fractions"):
        JointCapacityPhenotype("invalid", PhenotypeSplit.TRAIN, 0.0, 0.5)
