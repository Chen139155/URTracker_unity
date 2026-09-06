"""Observable, mechanics-first state assessment for AAN control."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np


class MechanicalState(str, Enum):
    ACTIVE_COMPLETION = "active_completion"
    ASSISTED_COMPLETION = "assisted_completion"
    EFFORTFUL_INCOMPLETE = "effortful_incomplete"
    INSUFFICIENT_OR_OBSTRUCTIVE = "insufficient_or_obstructive"


@dataclass(frozen=True)
class MechanicalAssessmentConfig:
    trajectory_tolerance_m: float = 0.02
    error_rate_scale_mps: float = 0.02
    opposing_force_scale_n: float = 10.0
    capable_patient_task_force_reference_n: float = 0.35
    support_noise_floor_n: float = 0.05
    force_evidence_weight: float = 0.65


@dataclass(frozen=True)
class MechanicalAssessment:
    state: str
    task_support_basis: str
    trajectory_adequate: bool
    patient_helpful: bool
    robot_dominant: bool
    patient_contribution_adequate: bool
    mechanical_state_qualified: bool
    patient_motion_support_n: float
    robot_motion_support_n: float
    patient_correction_support_n: float
    robot_correction_support_n: float
    patient_effort_support_n: float
    patient_opposing_force_n: float
    patient_task_support_n: float
    robot_task_support_n: float
    patient_support_share: float
    tracking_need_score: float
    force_need_score: float
    assistance_need_score: float

    def as_dict(self) -> dict[str, float | bool | str]:
        return asdict(self)


def assess_mechanical_state(
    *,
    error_m: float,
    error_rate_mps: float,
    sensed_force_motion_n: float,
    sensed_force_correction_n: float,
    robot_force_motion_n: float,
    robot_force_correction_n: float,
    config: MechanicalAssessmentConfig | None = None,
) -> MechanicalAssessment:
    """Classify task outcome without using attention or hidden ability.

    Positive motion and correction components are retained separately because
    the two task directions are not guaranteed to be orthogonal.  Inside the
    trajectory tolerance, support means force along target motion.  Outside
    the tolerance, support means force toward the target.  Negative components
    remain obstruction evidence.  A geometrically successful sample is
    labelled ``assisted_completion`` when the robot supplies more support in
    the relevant direction than the patient.
    """

    cfg = config or MechanicalAssessmentConfig()
    values = np.asarray(
        [
            error_m,
            error_rate_mps,
            sensed_force_motion_n,
            sensed_force_correction_n,
            robot_force_motion_n,
            robot_force_correction_n,
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("mechanical assessment inputs must be finite")
    if error_m < 0.0:
        raise ValueError("error_m must be non-negative")

    patient_motion_support = max(0.0, float(sensed_force_motion_n))
    robot_motion_support = max(0.0, float(robot_force_motion_n))
    patient_correction_support = max(0.0, float(sensed_force_correction_n))
    robot_correction_support = max(0.0, float(robot_force_correction_n))
    trajectory_adequate = error_m <= cfg.trajectory_tolerance_m
    if trajectory_adequate:
        task_support_basis = "motion"
        patient_task_support = patient_motion_support
        robot_task_support = robot_motion_support
    else:
        task_support_basis = "correction"
        patient_task_support = patient_correction_support
        robot_task_support = robot_correction_support
    total_support = patient_task_support + robot_task_support
    patient_share = (
        0.0
        if total_support < cfg.support_noise_floor_n
        else patient_task_support / total_support
    )

    opposing_motion = max(0.0, -float(sensed_force_motion_n))
    opposing_correction = max(0.0, -float(sensed_force_correction_n))
    opposing_force = max(opposing_motion, opposing_correction)
    patient_effort_support = max(
        patient_motion_support,
        patient_correction_support,
    )
    patient_helpful = (
        patient_effort_support >= cfg.support_noise_floor_n
        and patient_effort_support > opposing_force
    )
    robot_dominant = (
        robot_task_support >= cfg.support_noise_floor_n
        and robot_task_support > patient_task_support
    )

    error_ratio = float(
        np.clip(error_m / cfg.trajectory_tolerance_m, 0.0, 1.0)
    )
    worsening_ratio = float(
        np.clip(
            max(0.0, error_rate_mps) / cfg.error_rate_scale_mps,
            0.0,
            1.0,
        )
    )
    tracking_need = 0.75 * error_ratio + 0.25 * worsening_ratio
    support_deficit = float(
        np.clip(
            (
                cfg.capable_patient_task_force_reference_n
                - patient_task_support
            )
            / cfg.capable_patient_task_force_reference_n,
            0.0,
            1.0,
        )
    )
    opposition_need = float(
        np.clip(
            opposing_force / cfg.opposing_force_scale_n,
            0.0,
            1.0,
        )
    )
    force_need = max(support_deficit, opposition_need)
    assistance_need = (
        cfg.force_evidence_weight * force_need
        + (1.0 - cfg.force_evidence_weight) * tracking_need
    )

    contribution_adequate = (
        patient_task_support >= cfg.support_noise_floor_n
        and patient_task_support > opposing_force
        and not robot_dominant
    )
    if trajectory_adequate and contribution_adequate:
        state = MechanicalState.ACTIVE_COMPLETION
    elif trajectory_adequate:
        state = MechanicalState.ASSISTED_COMPLETION
    elif patient_helpful:
        state = MechanicalState.EFFORTFUL_INCOMPLETE
    else:
        state = MechanicalState.INSUFFICIENT_OR_OBSTRUCTIVE

    return MechanicalAssessment(
        state=state.value,
        task_support_basis=task_support_basis,
        trajectory_adequate=trajectory_adequate,
        patient_helpful=patient_helpful,
        robot_dominant=robot_dominant,
        patient_contribution_adequate=contribution_adequate,
        mechanical_state_qualified=(
            state is MechanicalState.ACTIVE_COMPLETION
        ),
        patient_motion_support_n=patient_motion_support,
        robot_motion_support_n=robot_motion_support,
        patient_correction_support_n=patient_correction_support,
        robot_correction_support_n=robot_correction_support,
        patient_effort_support_n=patient_effort_support,
        patient_opposing_force_n=opposing_force,
        patient_task_support_n=patient_task_support,
        robot_task_support_n=robot_task_support,
        patient_support_share=float(patient_share),
        tracking_need_score=float(tracking_need),
        force_need_score=float(force_need),
        assistance_need_score=float(np.clip(assistance_need, 0.0, 1.0)),
    )
