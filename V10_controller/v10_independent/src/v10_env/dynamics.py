"""Analytic horizontal-plane shoulder-elbow dynamics for V10."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ArmParameters:
    upper_arm_length_m: float = 0.28
    forearm_length_m: float = 0.24
    upper_arm_mass_kg: float = 1.8
    forearm_mass_kg: float = 1.2
    upper_arm_inertia_kg_m2: float = 0.018
    forearm_inertia_kg_m2: float = 0.010
    joint_damping_n_m_s: tuple[float, float] = (0.35, 0.25)
    shoulder_range_rad: tuple[float, float] = (-1.57, 1.57)
    elbow_range_rad: tuple[float, float] = (0.0, 2.36)


class PlanarTwoLinkArm:
    """Two revolute joints moving in the horizontal task plane."""

    def __init__(self, parameters: ArmParameters | None = None) -> None:
        self.p = parameters or ArmParameters()
        self.q = np.zeros(2, dtype=np.float64)
        self.qd = np.zeros(2, dtype=np.float64)

    def reset(
        self,
        joint_position_rad: Sequence[float],
        joint_velocity_rad_s: Sequence[float] = (0.0, 0.0),
    ) -> None:
        q = np.asarray(joint_position_rad, dtype=np.float64)
        qd = np.asarray(joint_velocity_rad_s, dtype=np.float64)
        if q.shape != (2,) or qd.shape != (2,):
            raise ValueError("joint state must contain two values")
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)):
            raise ValueError("joint state must be finite")
        self.q = self._clip_joint_position(q)
        self.qd = qd.copy()

    def endpoint_position(self, q: Sequence[float] | None = None) -> np.ndarray:
        qv = self.q if q is None else np.asarray(q, dtype=np.float64)
        l1 = self.p.upper_arm_length_m
        l2 = self.p.forearm_length_m
        q1, q2 = qv
        return np.array(
            [
                l1 * np.cos(q1) + l2 * np.cos(q1 + q2),
                l1 * np.sin(q1) + l2 * np.sin(q1 + q2),
            ],
            dtype=np.float64,
        )

    def jacobian(self, q: Sequence[float] | None = None) -> np.ndarray:
        qv = self.q if q is None else np.asarray(q, dtype=np.float64)
        l1 = self.p.upper_arm_length_m
        l2 = self.p.forearm_length_m
        q1, q2 = qv
        return np.array(
            [
                [
                    -l1 * np.sin(q1) - l2 * np.sin(q1 + q2),
                    -l2 * np.sin(q1 + q2),
                ],
                [
                    l1 * np.cos(q1) + l2 * np.cos(q1 + q2),
                    l2 * np.cos(q1 + q2),
                ],
            ],
            dtype=np.float64,
        )

    def endpoint_velocity(self) -> np.ndarray:
        return self.jacobian() @ self.qd

    def endpoint_acceleration(
        self,
        joint_acceleration_rad_s2: Sequence[float],
    ) -> np.ndarray:
        """Map joint acceleration to Cartesian acceleration analytically."""

        qdd = np.asarray(joint_acceleration_rad_s2, dtype=np.float64)
        if qdd.shape != (2,) or not np.all(np.isfinite(qdd)):
            raise ValueError("joint acceleration must be a finite 2-D vector")
        q1, q2 = self.q
        qd1, qd2 = self.qd
        l1 = self.p.upper_arm_length_m
        l2 = self.p.forearm_length_m
        distal_angle = q1 + q2
        distal_rate = qd1 + qd2
        centripetal = np.array(
            [
                -l1 * np.cos(q1) * qd1**2
                - l2 * np.cos(distal_angle) * distal_rate**2,
                -l1 * np.sin(q1) * qd1**2
                - l2 * np.sin(distal_angle) * distal_rate**2,
            ],
            dtype=np.float64,
        )
        return self.jacobian() @ qdd + centripetal

    def inverse_kinematics(self, endpoint_xy_m: Sequence[float]) -> np.ndarray:
        target = np.asarray(endpoint_xy_m, dtype=np.float64)
        if target.shape != (2,) or not np.all(np.isfinite(target)):
            raise ValueError("endpoint target must be a finite 2-D vector")
        l1 = self.p.upper_arm_length_m
        l2 = self.p.forearm_length_m
        radius = float(np.linalg.norm(target))
        radius = float(np.clip(radius, abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6))
        x, y = target
        cos_q2 = np.clip(
            (radius**2 - l1**2 - l2**2) / (2.0 * l1 * l2), -1.0, 1.0
        )
        q2 = float(np.arccos(cos_q2))
        q1 = float(
            np.arctan2(y, x)
            - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
        )
        return self._clip_joint_position(np.array([q1, q2]))

    def mass_matrix(self) -> np.ndarray:
        p = self.p
        q2 = self.q[1]
        lc1 = 0.5 * p.upper_arm_length_m
        lc2 = 0.5 * p.forearm_length_m
        coupling = p.forearm_mass_kg * p.upper_arm_length_m * lc2
        m11 = (
            p.upper_arm_inertia_kg_m2
            + p.forearm_inertia_kg_m2
            + p.upper_arm_mass_kg * lc1**2
            + p.forearm_mass_kg
            * (
                p.upper_arm_length_m**2
                + lc2**2
                + 2.0 * p.upper_arm_length_m * lc2 * np.cos(q2)
            )
        )
        m12 = (
            p.forearm_inertia_kg_m2
            + p.forearm_mass_kg
            * (lc2**2 + p.upper_arm_length_m * lc2 * np.cos(q2))
        )
        m22 = p.forearm_inertia_kg_m2 + p.forearm_mass_kg * lc2**2
        return np.array([[m11, m12], [m12, m22]], dtype=np.float64)

    def coriolis_vector(self) -> np.ndarray:
        p = self.p
        q2 = self.q[1]
        qd1, qd2 = self.qd
        lc2 = 0.5 * p.forearm_length_m
        h = p.forearm_mass_kg * p.upper_arm_length_m * lc2 * np.sin(q2)
        return np.array(
            [-h * (2.0 * qd1 * qd2 + qd2**2), h * qd1**2],
            dtype=np.float64,
        )

    def step(self, joint_torque_n_m: Sequence[float], dt_seconds: float) -> np.ndarray:
        torque = np.asarray(joint_torque_n_m, dtype=np.float64)
        if torque.shape != (2,) or not np.all(np.isfinite(torque)):
            raise ValueError("joint torque must be a finite 2-D vector")
        if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
            raise ValueError("dt_seconds must be finite and positive")
        damping = np.asarray(self.p.joint_damping_n_m_s, dtype=np.float64)
        rhs = torque - self.coriolis_vector() - damping * self.qd
        qdd = np.linalg.solve(self.mass_matrix(), rhs)
        qdd = np.clip(qdd, -80.0, 80.0)
        self.qd = np.clip(self.qd + qdd * dt_seconds, -8.0, 8.0)
        candidate = self.q + self.qd * dt_seconds
        clipped = self._clip_joint_position(candidate)
        hit_limit = clipped != candidate
        self.q = clipped
        self.qd[hit_limit] = 0.0
        return qdd

    def _clip_joint_position(self, q: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.clip(q[0], *self.p.shoulder_range_rad),
                np.clip(q[1], *self.p.elbow_range_rad),
            ],
            dtype=np.float64,
        )
