"""Ability-bounded, behavior-tree virtual patient for V10."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Sequence

import numpy as np

from .behavior import (
    BehaviorProfile,
    ParticipationBehaviorTree,
    ParticipationState,
)
from .dynamics import PlanarTwoLinkArm


@dataclass(frozen=True)
class PatientConfig:
    ability_range: tuple[float, float] = (0.0, 1.0)
    proportional_gain_n_m_per_rad: tuple[float, float] = (24.0, 18.0)
    derivative_gain_n_m_s_per_rad: tuple[float, float] = (2.1, 1.5)
    maximum_active_joint_torque_n_m: tuple[float, float] = (3.5, 2.5)
    passive_joint_stiffness_n_m_per_rad: tuple[float, float] = (2.70, 1.80)
    passive_joint_damping_n_m_s_per_rad: tuple[float, float] = (1.20, 0.84)
    maximum_passive_joint_torque_n_m: tuple[float, float] = (3.0, 2.0)
    base_motor_noise_n_m: float = 0.10
    base_reaction_delay_seconds: float = 0.04
    minimum_noise_capability_factor: float = 0.05
    behavior_profile: str = BehaviorProfile.STABLE_ATTENTIVE.value
    low_participation_recruitment_fraction: float = 0.50
    participation_response_half_time_seconds: float = 1.625
    participation_recovery_half_time_seconds: float = 1.625


@dataclass(frozen=True)
class PatientOutput:
    joint_torque_n_m: np.ndarray
    active_joint_torque_n_m: np.ndarray
    passive_joint_torque_n_m: np.ndarray
    visual_motor_joint_torque_n_m: np.ndarray
    goal_joint_torque_n_m: np.ndarray
    endpoint_force_n: np.ndarray
    active_endpoint_force_n: np.ndarray
    passive_endpoint_force_n: np.ndarray
    nominal_ability: float
    behavior_profile: str
    participation_state: str
    recruitment_fraction: float
    participation_loss_activation: float
    relative_task_demand: float
    capacity_limited: bool
    challenge_recovery_occurred: bool
    reaction_delay_seconds: float
    active_torque_was_limited: bool
    passive_torque_was_limited: bool


def _relative_task_demand(goal: np.ndarray, capacity: np.ndarray) -> float:
    if np.allclose(goal, 0.0):
        return 0.0
    ratios = np.divide(
        np.abs(goal),
        capacity,
        out=np.full(2, np.inf, dtype=np.float64),
        where=capacity > 0.0,
    )
    return float(np.max(ratios))


class VirtualPatient:
    """Generate patient torque from ability and declared participation history.

    Ability is a physical output bound.  The behavior tree controls voluntary
    recruitment of goal-directed torque.  Gaze is generated elsewhere from
    measured records and is not represented by a second latent patient state.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        config: PatientConfig | None = None,
    ) -> None:
        self.rng = rng
        self.config = config or PatientConfig()
        self._target_history: Deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.nominal_ability = 0.75
        self._neutral_joint_position_rad: np.ndarray | None = None
        self.low_participation_recruitment_fraction = float(
            self.config.low_participation_recruitment_fraction
        )
        self.behavior = ParticipationBehaviorTree(
            self.config.behavior_profile,
            response_half_time_seconds=(
                self.config.participation_response_half_time_seconds
            ),
            recovery_half_time_seconds=(
                self.config.participation_recovery_half_time_seconds
            ),
        )

    @property
    def participation_state(self) -> ParticipationState:
        return self.behavior.state

    def reset(
        self,
        *,
        ability: float | None = None,
        behavior_profile: BehaviorProfile | str | None = None,
        low_participation_recruitment_fraction: float | None = None,
    ) -> None:
        low, high = self.config.ability_range
        selected = self.rng.uniform(low, high) if ability is None else float(ability)
        if not np.isfinite(selected):
            raise ValueError("ability must be finite")
        self.nominal_ability = float(np.clip(selected, low, high))
        fraction = (
            self.config.low_participation_recruitment_fraction
            if low_participation_recruitment_fraction is None
            else float(low_participation_recruitment_fraction)
        )
        if not np.isfinite(fraction) or not 0.0 <= fraction < 1.0:
            raise ValueError(
                "low participation recruitment fraction must be inside [0, 1)"
            )
        self.low_participation_recruitment_fraction = fraction
        self.behavior.reset(behavior_profile or self.config.behavior_profile)
        self._target_history.clear()
        self._neutral_joint_position_rad = None

    def compute(
        self,
        *,
        arm: PlanarTwoLinkArm,
        target_joint_position_rad: Sequence[float],
        target_joint_velocity_rad_s: Sequence[float] = (0.0, 0.0),
        additional_reaction_delay_seconds: float = 0.0,
        additional_endpoint_motor_force_n: Sequence[float] = (0.0, 0.0),
        outer_dt_seconds: float,
        time_seconds: float = 0.0,
        tracking_error_m: float = 0.0,
        trajectory_tolerance_m: float = 0.02,
        gaze_attention_state: str = "normal",
        gaze_event_onset: bool = False,
        gaze_event_recovery: bool = False,
    ) -> PatientOutput:
        cfg = self.config
        extra_delay = float(additional_reaction_delay_seconds)
        if not np.isfinite(extra_delay) or extra_delay < 0.0:
            raise ValueError(
                "additional_reaction_delay_seconds must be finite and non-negative"
            )
        if not np.isfinite(outer_dt_seconds) or outer_dt_seconds <= 0.0:
            raise ValueError("outer_dt_seconds must be finite and positive")
        delay_seconds = cfg.base_reaction_delay_seconds + extra_delay
        delay_steps = max(0, int(round(delay_seconds / outer_dt_seconds)))

        target_q = np.asarray(target_joint_position_rad, dtype=np.float64)
        target_qd = np.asarray(target_joint_velocity_rad_s, dtype=np.float64)
        visual_motor_force = np.asarray(
            additional_endpoint_motor_force_n,
            dtype=np.float64,
        )
        if (
            target_q.shape != (2,)
            or target_qd.shape != (2,)
            or visual_motor_force.shape != (2,)
            or not np.all(np.isfinite(target_q))
            or not np.all(np.isfinite(target_qd))
            or not np.all(np.isfinite(visual_motor_force))
        ):
            raise ValueError("target state and visual motor force must be finite 2-D vectors")
        self._target_history.append((target_q.copy(), target_qd.copy()))
        while len(self._target_history) > delay_steps + 1:
            self._target_history.popleft()
        delayed_target, delayed_target_velocity = self._target_history[0]

        if self._neutral_joint_position_rad is None:
            self._neutral_joint_position_rad = arm.q.copy()

        kp = np.asarray(cfg.proportional_gain_n_m_per_rad, dtype=np.float64)
        kd = np.asarray(cfg.derivative_gain_n_m_s_per_rad, dtype=np.float64)
        goal_torque = (
            kp * (delayed_target - arm.q)
            + kd * (delayed_target_velocity - arm.qd)
        )
        active_limit = (
            np.asarray(cfg.maximum_active_joint_torque_n_m, dtype=np.float64)
            * self.nominal_ability
        )
        relative_demand = _relative_task_demand(goal_torque, active_limit)
        del tracking_error_m, trajectory_tolerance_m
        state = self.behavior.step(
            time_seconds,
            dt_seconds=outer_dt_seconds,
            gaze_attention_state=gaze_attention_state,
            gaze_event_onset=gaze_event_onset,
            gaze_event_recovery=gaze_event_recovery,
        )
        recruitment = self.behavior.recruitment_fraction(
            self.low_participation_recruitment_fraction
        )
        ability_bounded_goal_torque = np.clip(
            goal_torque,
            -active_limit,
            active_limit,
        )
        goal_torque_was_limited = bool(
            np.any(np.abs(goal_torque) > active_limit)
        )
        requested_task_torque = recruitment * ability_bounded_goal_torque
        noise_std = cfg.base_motor_noise_n_m * max(
            self.nominal_ability,
            cfg.minimum_noise_capability_factor,
        )
        active_torque = requested_task_torque + self.rng.normal(
            0.0,
            noise_std,
            size=2,
        )
        visual_motor_torque = arm.jacobian().T @ visual_motor_force
        active_torque += visual_motor_torque
        active_torque_was_limited = bool(
            goal_torque_was_limited
            or np.any(np.abs(active_torque) > active_limit)
        )
        active_torque = np.clip(active_torque, -active_limit, active_limit)

        passive_torque = (
            -np.asarray(cfg.passive_joint_stiffness_n_m_per_rad)
            * (arm.q - self._neutral_joint_position_rad)
            - np.asarray(cfg.passive_joint_damping_n_m_s_per_rad) * arm.qd
        )
        passive_limit = np.asarray(cfg.maximum_passive_joint_torque_n_m)
        passive_torque_was_limited = bool(
            np.any(np.abs(passive_torque) > passive_limit)
        )
        passive_torque = np.clip(passive_torque, -passive_limit, passive_limit)
        total_torque = active_torque + passive_torque

        jacobian_transpose = arm.jacobian().T
        active_endpoint_force = np.linalg.lstsq(
            jacobian_transpose, active_torque, rcond=1e-5
        )[0]
        passive_endpoint_force = np.linalg.lstsq(
            jacobian_transpose, passive_torque, rcond=1e-5
        )[0]
        endpoint_force = active_endpoint_force + passive_endpoint_force
        return PatientOutput(
            joint_torque_n_m=total_torque,
            active_joint_torque_n_m=active_torque,
            passive_joint_torque_n_m=passive_torque,
            visual_motor_joint_torque_n_m=visual_motor_torque,
            goal_joint_torque_n_m=goal_torque,
            endpoint_force_n=np.clip(endpoint_force, -30.0, 30.0),
            active_endpoint_force_n=np.clip(active_endpoint_force, -30.0, 30.0),
            passive_endpoint_force_n=np.clip(passive_endpoint_force, -30.0, 30.0),
            nominal_ability=self.nominal_ability,
            behavior_profile=self.behavior.profile.value,
            participation_state=state.value,
            recruitment_fraction=float(recruitment),
            participation_loss_activation=self.behavior.loss_activation,
            relative_task_demand=relative_demand,
            capacity_limited=bool(relative_demand > 1.0),
            challenge_recovery_occurred=self.behavior.challenge_recovery_occurred,
            reaction_delay_seconds=delay_seconds,
            active_torque_was_limited=active_torque_was_limited,
            passive_torque_was_limited=passive_torque_was_limited,
        )
