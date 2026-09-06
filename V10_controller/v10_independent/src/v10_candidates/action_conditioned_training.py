"""Complete-session scheduling for the isolated action-conditioned patient."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from v10_env.config import V10EnvConfig
from v10_env.macro_action import (
    DiscountedActionRepeatWrapper,
    micro_discount_from_decision_discount,
)
from v10_policy.behavior_training_env import scenario_epoch_seed
from v10_policy.complete_session import decision_repeat_steps

from .action_conditioned_patient import (
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)


@dataclass(frozen=True)
class ActionConditionedScenario:
    scenario_id: int
    group_id: int
    seed: int
    ability: float
    response_branch: str
    low_recruitment_fraction: float
    initial_phase_rad: float
    trajectory_period_seconds: float
    response_confirmation_seconds: float | None = None
    initial_tracking_error_m: float | None = None
    initial_endpoint_at_trajectory_center: bool = False
    required_gaze_source_index: int | None = None
    required_gaze_start_index: int | None = None


def action_conditioned_training_scenarios(
    *,
    abilities: Sequence[float] = (0.20, 0.50, 0.80),
    response_branches: Sequence[PatientResponseBranch | str] = (
        PatientResponseBranch.STABLE,
        PatientResponseBranch.CHALLENGE_RESPONSIVE,
        PatientResponseBranch.PERSISTENT_LOW,
    ),
    phases_rad: Sequence[float] = (
        0.0,
        np.pi / 2.0,
        np.pi,
        3.0 * np.pi / 2.0,
    ),
    periods_seconds: Sequence[float] = (8.0, 11.0),
    low_recruitment_fraction: float = 0.50,
    initial_tracking_error_m: float | None = None,
    initial_endpoint_at_trajectory_center: bool = False,
    seed_namespace: int = 2026080603,
) -> tuple[ActionConditionedScenario, ...]:
    """Cross observable task contexts with deterministic patient branches."""

    selected_abilities = tuple(float(value) for value in abilities)
    selected_branches = tuple(
        PatientResponseBranch(value) for value in response_branches
    )
    selected_phases = tuple(float(value) for value in phases_rad)
    selected_periods = tuple(float(value) for value in periods_seconds)
    if not all(
        (
            selected_abilities,
            selected_branches,
            selected_phases,
            selected_periods,
        )
    ):
        raise ValueError("action-conditioned scenario axes must not be empty")
    numeric = np.asarray(
        [
            *selected_abilities,
            *selected_phases,
            *selected_periods,
            low_recruitment_fraction,
            0.0 if initial_tracking_error_m is None else initial_tracking_error_m,
        ],
        dtype=np.float64,
    )
    if (
        not np.all(np.isfinite(numeric))
        or any(not 0.0 <= ability <= 1.0 for ability in selected_abilities)
        or any(period <= 0.0 for period in selected_periods)
        or not 0.0 <= low_recruitment_fraction < 1.0
        or (
            initial_tracking_error_m is not None
            and initial_tracking_error_m <= 0.0
        )
        or int(seed_namespace) < 0
    ):
        raise ValueError("action-conditioned scenario values are invalid")

    scenarios: list[ActionConditionedScenario] = []
    scenario_id = 0
    for task_index, (phase, period) in enumerate(
        (phase, period)
        for period in selected_periods
        for phase in selected_phases
    ):
        group_id = 3_001 + task_index
        declared_seed = int(
            np.random.SeedSequence(
                [int(seed_namespace), task_index]
            ).generate_state(1, dtype=np.uint64)[0]
            % np.uint64(np.iinfo(np.int64).max)
        )
        for branch in selected_branches:
            for ability in selected_abilities:
                scenarios.append(
                    ActionConditionedScenario(
                        scenario_id=scenario_id,
                        group_id=group_id,
                        seed=declared_seed,
                        ability=ability,
                        response_branch=branch.value,
                        low_recruitment_fraction=float(
                            low_recruitment_fraction
                        ),
                        initial_phase_rad=phase,
                        trajectory_period_seconds=period,
                        response_confirmation_seconds=None,
                        initial_tracking_error_m=(
                            None
                            if initial_tracking_error_m is None
                            else float(initial_tracking_error_m)
                        ),
                        initial_endpoint_at_trajectory_center=bool(
                            initial_endpoint_at_trajectory_center
                        ),
                    )
                )
                scenario_id += 1
    return tuple(scenarios)


class ActionConditionedPatientScenarioEnv(gym.Wrapper):
    """Choose one complete candidate-patient scenario at each reset."""

    def __init__(
        self,
        config: V10EnvConfig,
        *,
        scheduler_seed: int,
        scenarios: Sequence[ActionConditionedScenario] | None = None,
        allowed_gaze_trials: set[int] | None = None,
    ) -> None:
        self.scheduler_seed = int(scheduler_seed)
        self.scenarios = tuple(
            scenarios or action_conditioned_training_scenarios()
        )
        if not self.scenarios:
            raise ValueError("action-conditioned scheduler requires scenarios")
        self.allowed_gaze_trials = (
            None
            if allowed_gaze_trials is None
            else frozenset(int(value) for value in allowed_gaze_trials)
        )
        if self.allowed_gaze_trials is not None and not self.allowed_gaze_trials:
            raise ValueError("allowed gaze trial set must not be empty")
        initial = self.scenarios[0]
        super().__init__(
            ActionConditionedPatientEnv(
                config,
                response_branch=initial.response_branch,
                ability=initial.ability,
                low_participation_recruitment_fraction=(
                    initial.low_recruitment_fraction
                ),
                seed=self.scheduler_seed,
            )
        )
        self._rng = np.random.default_rng(self.scheduler_seed)
        self._order = np.empty(0, dtype=np.int64)
        self._cursor = 0
        self._epoch = -1
        self._episode_index = 0
        self._current_metadata: dict[str, Any] = {}

    def _reset_scheduler(self, seed: int) -> None:
        self.scheduler_seed = int(seed)
        self._rng = np.random.default_rng(self.scheduler_seed)
        self._order = np.empty(0, dtype=np.int64)
        self._cursor = 0
        self._epoch = -1
        self._episode_index = 0

    def _next_scenario(self) -> ActionConditionedScenario:
        if self._cursor >= len(self._order):
            self._order = self._rng.permutation(len(self.scenarios))
            self._cursor = 0
            self._epoch += 1
        scenario = self.scenarios[int(self._order[self._cursor])]
        self._cursor += 1
        return scenario

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ):
        if options:
            raise ValueError(
                "action-conditioned training scenarios own reset options"
            )
        if seed is not None:
            self._reset_scheduler(seed)
        scenario = self._next_scenario()
        selected_seed = scenario_epoch_seed(scenario.seed, self._epoch)
        self.env.configure_episode(
            response_branch=scenario.response_branch,
            ability=scenario.ability,
            low_participation_recruitment_fraction=(
                scenario.low_recruitment_fraction
            ),
            response_confirmation_seconds=(
                scenario.response_confirmation_seconds
            ),
        )
        reset_options: dict[str, Any] = {
            "initial_phase_rad": scenario.initial_phase_rad,
            "trajectory_period_seconds": scenario.trajectory_period_seconds,
            "allowed_gaze_source_indices": self.allowed_gaze_trials,
        }
        if scenario.required_gaze_source_index is not None:
            reset_options["required_gaze_source_index"] = int(
                scenario.required_gaze_source_index
            )
            reset_options["required_gaze_start_index"] = int(
                scenario.required_gaze_start_index
            )
        if scenario.initial_tracking_error_m is not None:
            trajectory = self.env.cfg.trajectory
            phase = float(scenario.initial_phase_rad)
            radial = np.asarray([np.cos(phase), np.sin(phase)], dtype=np.float64)
            motion = np.asarray([-np.sin(phase), np.cos(phase)], dtype=np.float64)
            target_position = np.asarray(
                [trajectory.center_x_m, trajectory.center_y_m],
                dtype=np.float64,
            ) + trajectory.radius_m * radial
            if scenario.initial_endpoint_at_trajectory_center:
                initial_endpoint = np.asarray(
                    [trajectory.center_x_m, trajectory.center_y_m],
                    dtype=np.float64,
                )
            else:
                initial_endpoint = (
                    target_position - scenario.initial_tracking_error_m * motion
                )
            target_q = self.env.arm.inverse_kinematics(target_position)
            initial_q = self.env.arm.inverse_kinematics(initial_endpoint)
            reset_options["initial_joint_offset_rad"] = initial_q - target_q
        observation, info = self.env.reset(
            seed=selected_seed,
            options=reset_options,
        )
        self._current_metadata = {
            "training_scenario_id": scenario.scenario_id,
            "training_scenario_group_id": scenario.group_id,
            "training_schedule_epoch": self._epoch,
            "training_episode_index": self._episode_index,
            "training_declared_scenario_seed": scenario.seed,
            "training_episode_seed": selected_seed,
            "training_response_branch": scenario.response_branch,
            "training_declared_initial_tracking_error_m": (
                scenario.initial_tracking_error_m
            ),
            "training_gaze_source_sequence_index": info[
                "candidate_source_sequence_index"
            ],
            "training_gaze_source_start_index": info[
                "candidate_source_start_index"
            ],
        }
        if scenario.response_confirmation_seconds is not None:
            self._current_metadata["training_response_confirmation_seconds"] = (
                float(scenario.response_confirmation_seconds)
            )
        self._episode_index += 1
        info.update(self._current_metadata)
        return observation, info

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info.update(self._current_metadata)
        return observation, reward, terminated, truncated, info


def make_action_conditioned_complete_session_env(
    config: V10EnvConfig,
    *,
    scheduler_seed: int,
    scenarios: Sequence[ActionConditionedScenario] | None = None,
    allowed_gaze_trials: set[int] | None = None,
) -> DiscountedActionRepeatWrapper:
    base = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=scenarios,
        allowed_gaze_trials=allowed_gaze_trials,
    )
    repeat_steps = decision_repeat_steps(config)
    return DiscountedActionRepeatWrapper(
        base,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision,
            repeat_steps,
        ),
    )
