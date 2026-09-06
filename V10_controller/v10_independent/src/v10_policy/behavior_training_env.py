"""Episode-level behavior-patient scheduling for online policy interaction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv

from .replay_testbench import ReplayScenario, enumerate_replay_scenarios


def scenario_epoch_seed(scenario_seed: int, epoch: int) -> int:
    """Derive one reproducible episode seed without depending on visit order."""

    if int(scenario_seed) < 0 or int(epoch) < 0:
        raise ValueError("scenario seed and epoch must be non-negative")
    generated = np.random.SeedSequence(
        [int(scenario_seed), int(epoch)]
    ).generate_state(1, dtype=np.uint64)[0]
    return int(generated % np.uint64(np.iinfo(np.int64).max))


def behavior_training_scenarios() -> tuple[ReplayScenario, ...]:
    """Return one coverage epoch of declared patient/task combinations."""

    return enumerate_replay_scenarios(
        group_ids=(1_001, 1_002),
        periods_seconds=(8.0, 11.0),
        seed_namespace=20260806,
    )


class BehaviorPatientScenarioEnv(gym.Wrapper):
    """Reset the simulator to one complete virtual-patient case per episode.

    Every coverage epoch visits each declared scenario exactly once in a
    seeded random order. Scenario identity remains audit metadata and never
    enters the policy observation.
    """

    def __init__(
        self,
        config: V10EnvConfig,
        *,
        scheduler_seed: int,
        scenarios: Sequence[ReplayScenario] | None = None,
        allowed_gaze_trials: set[int] | None = None,
    ) -> None:
        super().__init__(V10AssistEnv(config, seed=scheduler_seed))
        self.scheduler_seed = int(scheduler_seed)
        self.scenarios = tuple(scenarios or behavior_training_scenarios())
        if not self.scenarios:
            raise ValueError("behavior-patient scheduler requires scenarios")
        self.allowed_gaze_trials = (
            None
            if allowed_gaze_trials is None
            else frozenset(int(value) for value in allowed_gaze_trials)
        )
        if self.allowed_gaze_trials is not None and not self.allowed_gaze_trials:
            raise ValueError("allowed gaze trial set must not be empty")
        self._rng = np.random.default_rng(self.scheduler_seed)
        self._order = np.empty(0, dtype=np.int64)
        self._cursor = 0
        self._epoch = -1
        self._episode_index = 0
        self._current_metadata: dict[str, Any] = {}

    def _next_scenario(self) -> ReplayScenario:
        if self._cursor >= len(self._order):
            self._order = self._rng.permutation(len(self.scenarios))
            self._cursor = 0
            self._epoch += 1
        scenario = self.scenarios[int(self._order[self._cursor])]
        self._cursor += 1
        return scenario

    def _reset_scheduler(self, seed: int) -> None:
        self.scheduler_seed = int(seed)
        self._rng = np.random.default_rng(self.scheduler_seed)
        self._order = np.empty(0, dtype=np.int64)
        self._cursor = 0
        self._epoch = -1
        self._episode_index = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if options:
            raise ValueError(
                "behavior-patient training scenarios own reset options"
            )
        if seed is not None:
            self._reset_scheduler(seed)
        scenario = self._next_scenario()
        selected_seed = scenario_epoch_seed(scenario.seed, self._epoch)
        observation, info = self.env.reset(
            seed=selected_seed,
            options={
                "ability": scenario.ability,
                "behavior_profile": scenario.behavior_profile,
                "low_participation_recruitment_fraction": (
                    scenario.low_recruitment_fraction
                ),
                "initial_phase_rad": scenario.initial_phase_rad,
                "trajectory_period_seconds": scenario.trajectory_period_seconds,
                "allowed_gaze_source_indices": self.allowed_gaze_trials,
            },
        )
        source_index = int(self.env.gaze.source_sequence_index)
        source_start_index = int(self.env.gaze.source_start_index)

        self._current_metadata = {
            "training_scenario_id": scenario.scenario_id,
            "training_scenario_group_id": scenario.group_id,
            "training_schedule_epoch": self._epoch,
            "training_episode_index": self._episode_index,
            "training_declared_scenario_seed": int(scenario.seed),
            "training_episode_seed": selected_seed,
            "training_gaze_source_sequence_index": source_index,
            "training_gaze_source_start_index": source_start_index,
        }
        self._episode_index += 1
        info.update(self._current_metadata)
        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        info.update(self._current_metadata)
        return observation, reward, terminated, truncated, info
