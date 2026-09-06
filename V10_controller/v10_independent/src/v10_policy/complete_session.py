"""Complete closed-loop behavior-patient sessions at the learner time scale."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from v10_env.config import V10EnvConfig
from v10_env.macro_action import (
    DiscountedActionRepeatWrapper,
    micro_discount_from_decision_discount,
)

from .behavior_training_env import BehaviorPatientScenarioEnv
from .replay_testbench import ReplayScenario


DECISION_INTERVAL_SECONDS = 0.5


def decision_repeat_steps(config: V10EnvConfig) -> int:
    """Return the physical outer-loop steps in one learner decision."""

    exact_steps = DECISION_INTERVAL_SECONDS / config.outer_dt
    repeat_steps = int(round(exact_steps))
    if not np.isclose(repeat_steps, exact_steps, rtol=0.0, atol=1e-12):
        raise ValueError("0.5 second decisions must align with the outer loop")
    if config.max_steps % repeat_steps != 0:
        raise ValueError("episode must contain a whole number of learner decisions")
    return repeat_steps


def decisions_per_episode(config: V10EnvConfig) -> int:
    return config.max_steps // decision_repeat_steps(config)


def make_complete_session_env(
    config: V10EnvConfig,
    *,
    scheduler_seed: int,
    scenarios: Sequence[ReplayScenario] | None = None,
    allowed_gaze_trials: set[int] | None = None,
) -> DiscountedActionRepeatWrapper:
    """Compose the existing patient scheduler with the 0.5 s learner clock."""

    base = BehaviorPatientScenarioEnv(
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
