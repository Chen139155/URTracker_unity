from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from v10_env.macro_action import (
    DiscountedActionRepeatWrapper,
    micro_discount_from_decision_discount,
)
from v10_policy.controllers import ActionHoldController
from v10_policy.macro_training import macro_prefill_scenarios


class _CountingEnv(gym.Env):
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
    observation_space = gym.spaces.Box(
        -np.inf, np.inf, shape=(1,), dtype=np.float32
    )

    def __init__(self) -> None:
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        self.steps = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        info = {
            "r_tracking": -1.0,
            "r_robot_contribution": -1.0,
            "r_action_smoothness": 0.0,
        }
        return (
            np.asarray([self.steps], dtype=np.float32),
            -2.0,
            False,
            False,
            info,
        )


class _IncrementingController:
    name = "incrementing"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def predict(self, observation, info):
        self.calls += 1
        return np.asarray([self.calls], dtype=np.float32)


def test_macro_prefill_adds_attention_extremes_to_mechanical_factorial() -> None:
    scenarios = macro_prefill_scenarios()
    names = [scenario.name for scenario in scenarios]
    assert len(names) == 27
    assert len(set(names)) == len(names)
    assert "ability_low__engagement_low__attention_low" in names
    assert "ability_high__engagement_high__attention_high" in names


def test_discounted_action_repeat_aggregates_micro_rewards() -> None:
    wrapped = DiscountedActionRepeatWrapper(
        _CountingEnv(), repeat_steps=3, micro_discount_gamma=0.5
    )
    wrapped.reset()

    observation, reward, terminated, truncated, info = wrapped.step(
        np.zeros(1, dtype=np.float32)
    )

    assert observation.tolist() == [3.0]
    assert reward == pytest.approx(-3.5)
    assert info["r_tracking"] == pytest.approx(-1.75)
    assert info["r_robot_contribution"] == pytest.approx(-1.75)
    assert info["macro_executed_outer_steps"] == 3
    assert wrapped.macro_discount_gamma == pytest.approx(0.125)
    assert not terminated
    assert not truncated


def test_decision_discount_converts_exactly_to_macro_discount() -> None:
    micro_gamma = micro_discount_from_decision_discount(0.99, 25)
    wrapped = DiscountedActionRepeatWrapper(
        _CountingEnv(), repeat_steps=25, micro_discount_gamma=micro_gamma
    )

    assert micro_gamma == pytest.approx(0.99 ** (1.0 / 25.0))
    assert wrapped.macro_discount_gamma == pytest.approx(0.99)


def test_action_hold_controller_updates_only_at_interval_boundary() -> None:
    source = _IncrementingController()
    held = ActionHoldController(source, hold_steps=3)
    held.reset()

    actions = [
        float(held.predict(np.zeros(1), {})[0])
        for _ in range(7)
    ]

    assert actions == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0]
