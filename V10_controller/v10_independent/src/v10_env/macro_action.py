"""Semi-Markov action interface for supervisory impedance decisions."""

from __future__ import annotations

from typing import Any

import gymnasium as gym


def micro_discount_from_decision_discount(
    decision_discount_gamma: float,
    repeat_steps: int,
) -> float:
    """Convert one learner-decision discount to its physical-step equivalent."""

    if repeat_steps <= 0:
        raise ValueError("repeat steps must be positive")
    if not 0.0 < decision_discount_gamma <= 1.0:
        raise ValueError("decision discount gamma must lie in (0, 1]")
    return float(decision_discount_gamma ** (1.0 / repeat_steps))


class DiscountedActionRepeatWrapper(gym.Wrapper):
    """Hold one policy action while the physical outer loop keeps running."""

    def __init__(
        self,
        env: gym.Env,
        *,
        repeat_steps: int,
        micro_discount_gamma: float,
    ) -> None:
        if repeat_steps <= 0:
            raise ValueError("repeat steps must be positive")
        if not 0.0 < micro_discount_gamma <= 1.0:
            raise ValueError("micro discount gamma must lie in (0, 1]")
        super().__init__(env)
        self.repeat_steps = int(repeat_steps)
        self.micro_discount_gamma = float(micro_discount_gamma)

    @property
    def macro_discount_gamma(self) -> float:
        return self.micro_discount_gamma ** self.repeat_steps

    def step(self, action):
        total_reward = 0.0
        discount = 1.0
        component_totals = {
            "r_tracking": 0.0,
            "r_robot_contribution": 0.0,
            "r_action_smoothness": 0.0,
        }
        observation: Any = None
        info: dict[str, Any] = {}
        terminated = False
        truncated = False
        executed_steps = 0
        for _ in range(self.repeat_steps):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total_reward += discount * float(reward)
            for name in component_totals:
                component_totals[name] += discount * float(info[name])
            discount *= self.micro_discount_gamma
            executed_steps += 1
            if terminated or truncated:
                break
        result_info = dict(info)
        result_info.update(component_totals)
        result_info["r_total"] = total_reward
        result_info["macro_executed_outer_steps"] = executed_steps
        result_info["macro_requested_outer_steps"] = self.repeat_steps
        result_info["macro_discount_to_next_state"] = (
            self.micro_discount_gamma ** executed_steps
        )
        return observation, total_reward, terminated, truncated, result_info

    @property
    def cfg(self):
        return self.env.unwrapped.cfg

    @property
    def action_contract(self):
        return self.env.unwrapped.action_contract

    @property
    def observation_contract(self):
        return self.env.unwrapped.observation_contract
