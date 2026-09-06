from __future__ import annotations

import numpy as np

from v10_env.behavior import BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import (
    DECISION_INTERVAL_SECONDS,
    decision_repeat_steps,
    decisions_per_episode,
    make_complete_session_env,
)
from v10_policy.replay_testbench import ReplayScenario


def _scenario(profile: BehaviorProfile) -> ReplayScenario:
    return ReplayScenario(
        scenario_id=0,
        group_id=1,
        seed=2026080401,
        ability=0.8,
        behavior_profile=profile.value,
        low_recruitment_fraction=0.5,
        initial_phase_rad=0.0,
        trajectory_period_seconds=8.0,
    )


def test_complete_session_uses_fifty_continuing_decisions() -> None:
    config = V10EnvConfig()
    assert decision_repeat_steps(config) == 25
    assert decisions_per_episode(config) == 50
    assert DECISION_INTERVAL_SECONDS == 0.5

    env = make_complete_session_env(
        config,
        scheduler_seed=41,
        scenarios=(_scenario(BehaviorProfile.STABLE_ATTENTIVE),),
    )
    assert env.micro_discount_gamma == np.float_power(0.99, 1.0 / 25.0)
    assert np.isclose(env.macro_discount_gamma, 0.99)
    observation, _ = env.reset(seed=41)
    decision_count = 0
    physical_step_count = 0
    try:
        while True:
            next_observation, reward, terminated, truncated, info = env.step(
                np.zeros(env.action_space.shape, dtype=np.float32)
            )
            assert np.all(np.isfinite(observation))
            assert np.all(np.isfinite(next_observation))
            assert np.isfinite(reward)
            physical_step_count += int(info["macro_executed_outer_steps"])
            decision_count += 1
            observation = next_observation
            if terminated or truncated:
                break
    finally:
        env.close()

    assert decision_count == 50
    assert physical_step_count == config.max_steps == 1250
    assert not terminated
    assert truncated


def test_recurrent_path_is_visible_across_one_complete_session() -> None:
    config = V10EnvConfig()
    env = make_complete_session_env(
        config,
        scheduler_seed=42,
        scenarios=(_scenario(BehaviorProfile.RECURRENT_LAPSE),),
    )
    observation, info = env.reset(seed=42)
    states = [str(info["participation_state"])]
    try:
        while True:
            observation, _, terminated, truncated, info = env.step(
                np.zeros(env.action_space.shape, dtype=np.float32)
            )
            states.append(str(info["participation_state"]))
            if terminated or truncated:
                break
    finally:
        env.close()

    assert states[0] == "high"
    behavior = env.unwrapped.patient.behavior
    assert behavior.gaze_event_count >= 2
    assert behavior.transition_count >= 3
