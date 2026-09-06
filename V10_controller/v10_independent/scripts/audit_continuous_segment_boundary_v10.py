"""Audit that a 25 s learner chunk can continue without resetting the patient.

The environment's configured 25 s horizon is retained because the approved
gaze generator uses it for its normalized progress.  This audit masks only the
artificial time-limit signal between two chunks and verifies that the physical
state, patient state, and recurrent replay contract continue across that
boundary.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import gymnasium as gym
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from train_single_low_ability_finite_episode_sac_v10 import (  # noqa: E402
    TRAIN_GAZE_SOURCES,
    TRAIN_SCHEDULER_SEED,
    _training_scenarios,
)


REPORT = ROOT / "reports" / "E0_CONTINUOUS_SEGMENT_BOUNDARY_AUDIT.json"
CHUNK_DECISIONS = 50
CHUNK_COUNT = 2
TOTAL_DECISIONS = CHUNK_DECISIONS * CHUNK_COUNT


class MaskArtificialTimeLimit(gym.Wrapper):
    """Keep the simulator running after its 25 s bookkeeping limit.

    The underlying environment is allowed to keep its approved 25 s progress
    scale.  Only the truncation flag is hidden until the requested continuous
    stream length is reached.
    """

    def __init__(self, env: gym.Env, *, total_outer_steps: int) -> None:
        super().__init__(env)
        if total_outer_steps <= 0:
            raise ValueError("total_outer_steps must be positive")
        self.total_outer_steps = int(total_outer_steps)
        self.outer_steps = 0

    def reset(self, *args: Any, **kwargs: Any):
        self.outer_steps = 0
        return self.env.reset(*args, **kwargs)

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.outer_steps += 1
        if truncated and not terminated and self.outer_steps < self.total_outer_steps:
            truncated = False
        return observation, reward, terminated, truncated, info


def _make_env(config: V10EnvConfig):
    base = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=TRAIN_SCHEDULER_SEED,
        scenarios=(_training_scenarios()[0],),
        allowed_gaze_trials=TRAIN_GAZE_SOURCES,
    )
    # The macro wrapper is outside the masking wrapper so every physical step
    # in a decision remains available at the artificial 25 s boundary.
    base_env = base.env
    base.env = MaskArtificialTimeLimit(
        base_env,
        total_outer_steps=CHUNK_COUNT * config.max_steps,
    )
    return base


def _actions(env: Any) -> np.ndarray:
    residuals = np.asarray(
        [-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.0, 1.20],
        dtype=np.float64,
    )
    normalized = np.stack(
        [env.action_contract.residual_to_normalized([value]) for value in residuals]
    ).astype(np.float32)
    return np.stack(
        [normalized[(index // 4) % len(normalized)] for index in range(TOTAL_DECISIONS)]
    )


def _collect(env: Any, actions: np.ndarray) -> dict[str, Any]:
    observation, reset_info = env.reset(seed=TRAIN_SCHEDULER_SEED)
    observations = [np.asarray(observation, dtype=np.float32)]
    rewards: list[float] = []
    components: list[list[float]] = []
    commanded: list[np.ndarray] = []
    executed: list[np.ndarray] = []
    terminated: list[bool] = []
    truncated: list[bool] = []
    boundary: dict[str, Any] | None = None
    force_limits = 0
    for decision, action in enumerate(actions):
        next_observation, reward, done, cut, info = env.step(action)
        commanded.append(action.copy())
        executed.append(np.asarray(info["normalized_policy_action"], dtype=np.float32))
        observations.append(np.asarray(next_observation, dtype=np.float32))
        rewards.append(float(reward))
        components.append(
            [float(info[name]) for name in ("r_tracking", "r_robot_contribution", "r_action_smoothness")]
        )
        terminated.append(bool(done))
        truncated.append(bool(cut))
        force_limits += int(bool(info["robot_force_limited"]))
        if decision == CHUNK_DECISIONS - 1:
            boundary = {
                "time_seconds": float(info["time_seconds"]),
                "step_index": int(info["step_index"]),
                "truncated": bool(cut),
                "terminated": bool(done),
                "gaze_source_sequence_index": int(info["gaze_source_sequence_index"]),
                "participation_state": str(info["participation_state"]),
                "patient_transition_count": int(
                    env.unwrapped.patient.behavior.transition_count
                ),
            }
        if done or cut:
            if decision != TOTAL_DECISIONS - 1:
                raise RuntimeError("continuous stream ended before its final decision")
        observation = next_observation
    assert boundary is not None
    next_info = info
    return {
        "reset_info": reset_info,
        "observations": np.stack(observations),
        "commanded_actions": np.stack(commanded),
        "executed_actions": np.stack(executed),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "reward_components": np.asarray(components, dtype=np.float64),
        "terminated": np.asarray(terminated, dtype=bool),
        "truncated": np.asarray(truncated, dtype=bool),
        "boundary": boundary,
        "end": {
            "time_seconds": float(next_info["time_seconds"]),
            "step_index": int(next_info["step_index"]),
            "gaze_source_sequence_index": int(next_info["gaze_source_sequence_index"]),
            "participation_state": str(next_info["participation_state"]),
            "patient_transition_count": int(
                env.unwrapped.patient.behavior.transition_count
            ),
        },
        "force_limits": force_limits,
    }


def run() -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    env = _make_env(config)
    actions = _actions(env)
    try:
        data = _collect(env, actions)
    finally:
        env.close()

    replay = EpisodeSequenceReplay(
        int(data["observations"].shape[1]),
        int(data["commanded_actions"].shape[1]),
        burn_in_steps=4,
        unroll_steps=8,
        expected_episode_steps=TOTAL_DECISIONS,
        bootstrap_time_limits=True,
        seed=2026080701,
    )
    replay.add_episode(
        session_id="continuous-boundary-smoke",
        scenario_group_id="low-ability-stable",
        observations=data["observations"],
        commanded_actions=data["commanded_actions"],
        executed_actions=data["executed_actions"],
        rewards=data["rewards"],
        reward_components=data["reward_components"],
        terminated=data["terminated"],
        truncated=data["truncated"],
    )
    sampled = replay.sample(256)
    crosses_boundary = bool(
        np.any(
            (sampled.decision_indices[:, :-1] < CHUNK_DECISIONS)
            & (sampled.decision_indices[:, 1:] >= CHUNK_DECISIONS)
        )
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "audit": "continuous_two_chunk_boundary_smoke",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "chunk_seconds": 25.0,
        "chunk_count": CHUNK_COUNT,
        "decision_count": TOTAL_DECISIONS,
        "artificial_time_limit_masked_only_between_chunks": True,
        "boundary": data["boundary"],
        "end": data["end"],
        "boundary_continues": bool(
            not data["boundary"]["truncated"]
            and not data["boundary"]["terminated"]
            and data["end"]["step_index"] == CHUNK_COUNT * config.max_steps
            and np.isclose(
                data["end"]["time_seconds"],
                CHUNK_COUNT * config.episode_seconds,
                rtol=0.0,
                atol=1.0e-9,
            )
            and data["end"]["gaze_source_sequence_index"]
            == data["boundary"]["gaze_source_sequence_index"]
        ),
        "replay": {
            "episode_steps": replay.expected_episode_steps,
            "bootstrap_time_limits": replay.bootstrap_time_limits,
            "sampled_sequence_count": int(len(sampled.decision_indices)),
            "sampled_sequence_crossed_logical_boundary": crosses_boundary,
            "boundary_bootstrap_mask": float(
                sampled.bootstrap_mask[
                    np.flatnonzero(
                        np.any(
                            sampled.decision_indices == CHUNK_DECISIONS - 1,
                            axis=1,
                        )
                    )[0],
                    np.flatnonzero(
                        sampled.decision_indices[
                            np.flatnonzero(
                                np.any(
                                    sampled.decision_indices
                                    == CHUNK_DECISIONS - 1,
                                    axis=1,
                                )
                            )[0]
                        ]
                        == CHUNK_DECISIONS - 1
                    )[0]
                ]
                if np.any(
                    np.any(
                        sampled.decision_indices == CHUNK_DECISIONS - 1,
                        axis=1,
                    )
                )
                else None
            ),
        },
        "all_finite": bool(
            np.all(np.isfinite(data["observations"]))
            and np.all(np.isfinite(data["rewards"]))
            and np.all(np.isfinite(data["reward_components"]))
        ),
        "robot_force_limit_count": int(data["force_limits"]),
    }
    report["passed"] = bool(
        report["boundary_continues"]
        and report["replay"]["sampled_sequence_crossed_logical_boundary"]
        and report["replay"]["boundary_bootstrap_mask"] == 1.0
        and report["all_finite"]
        and report["robot_force_limit_count"] == 0
    )
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
