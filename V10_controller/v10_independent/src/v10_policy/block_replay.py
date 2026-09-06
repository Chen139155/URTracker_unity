"""Project physical-step behavior replay into held-action learner blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .replay_testbench import (
    DEFAULT_JOINT_STATE_QUOTAS,
    JOINT_STATE_NAMES,
    ReplayTestbench,
)


BLOCK_REPLAY_PROFILE = "held_target_0p5s_gamma099_v1"


@dataclass(frozen=True)
class BlockProjectionSummary:
    source_transition_count: int
    block_transition_count: int
    episode_count: int
    blocks_per_episode: int
    outer_steps_per_block: int
    decision_interval_seconds: float
    micro_discount_gamma: float
    macro_discount_gamma: float
    maximum_reward_reconstruction_error: float
    maximum_observation_continuity_error: float
    nonconstant_command_block_count: int
    incomplete_block_count: int
    target_not_reached_count: int
    weighted_joint_state_shares: dict[str, float]


def _coverage_weights(codes: np.ndarray) -> np.ndarray:
    counts = np.bincount(codes.astype(np.int64), minlength=4)
    if np.any(counts == 0):
        missing = [
            JOINT_STATE_NAMES[index] for index in np.flatnonzero(counts == 0)
        ]
        raise ValueError(f"block replay joint-state coverage is missing: {missing}")
    quotas = np.asarray(DEFAULT_JOINT_STATE_QUOTAS, dtype=np.float64)
    weights = quotas[codes] / counts[codes]
    weights *= len(weights) / np.sum(weights)
    return weights.astype(np.float32)


def _stack(
    records: dict[str, list[Any]],
    source: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for name, values in records.items():
        if name == "rewards":
            arrays[name] = np.asarray(values, dtype=np.float64)
        elif name in source:
            arrays[name] = np.asarray(values, dtype=source[name].dtype)
        elif name in {"block_source_start_indices", "block_source_stop_indices"}:
            arrays[name] = np.asarray(values, dtype=np.int64)
        elif name == "block_outer_step_count":
            arrays[name] = np.asarray(values, dtype=np.int16)
        elif name == "block_discount_to_next_state":
            arrays[name] = np.asarray(values, dtype=np.float64)
        elif name == "block_target_reached":
            arrays[name] = np.asarray(values, dtype=np.bool_)
        else:
            raise KeyError(f"no dtype rule for block field {name}")
    return arrays


def project_behavior_replay_to_blocks(
    source: ReplayTestbench,
    *,
    outer_steps_per_block: int,
    outer_dt_seconds: float,
    micro_discount_gamma: float,
) -> tuple[ReplayTestbench, BlockProjectionSummary]:
    """Aggregate complete held-command blocks without rerunning dynamics."""

    if outer_steps_per_block <= 0:
        raise ValueError("outer steps per block must be positive")
    if outer_dt_seconds <= 0.0:
        raise ValueError("outer dt must be positive")
    if not 0.0 < micro_discount_gamma <= 1.0:
        raise ValueError("micro discount gamma must lie in (0, 1]")
    source.validate()
    arrays = source.arrays
    transition_fields_at_start = (
        "scenario_ids",
        "group_ids",
        "seeds",
        "abilities",
        "behavior_profile_codes",
        "participation_low",
        "recruitment_fractions",
        "gaze_grade_codes",
        "gaze_relative_errors",
        "joint_state_codes",
    )
    mean_fields = (
        "patient_active_force_n",
        "patient_passive_force_n",
        "robot_force_n",
        "tracking_errors_m",
    )
    any_fields = (
        "capacity_limited",
        "challenge_recovery_occurred",
        "robot_force_limited",
        "numerical_failure",
    )
    record_names = (
        "observations",
        "commanded_actions",
        "actions",
        "residual_actions",
        "rewards",
        "next_observations",
        "terminated",
        "truncated",
        "dones",
        "episode_ids",
        "step_indices",
        "time_seconds",
        *transition_fields_at_start,
        *mean_fields,
        *any_fields,
        "action_boundary",
        "block_source_start_indices",
        "block_source_stop_indices",
        "block_outer_step_count",
        "block_discount_to_next_state",
        "block_target_reached",
    )
    records: dict[str, list[Any]] = {name: [] for name in record_names}
    discounts = micro_discount_gamma ** np.arange(
        outer_steps_per_block, dtype=np.float64
    )
    nonconstant_blocks = 0
    incomplete_blocks = 0
    target_not_reached = 0
    expected_block_rewards: list[float] = []

    episode_ids = arrays["episode_ids"]
    unique_episodes = np.unique(episode_ids)
    blocks_per_episode: int | None = None
    for episode_id in unique_episodes:
        episode_indices = np.flatnonzero(episode_ids == episode_id)
        if len(episode_indices) % outer_steps_per_block != 0:
            raise ValueError("episode does not contain complete action blocks")
        episode_block_count = len(episode_indices) // outer_steps_per_block
        if blocks_per_episode is None:
            blocks_per_episode = episode_block_count
        elif blocks_per_episode != episode_block_count:
            raise ValueError("episodes do not share one block count")

        for block_index in range(episode_block_count):
            start_offset = block_index * outer_steps_per_block
            stop_offset = start_offset + outer_steps_per_block
            block = episode_indices[start_offset:stop_offset]
            start = int(block[0])
            stop = int(block[-1])
            commands = arrays["commanded_actions"][block]
            command_constant = np.array_equal(
                commands,
                np.repeat(commands[:1], len(commands), axis=0),
            )
            nonconstant_blocks += int(not command_constant)
            if not command_constant:
                raise ValueError("source command changes inside a learner block")
            if np.any(arrays["dones"][block[:-1]]):
                incomplete_blocks += 1
                raise ValueError("source episode ends inside a learner block")

            macro_reward = float(
                np.sum(
                    discounts * arrays["rewards"][block].astype(np.float64),
                    dtype=np.float64,
                )
            )
            expected_block_rewards.append(macro_reward)
            target_reached = bool(
                np.allclose(
                    arrays["actions"][stop],
                    commands[0],
                    rtol=0.0,
                    atol=1e-6,
                )
            )
            target_not_reached += int(not target_reached)

            records["observations"].append(arrays["observations"][start])
            records["commanded_actions"].append(commands[0])
            records["actions"].append(arrays["actions"][stop])
            records["residual_actions"].append(arrays["residual_actions"][stop])
            records["rewards"].append(macro_reward)
            records["next_observations"].append(arrays["next_observations"][stop])
            records["terminated"].append(bool(np.any(arrays["terminated"][block])))
            records["truncated"].append(bool(np.any(arrays["truncated"][block])))
            records["dones"].append(
                bool(np.any(arrays["terminated"][block] | arrays["truncated"][block]))
            )
            records["episode_ids"].append(episode_id)
            records["step_indices"].append(block_index)
            records["time_seconds"].append(arrays["time_seconds"][start])
            for name in transition_fields_at_start:
                records[name].append(arrays[name][start])
            for name in mean_fields:
                records[name].append(np.mean(arrays[name][block], axis=0))
            for name in any_fields:
                records[name].append(bool(np.any(arrays[name][block])))
            records["action_boundary"].append(
                bool(np.any(np.abs(commands[0]) >= 0.99))
            )
            records["block_source_start_indices"].append(start)
            records["block_source_stop_indices"].append(stop)
            records["block_outer_step_count"].append(len(block))
            records["block_discount_to_next_state"].append(
                micro_discount_gamma ** len(block)
            )
            records["block_target_reached"].append(target_reached)

    result_arrays = _stack(records, arrays)
    result_arrays["sampling_weights"] = _coverage_weights(
        result_arrays["joint_state_codes"]
    )
    for name, values in arrays.items():
        if name.startswith("episode_") and name != "episode_ids":
            result_arrays[name] = values.copy()

    expected_rewards = np.asarray(expected_block_rewards, dtype=np.float64)
    maximum_reward_error = float(
        np.max(np.abs(result_arrays["rewards"] - expected_rewards))
    )

    manifest = dict(source.manifest)
    manifest.update(
        {
            "temporal_contract": BLOCK_REPLAY_PROFILE,
            "physical_outer_steps_per_transition": outer_steps_per_block,
            "decision_interval_seconds": (
                outer_steps_per_block * outer_dt_seconds
            ),
            "micro_discount_gamma": micro_discount_gamma,
            "macro_discount_gamma": (
                micro_discount_gamma**outer_steps_per_block
            ),
            "reward_semantics": "discounted sum of source micro rewards",
            "action_semantics": "normalized target command held for full block",
            "audit_metadata_semantics": {
                "joint_state_and_labels": "first source transition in block",
                "force_and_tracking_fields": "mean across block",
                "boolean_events": "any source transition in block",
            },
        }
    )
    result = ReplayTestbench(arrays=result_arrays, manifest=manifest)
    validation = result.validate()
    same_episode = result_arrays["episode_ids"][1:] == result_arrays["episode_ids"][:-1]
    continuity_error = float(
        np.max(
            np.abs(
                result_arrays["next_observations"][:-1][same_episode]
                - result_arrays["observations"][1:][same_episode]
            )
        )
    )
    probabilities = (
        result_arrays["sampling_weights"].astype(np.float64)
        / np.sum(result_arrays["sampling_weights"])
    )
    codes = result_arrays["joint_state_codes"].astype(np.int64)
    shares = {
        name: float(np.sum(probabilities[codes == index]))
        for index, name in enumerate(JOINT_STATE_NAMES)
    }
    summary = BlockProjectionSummary(
        source_transition_count=source.size,
        block_transition_count=result.size,
        episode_count=validation["episode_count"],
        blocks_per_episode=int(blocks_per_episode or 0),
        outer_steps_per_block=outer_steps_per_block,
        decision_interval_seconds=outer_steps_per_block * outer_dt_seconds,
        micro_discount_gamma=micro_discount_gamma,
        macro_discount_gamma=micro_discount_gamma**outer_steps_per_block,
        maximum_reward_reconstruction_error=maximum_reward_error,
        maximum_observation_continuity_error=continuity_error,
        nonconstant_command_block_count=nonconstant_blocks,
        incomplete_block_count=incomplete_blocks,
        target_not_reached_count=target_not_reached,
        weighted_joint_state_shares=shares,
    )
    return result, summary
