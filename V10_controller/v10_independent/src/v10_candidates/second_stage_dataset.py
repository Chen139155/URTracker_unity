"""Candidate-only paired data for the second-stage participation decision.

This module deliberately lives outside the default V10 environment and policy
paths.  It enumerates declared behavior histories; it does not estimate their
clinical frequency.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from v10_env.config import V10EnvConfig

from .participation_dynamics import CandidateParticipationDynamicsEnv
from .participation_profiles import build_behavior_archetypes


@dataclass(frozen=True)
class SecondStageResponseDataset:
    """Seven-action returns grouped by response pair and root seed."""

    observations: np.ndarray
    normalized_actions: np.ndarray
    residual_actions: np.ndarray
    discounted_returns: np.ndarray
    maximum_tracking_errors_m: np.ndarray
    robot_force_limited: np.ndarray
    numerical_failure: np.ndarray
    group_indices: np.ndarray
    group_seeds: np.ndarray
    state_ids: np.ndarray
    pair_ids: np.ndarray
    profile_names: tuple[str, ...]
    abilities: np.ndarray
    low_recruitment_fractions: np.ndarray
    initial_phases_rad: np.ndarray
    checkpoint_tracking_errors_m: np.ndarray

    @property
    def sample_count(self) -> int:
        return int(self.discounted_returns.size)

    @property
    def state_count(self) -> int:
        return int(np.unique(self.state_ids).size)

    @property
    def pair_count(self) -> int:
        return int(np.unique(self.pair_ids).size)

    @property
    def independent_group_count(self) -> int:
        return int(np.unique(self.group_indices).size)

    def validate(self, expected_residual_grid: Sequence[float]) -> None:
        count = self.sample_count
        arrays = (
            self.observations,
            self.normalized_actions,
            self.residual_actions,
            self.maximum_tracking_errors_m,
            self.robot_force_limited,
            self.numerical_failure,
            self.group_indices,
            self.group_seeds,
            self.state_ids,
            self.pair_ids,
            self.abilities,
            self.low_recruitment_fractions,
            self.initial_phases_rad,
            self.checkpoint_tracking_errors_m,
        )
        if any(len(array) != count for array in arrays):
            raise ValueError("all second-stage dataset arrays must align")
        if len(self.profile_names) != count:
            raise ValueError("profile_names must align with samples")
        numeric = (
            self.observations,
            self.normalized_actions,
            self.residual_actions,
            self.discounted_returns,
            self.maximum_tracking_errors_m,
            self.abilities,
            self.low_recruitment_fractions,
            self.initial_phases_rad,
            self.checkpoint_tracking_errors_m,
        )
        if any(not np.all(np.isfinite(array)) for array in numeric):
            raise ValueError("second-stage dataset contains non-finite values")
        expected = np.asarray(expected_residual_grid, dtype=np.float64)
        for state_id in np.unique(self.state_ids):
            selected = self.state_ids == state_id
            actions = np.sort(self.residual_actions[selected].astype(np.float64))
            if actions.shape != expected.shape or not np.allclose(actions, expected):
                raise ValueError("each state must contain the complete action grid")
            if np.unique(self.group_indices[selected]).size != 1:
                raise ValueError("one state cannot cross root-seed groups")
            if len(set(np.asarray(self.profile_names)[selected].tolist())) != 1:
                raise ValueError("one state cannot contain multiple profiles")
        for pair_id in np.unique(self.pair_ids):
            selected = self.pair_ids == pair_id
            if np.unique(self.group_indices[selected]).size != 1:
                raise ValueError("one response pair cannot cross root-seed groups")
            if len(set(np.asarray(self.profile_names)[selected].tolist())) != 2:
                raise ValueError("each pair must contain both response profiles")


def save_second_stage_response_dataset(
    dataset: SecondStageResponseDataset,
    path: str | Path,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        observations=dataset.observations,
        normalized_actions=dataset.normalized_actions,
        residual_actions=dataset.residual_actions,
        discounted_returns=dataset.discounted_returns,
        maximum_tracking_errors_m=dataset.maximum_tracking_errors_m,
        robot_force_limited=dataset.robot_force_limited,
        numerical_failure=dataset.numerical_failure,
        group_indices=dataset.group_indices,
        group_seeds=dataset.group_seeds,
        state_ids=dataset.state_ids,
        pair_ids=dataset.pair_ids,
        profile_names=np.asarray(dataset.profile_names, dtype=np.str_),
        abilities=dataset.abilities,
        low_recruitment_fractions=dataset.low_recruitment_fractions,
        initial_phases_rad=dataset.initial_phases_rad,
        checkpoint_tracking_errors_m=dataset.checkpoint_tracking_errors_m,
    )


def load_second_stage_response_dataset(
    path: str | Path,
) -> SecondStageResponseDataset:
    with np.load(Path(path), allow_pickle=False) as payload:
        return SecondStageResponseDataset(
            observations=payload["observations"].astype(np.float32),
            normalized_actions=payload["normalized_actions"].astype(np.float32),
            residual_actions=payload["residual_actions"].astype(np.float32),
            discounted_returns=payload["discounted_returns"].astype(np.float32),
            maximum_tracking_errors_m=payload[
                "maximum_tracking_errors_m"
            ].astype(np.float32),
            robot_force_limited=payload["robot_force_limited"].astype(np.bool_),
            numerical_failure=payload["numerical_failure"].astype(np.bool_),
            group_indices=payload["group_indices"].astype(np.int64),
            group_seeds=payload["group_seeds"].astype(np.int64),
            state_ids=payload["state_ids"].astype(np.int64),
            pair_ids=payload["pair_ids"].astype(np.int64),
            profile_names=tuple(str(value) for value in payload["profile_names"]),
            abilities=payload["abilities"].astype(np.float32),
            low_recruitment_fractions=payload[
                "low_recruitment_fractions"
            ].astype(np.float32),
            initial_phases_rad=payload["initial_phases_rad"].astype(np.float32),
            checkpoint_tracking_errors_m=payload[
                "checkpoint_tracking_errors_m"
            ].astype(np.float32),
        )


def _rollout_action(
    base_env: CandidateParticipationDynamicsEnv,
    action: np.ndarray,
    *,
    action_steps: int,
    followup_steps: int,
) -> dict[str, float | bool]:
    env = copy.deepcopy(base_env)
    zero = np.zeros_like(action)
    discounted_return = 0.0
    maximum_tracking_error_m = 0.0
    robot_force_limited = False
    numerical_failure = False
    for step in range(action_steps + followup_steps):
        selected = action if step < action_steps else zero
        _, reward, terminated, truncated, info = env.step(selected)
        if truncated:
            env.close()
            raise RuntimeError("second-stage branch truncated before audit horizon")
        discounted_return += (env.cfg.reward_discount_gamma**step) * float(reward)
        maximum_tracking_error_m = max(
            maximum_tracking_error_m,
            float(info["raw_observation"]["e_current_m"]),
        )
        robot_force_limited = robot_force_limited or bool(
            info["robot_force_limited"]
        )
        numerical_failure = numerical_failure or bool(terminated)
        if terminated:
            break
    env.close()
    return {
        "discounted_return": discounted_return,
        "maximum_tracking_error_m": maximum_tracking_error_m,
        "robot_force_limited": robot_force_limited,
        "numerical_failure": numerical_failure,
    }


def collect_second_stage_response_dataset(
    *,
    config: V10EnvConfig,
    group_indices: Iterable[int],
    seed_namespace: int,
    low_recruitment_fractions: Sequence[float],
    abilities: Sequence[float],
    initial_phases_rad: Sequence[float],
    event_onset_seconds: float,
    response_checkpoint_seconds: float,
    action_seconds: float,
    followup_seconds: float,
    comparison_range_m: float,
    recovery_after_seconds: float = 1.0,
    recurrent_gap_seconds: float = 1.5,
    motor_expression_delay_seconds: float = 0.08,
) -> SecondStageResponseDataset:
    """Collect complete response pairs and discard only pre-action exclusions."""

    groups = tuple(int(value) for value in group_indices)
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("group_indices must be non-empty and unique")
    if seed_namespace <= 0:
        raise ValueError("seed_namespace must be positive")
    profiles = {
        profile.name: profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=event_onset_seconds,
            recover_after_seconds=recovery_after_seconds,
            recurrent_gap_seconds=recurrent_gap_seconds,
            motor_expression_delay_seconds=motor_expression_delay_seconds,
        )
    }
    profile_names = (
        "single_lapse_then_recovery",
        "single_lapse_then_persistent_low",
    )
    prototype = CandidateParticipationDynamicsEnv(
        config,
        profile=profiles[profile_names[0]],
        ability=float(abilities[-1]),
        low_participation_recruitment_fraction=float(
            low_recruitment_fractions[0]
        ),
        seed=seed_namespace,
    )
    residual_grid = np.asarray(
        prototype.action_contract.calibration_residual_grid,
        dtype=np.float64,
    )
    actions = tuple(
        prototype.action_contract.residual_to_normalized([residual]).astype(
            np.float32
        )
        for residual in residual_grid
    )
    prototype.close()
    action_steps = int(round(action_seconds / config.outer_dt))
    followup_steps = int(round(followup_seconds / config.outer_dt))
    zero_action = np.zeros(1, dtype=np.float32)

    records: dict[str, list] = {
        "observations": [],
        "normalized_actions": [],
        "residual_actions": [],
        "discounted_returns": [],
        "maximum_tracking_errors_m": [],
        "robot_force_limited": [],
        "numerical_failure": [],
        "group_indices": [],
        "group_seeds": [],
        "state_ids": [],
        "pair_ids": [],
        "profile_names": [],
        "abilities": [],
        "low_recruitment_fractions": [],
        "initial_phases_rad": [],
        "checkpoint_tracking_errors_m": [],
    }
    state_counter = 0
    pair_counter = 0
    for group_index in groups:
        group_seed = int(seed_namespace) * 1_000 + group_index
        for rho_index, low_fraction in enumerate(low_recruitment_fractions):
            for ability_index, ability in enumerate(abilities):
                for phase_index, phase in enumerate(initial_phases_rad):
                    case_seed = (
                        int(seed_namespace) * 100_000
                        + group_index * 1_000
                        + rho_index * 100
                        + ability_index * 10
                        + phase_index
                    )
                    checkpoints = {}
                    for profile_name in profile_names:
                        env = CandidateParticipationDynamicsEnv(
                            config,
                            profile=profiles[profile_name],
                            ability=float(ability),
                            low_participation_recruitment_fraction=float(
                                low_fraction
                            ),
                            seed=case_seed,
                        )
                        observation, info = env.reset(
                            seed=case_seed,
                            options={
                                "trajectory_period_seconds": 8.0,
                                "initial_phase_rad": float(phase),
                                "initial_joint_offset_rad": [0.01, -0.01],
                            },
                        )
                        while env.time_seconds < response_checkpoint_seconds - 1e-12:
                            observation, _, terminated, truncated, info = env.step(
                                zero_action
                            )
                            if terminated or truncated:
                                env.close()
                                raise RuntimeError(
                                    "second-stage checkpoint replay failed"
                                )
                        checkpoints[profile_name] = {
                            "env": env,
                            "observation": observation.copy(),
                            "tracking_error_m": float(
                                info["raw_observation"]["e_current_m"]
                            ),
                        }
                    if not all(
                        checkpoint["tracking_error_m"] <= comparison_range_m
                        for checkpoint in checkpoints.values()
                    ):
                        for checkpoint in checkpoints.values():
                            checkpoint["env"].close()
                        continue
                    for profile_name in profile_names:
                        checkpoint = checkpoints[profile_name]
                        for residual, action in zip(residual_grid, actions, strict=True):
                            outcome = _rollout_action(
                                checkpoint["env"],
                                action,
                                action_steps=action_steps,
                                followup_steps=followup_steps,
                            )
                            records["observations"].append(
                                checkpoint["observation"].copy()
                            )
                            records["normalized_actions"].append(action.copy())
                            records["residual_actions"].append(float(residual))
                            records["discounted_returns"].append(
                                outcome["discounted_return"]
                            )
                            records["maximum_tracking_errors_m"].append(
                                outcome["maximum_tracking_error_m"]
                            )
                            records["robot_force_limited"].append(
                                outcome["robot_force_limited"]
                            )
                            records["numerical_failure"].append(
                                outcome["numerical_failure"]
                            )
                            records["group_indices"].append(group_index)
                            records["group_seeds"].append(group_seed)
                            records["state_ids"].append(state_counter)
                            records["pair_ids"].append(pair_counter)
                            records["profile_names"].append(profile_name)
                            records["abilities"].append(float(ability))
                            records["low_recruitment_fractions"].append(
                                float(low_fraction)
                            )
                            records["initial_phases_rad"].append(float(phase))
                            records["checkpoint_tracking_errors_m"].append(
                                checkpoint["tracking_error_m"]
                            )
                        checkpoint["env"].close()
                        state_counter += 1
                    pair_counter += 1

    dataset = SecondStageResponseDataset(
        observations=np.asarray(records["observations"], dtype=np.float32),
        normalized_actions=np.asarray(
            records["normalized_actions"], dtype=np.float32
        ),
        residual_actions=np.asarray(records["residual_actions"], dtype=np.float32),
        discounted_returns=np.asarray(
            records["discounted_returns"], dtype=np.float32
        ),
        maximum_tracking_errors_m=np.asarray(
            records["maximum_tracking_errors_m"], dtype=np.float32
        ),
        robot_force_limited=np.asarray(
            records["robot_force_limited"], dtype=np.bool_
        ),
        numerical_failure=np.asarray(records["numerical_failure"], dtype=np.bool_),
        group_indices=np.asarray(records["group_indices"], dtype=np.int64),
        group_seeds=np.asarray(records["group_seeds"], dtype=np.int64),
        state_ids=np.asarray(records["state_ids"], dtype=np.int64),
        pair_ids=np.asarray(records["pair_ids"], dtype=np.int64),
        profile_names=tuple(records["profile_names"]),
        abilities=np.asarray(records["abilities"], dtype=np.float32),
        low_recruitment_fractions=np.asarray(
            records["low_recruitment_fractions"], dtype=np.float32
        ),
        initial_phases_rad=np.asarray(
            records["initial_phases_rad"], dtype=np.float32
        ),
        checkpoint_tracking_errors_m=np.asarray(
            records["checkpoint_tracking_errors_m"], dtype=np.float32
        ),
    )
    dataset.validate(residual_grid)
    return dataset
