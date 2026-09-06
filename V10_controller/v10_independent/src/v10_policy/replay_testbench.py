"""Full-transition replay testbench for the V10 behavior-tree patient."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from v10_env.behavior import BEHAVIOR_PROFILE_NAMES, BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)


GAZE_GRADES = ("normal", "mild", "severe")
JOINT_STATE_NAMES = (
    "high_participation_normal_gaze",
    "low_participation_abnormal_gaze",
    "low_participation_normal_gaze",
    "high_participation_abnormal_gaze",
)
DEFAULT_JOINT_STATE_QUOTAS = (0.35, 0.30, 0.30, 0.05)


@dataclass(frozen=True)
class ReplayScenario:
    scenario_id: int
    group_id: int
    seed: int
    ability: float
    behavior_profile: str
    low_recruitment_fraction: float
    initial_phase_rad: float
    trajectory_period_seconds: float


@dataclass
class ReplayTestbench:
    arrays: dict[str, np.ndarray]
    manifest: dict[str, object]

    @property
    def size(self) -> int:
        return int(self.arrays["rewards"].shape[0])

    def validate(self) -> dict[str, object]:
        arrays = self.arrays
        required = {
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
            "scenario_ids",
            "group_ids",
            "seeds",
            "abilities",
            "behavior_profile_codes",
            "participation_low",
            "recruitment_fractions",
            "gaze_grade_codes",
            "gaze_relative_errors",
            "patient_active_force_n",
            "patient_passive_force_n",
            "robot_force_n",
            "tracking_errors_m",
            "capacity_limited",
            "challenge_recovery_occurred",
            "robot_force_limited",
            "numerical_failure",
            "action_boundary",
            "joint_state_codes",
            "sampling_weights",
        }
        missing = required - set(arrays)
        if missing:
            raise ValueError(f"replay dataset is missing fields: {sorted(missing)}")
        size = self.size
        for name in required:
            if arrays[name].shape[0] != size:
                raise ValueError(f"{name} does not share the transition axis")
        numeric_names = (
            "observations",
            "commanded_actions",
            "actions",
            "residual_actions",
            "rewards",
            "next_observations",
            "time_seconds",
            "abilities",
            "recruitment_fractions",
            "gaze_relative_errors",
            "patient_active_force_n",
            "patient_passive_force_n",
            "robot_force_n",
            "tracking_errors_m",
            "sampling_weights",
        )
        if any(not np.all(np.isfinite(arrays[name])) for name in numeric_names):
            raise ValueError("replay dataset contains a non-finite numeric value")
        if not np.array_equal(
            arrays["dones"], arrays["terminated"] | arrays["truncated"]
        ):
            raise ValueError("done must equal terminated OR truncated")
        episode_ids = arrays["episode_ids"]
        continuity_failures = 0
        incomplete_episodes = 0
        for episode_id in np.unique(episode_ids):
            indices = np.flatnonzero(episode_ids == episode_id)
            if not np.array_equal(
                arrays["step_indices"][indices],
                np.arange(len(indices), dtype=arrays["step_indices"].dtype),
            ):
                continuity_failures += 1
            if len(indices) > 1 and not np.allclose(
                arrays["next_observations"][indices[:-1]],
                arrays["observations"][indices[1:]],
                atol=1e-7,
            ):
                continuity_failures += 1
            if not arrays["dones"][indices[-1]]:
                incomplete_episodes += 1
        if continuity_failures or incomplete_episodes:
            raise ValueError("episode continuity or terminal coverage failed")
        counts = np.bincount(
            arrays["joint_state_codes"].astype(np.int64), minlength=4
        )
        return {
            "transition_count": size,
            "episode_count": int(len(np.unique(episode_ids))),
            "joint_state_counts": {
                name: int(counts[index])
                for index, name in enumerate(JOINT_STATE_NAMES)
            },
            "action_boundary_fraction": float(np.mean(arrays["action_boundary"])),
            "commanded_action_min": float(np.min(arrays["commanded_actions"])),
            "commanded_action_max": float(np.max(arrays["commanded_actions"])),
            "executed_action_min": float(np.min(arrays["actions"])),
            "executed_action_max": float(np.max(arrays["actions"])),
            "numerical_failure_count": int(np.sum(arrays["numerical_failure"])),
            "robot_force_limited_count": int(np.sum(arrays["robot_force_limited"])),
            "continuity_failures": continuity_failures,
            "incomplete_episodes": incomplete_episodes,
        }

    def save(self, path: str | Path) -> dict[str, str]:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **self.arrays)
        data_hash = _sha256(destination)
        manifest_path = destination.with_suffix(".manifest.json")
        payload = dict(self.manifest)
        payload["dataset_path"] = str(destination)
        payload["dataset_sha256"] = data_hash
        payload["episode_seeds"] = [
            int(value) for value in self.arrays["episode_seeds"]
        ]
        payload["episode_group_ids"] = [
            int(value) for value in self.arrays["episode_group_ids"]
        ]
        payload["validation"] = self.validate()
        manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return {
            "dataset": str(destination),
            "dataset_sha256": data_hash,
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
        }


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _joint_state_code(participation_state: str, gaze_grade: str) -> int:
    low = participation_state == "low"
    abnormal = gaze_grade != "normal"
    if not low and not abnormal:
        return 0
    if low and abnormal:
        return 1
    if low and not abnormal:
        return 2
    return 3


def _sampling_weights(
    codes: np.ndarray,
    quotas: Sequence[float] = DEFAULT_JOINT_STATE_QUOTAS,
) -> np.ndarray:
    quota = np.asarray(quotas, dtype=np.float64)
    if quota.shape != (4,) or np.any(quota <= 0.0) or not np.isclose(quota.sum(), 1.0):
        raise ValueError("joint-state quotas must be four positive values summing to one")
    counts = np.bincount(codes.astype(np.int64), minlength=4)
    if np.any(counts == 0):
        missing = [JOINT_STATE_NAMES[index] for index in np.flatnonzero(counts == 0)]
        raise ValueError(f"joint-state replay coverage is missing: {missing}")
    weights = quota[codes] / counts[codes]
    weights *= len(weights) / np.sum(weights)
    return weights.astype(np.float32)


def build_balanced_action_schedule(
    env: V10AssistEnv,
    *,
    seed: int,
    episode_steps: int,
    block_steps: int = 25,
) -> np.ndarray:
    if episode_steps <= 0 or block_steps <= 0:
        raise ValueError("episode and action-block lengths must be positive")
    rng = np.random.default_rng(seed)
    block_count = int(np.ceil(episode_steps / block_steps))
    residual_grid = np.asarray(
        env.action_contract.calibration_residual_grid,
        dtype=np.float64,
    )
    grid_block_count = int(np.floor(0.70 * block_count))
    grid_cycles: list[np.ndarray] = []
    remaining = grid_block_count
    while remaining > 0:
        cycle = rng.permutation(residual_grid)
        grid_cycles.append(cycle[:remaining])
        remaining -= min(remaining, len(cycle))
    grid_values = (
        np.concatenate(grid_cycles)
        if grid_cycles
        else np.empty(0, dtype=np.float64)
    )
    interior_count = block_count - grid_block_count
    interior_normalized = rng.uniform(-0.85, 0.85, size=interior_count)
    interior_residual = np.asarray(
        [
            env.action_contract.normalized_to_residual([value])[0]
            for value in interior_normalized
        ],
        dtype=np.float64,
    )
    residual_blocks = np.concatenate([grid_values, interior_residual])
    rng.shuffle(residual_blocks)
    normalized_blocks = np.asarray(
        [
            env.action_contract.residual_to_normalized([value])
            for value in residual_blocks
        ],
        dtype=np.float32,
    )
    return np.repeat(normalized_blocks, block_steps, axis=0)[:episode_steps]


def enumerate_replay_scenarios(
    *,
    group_ids: Iterable[int],
    abilities: Sequence[float] = (0.2, 0.5, 0.8),
    low_recruitment_fractions: Sequence[float] = (0.25, 0.50, 0.75),
    phases_rad: Sequence[float] = (0.0, np.pi / 2, np.pi, 3 * np.pi / 2),
    periods_seconds: Sequence[float] = (8.0, 11.0),
    seed_namespace: int = 20260804,
) -> tuple[ReplayScenario, ...]:
    scenarios: list[ReplayScenario] = []
    scenario_id = 0
    profiles = tuple(BEHAVIOR_PROFILE_NAMES)
    for group_offset, group_id in enumerate(group_ids):
        period = float(periods_seconds[group_offset % len(periods_seconds)])
        for ability_index, ability in enumerate(abilities):
            for phase_index, phase in enumerate(phases_rad):
                shared_seed = int(
                    seed_namespace * 10_000
                    + int(group_id) * 100
                    + ability_index * 10
                    + phase_index
                )
                for profile in profiles:
                    fractions = (
                        (0.50,)
                        if profile == BehaviorProfile.STABLE_ATTENTIVE.value
                        else low_recruitment_fractions
                    )
                    for fraction in fractions:
                        scenarios.append(
                            ReplayScenario(
                                scenario_id=scenario_id,
                                group_id=int(group_id),
                                seed=shared_seed,
                                ability=float(ability),
                                behavior_profile=profile,
                                low_recruitment_fraction=float(fraction),
                                initial_phase_rad=float(phase),
                                trajectory_period_seconds=period,
                            )
                        )
                        scenario_id += 1
    return tuple(scenarios)


def collect_replay_testbench(
    config: V10EnvConfig,
    scenarios: Sequence[ReplayScenario],
    *,
    split_name: str,
    allowed_gaze_trials: set[int] | None = None,
    config_path: str | Path | None = None,
) -> ReplayTestbench:
    if not scenarios:
        raise ValueError("at least one replay scenario is required")
    records: dict[str, list] = {
        name: []
        for name in (
            "observations", "commanded_actions", "actions", "residual_actions",
            "rewards", "next_observations", "terminated", "truncated", "dones",
            "episode_ids", "step_indices", "time_seconds", "scenario_ids",
            "group_ids", "seeds", "abilities", "behavior_profile_codes",
            "participation_low", "recruitment_fractions", "gaze_grade_codes",
            "gaze_relative_errors", "patient_active_force_n",
            "patient_passive_force_n", "robot_force_n", "tracking_errors_m",
            "capacity_limited", "robot_force_limited", "numerical_failure",
            "challenge_recovery_occurred", "action_boundary", "joint_state_codes",
        )
    }
    episode_metadata: dict[str, list] = {
        name: []
        for name in (
            "episode_ids", "scenario_ids", "group_ids", "seeds", "abilities",
            "behavior_profile_codes", "low_recruitment_fractions",
            "initial_phases_rad", "trajectory_periods_seconds",
            "gaze_source_sequence_indices", "gaze_source_start_indices",
        )
    }
    profile_codes = {name: index for index, name in enumerate(BEHAVIOR_PROFILE_NAMES)}
    grade_codes = {name: index for index, name in enumerate(GAZE_GRADES)}

    for episode_id, scenario in enumerate(scenarios):
        selected_seed = scenario.seed
        env = V10AssistEnv(config, seed=selected_seed)
        observation, info = env.reset(
            seed=selected_seed,
            options={
                "ability": scenario.ability,
                "behavior_profile": scenario.behavior_profile,
                "low_participation_recruitment_fraction": (
                    scenario.low_recruitment_fraction
                ),
                "initial_phase_rad": scenario.initial_phase_rad,
                "trajectory_period_seconds": scenario.trajectory_period_seconds,
                "allowed_gaze_source_indices": allowed_gaze_trials,
            },
        )

        action_schedule = build_balanced_action_schedule(
            env,
            seed=scenario.seed + 97,
            episode_steps=config.max_steps,
        )
        episode_metadata["episode_ids"].append(episode_id)
        episode_metadata["scenario_ids"].append(scenario.scenario_id)
        episode_metadata["group_ids"].append(scenario.group_id)
        episode_metadata["seeds"].append(selected_seed)
        episode_metadata["abilities"].append(scenario.ability)
        episode_metadata["behavior_profile_codes"].append(
            profile_codes[scenario.behavior_profile]
        )
        episode_metadata["low_recruitment_fractions"].append(
            scenario.low_recruitment_fraction
        )
        episode_metadata["initial_phases_rad"].append(scenario.initial_phase_rad)
        episode_metadata["trajectory_periods_seconds"].append(
            scenario.trajectory_period_seconds
        )
        episode_metadata["gaze_source_sequence_indices"].append(
            env.gaze.source_sequence_index
        )
        episode_metadata["gaze_source_start_indices"].append(
            env.gaze.source_start_index
        )

        for step_index, commanded_action in enumerate(action_schedule):
            next_observation, reward, terminated, truncated, next_info = env.step(
                commanded_action
            )
            executed_action = np.asarray(
                next_info["normalized_policy_action"], dtype=np.float32
            )
            residual_action = np.asarray(
                next_info["policy_action"], dtype=np.float32
            )
            participation_state = str(next_info["participation_state"])
            gaze_grade = str(next_info["gaze_attention_state"])
            joint_code = _joint_state_code(participation_state, gaze_grade)
            records["observations"].append(np.asarray(observation, dtype=np.float32))
            records["commanded_actions"].append(commanded_action.astype(np.float32))
            records["actions"].append(executed_action)
            records["residual_actions"].append(residual_action)
            records["rewards"].append(float(reward))
            records["next_observations"].append(
                np.asarray(next_observation, dtype=np.float32)
            )
            records["terminated"].append(bool(terminated))
            records["truncated"].append(bool(truncated))
            records["dones"].append(bool(terminated or truncated))
            records["episode_ids"].append(episode_id)
            records["step_indices"].append(step_index)
            records["time_seconds"].append(float(next_info["time_seconds"]))
            records["scenario_ids"].append(scenario.scenario_id)
            records["group_ids"].append(scenario.group_id)
            records["seeds"].append(selected_seed)
            records["abilities"].append(scenario.ability)
            records["behavior_profile_codes"].append(
                profile_codes[scenario.behavior_profile]
            )
            records["participation_low"].append(participation_state == "low")
            records["recruitment_fractions"].append(
                float(next_info["patient_recruitment_fraction"])
            )
            records["gaze_grade_codes"].append(grade_codes[gaze_grade])
            records["gaze_relative_errors"].append(
                float(next_info["gaze_motor_input_relative_error"])
            )
            records["patient_active_force_n"].append(
                np.asarray(next_info["patient_active_endpoint_force_n"], dtype=np.float32)
            )
            records["patient_passive_force_n"].append(
                np.asarray(next_info["patient_passive_endpoint_force_n"], dtype=np.float32)
            )
            records["robot_force_n"].append(
                np.asarray(next_info["robot_command_force_n"], dtype=np.float32)
            )
            records["tracking_errors_m"].append(
                float(next_info["raw_observation"]["e_current_m"])
            )
            records["capacity_limited"].append(
                bool(next_info["patient_capacity_limited"])
            )
            records["challenge_recovery_occurred"].append(
                bool(next_info["patient_challenge_recovery_occurred"])
            )
            records["robot_force_limited"].append(
                bool(next_info["robot_force_limited"])
            )
            records["numerical_failure"].append(bool(terminated))
            records["action_boundary"].append(
                bool(np.any(np.abs(executed_action) >= 0.99))
            )
            records["joint_state_codes"].append(joint_code)
            observation = next_observation
            info = next_info
            if terminated or truncated:
                break
        env.close()

    dtype_map = {
        "observations": np.float32,
        "commanded_actions": np.float32,
        "actions": np.float32,
        "residual_actions": np.float32,
        "rewards": np.float32,
        "next_observations": np.float32,
        "terminated": np.bool_,
        "truncated": np.bool_,
        "dones": np.bool_,
        "episode_ids": np.int32,
        "step_indices": np.int16,
        "time_seconds": np.float32,
        "scenario_ids": np.int32,
        "group_ids": np.int16,
        "seeds": np.int64,
        "abilities": np.float32,
        "behavior_profile_codes": np.int8,
        "participation_low": np.bool_,
        "recruitment_fractions": np.float32,
        "gaze_grade_codes": np.int8,
        "gaze_relative_errors": np.float32,
        "patient_active_force_n": np.float32,
        "patient_passive_force_n": np.float32,
        "robot_force_n": np.float32,
        "tracking_errors_m": np.float32,
        "capacity_limited": np.bool_,
        "challenge_recovery_occurred": np.bool_,
        "robot_force_limited": np.bool_,
        "numerical_failure": np.bool_,
        "action_boundary": np.bool_,
        "joint_state_codes": np.int8,
    }
    arrays = {
        name: np.asarray(values, dtype=dtype_map[name])
        for name, values in records.items()
    }
    arrays["sampling_weights"] = _sampling_weights(arrays["joint_state_codes"])
    episode_dtype_map = {
        "episode_ids": np.int32,
        "scenario_ids": np.int32,
        "group_ids": np.int16,
        "seeds": np.int64,
        "abilities": np.float32,
        "behavior_profile_codes": np.int8,
        "low_recruitment_fractions": np.float32,
        "initial_phases_rad": np.float32,
        "trajectory_periods_seconds": np.float32,
        "gaze_source_sequence_indices": np.int16,
        "gaze_source_start_indices": np.int32,
    }
    for name, values in episode_metadata.items():
        arrays[f"episode_{name}"] = np.asarray(values, dtype=episode_dtype_map[name])

    provenance_paths = [
        Path(__file__),
        Path(__file__).parents[1] / "v10_env" / "behavior.py",
        Path(__file__).parents[1] / "v10_env" / "patient.py",
        Path(__file__).parents[1] / "v10_env" / "env.py",
        Path(__file__).parents[1] / "v10_bridge" / "action_contract.py",
        Path(__file__).parents[1] / "v10_bridge" / "observation_contract.py",
        Path(__file__).parents[2]
        / "scripts"
        / "build_behavior_patient_replay_testbench_v10.py",
    ]
    if config_path is not None:
        provenance_paths.append(Path(config_path))
    manifest: dict[str, object] = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "split": split_name,
        "episode_seconds": config.episode_seconds,
        "outer_hz": config.outer_hz,
        "behavior_profile_names": list(BEHAVIOR_PROFILE_NAMES),
        "gaze_grade_names": list(GAZE_GRADES),
        "joint_state_names": list(JOINT_STATE_NAMES),
        "joint_state_sampling_quotas": list(DEFAULT_JOINT_STATE_QUOTAS),
        "sampling_quota_semantics": (
            "training coverage weights, not clinical prevalence"
        ),
        "allowed_gaze_trials": (
            sorted(allowed_gaze_trials) if allowed_gaze_trials is not None else None
        ),
        "source_hashes": {
            str(path): _sha256(path) for path in provenance_paths
        },
    }
    return ReplayTestbench(arrays=arrays, manifest=manifest)


def load_replay_testbench(path: str | Path) -> ReplayTestbench:
    source = Path(path)
    with np.load(source, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    manifest_path = source.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ReplayTestbench(arrays=arrays, manifest=manifest)
