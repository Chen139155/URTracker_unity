"""Stable-window Critic data from matched cyclic complete sessions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig


MATCHED_CYCLIC_CRITIC_PROFILE = "matched_cyclic_four_block_return_2p0s_v1"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class MatchedCyclicCriticDataset:
    arrays: dict[str, np.ndarray]
    manifest: dict[str, Any]

    @property
    def size(self) -> int:
        return int(len(self.arrays["targets"]))

    def validate(self) -> dict[str, Any]:
        required = {
            "observations", "actions", "targets", "sample_weights",
            "source_transition_indices", "episode_ids", "step_indices",
            "root_seeds", "group_ids", "initial_phases_rad", "abilities",
            "participation_low", "gaze_grade_codes", "joint_state_codes",
            "action_run_ids", "base_scenario_ids", "schedule_rotations",
        }
        missing = required - set(self.arrays)
        if missing:
            raise ValueError(f"matched Critic dataset is missing: {sorted(missing)}")
        if any(self.arrays[name].shape[0] != self.size for name in required):
            raise ValueError("matched Critic fields do not share one sample axis")
        if self.arrays["observations"].shape[1] != 14:
            raise ValueError("matched Critic observation dimension must be 14")
        if self.arrays["actions"].shape[1] != 1:
            raise ValueError("matched Critic action dimension must be one")
        if any(
            not np.all(np.isfinite(values))
            for values in self.arrays.values()
            if np.issubdtype(values.dtype, np.number)
        ):
            raise ValueError("matched Critic dataset contains non-finite values")
        weights = self.arrays["sample_weights"].astype(np.float64)
        if np.any(weights <= 0.0) or not np.isclose(np.sum(weights), 1.0):
            raise ValueError("matched Critic weights must be positive and sum to one")

        bases = self.arrays["base_scenario_ids"].astype(np.int64)
        rotations = self.arrays["schedule_rotations"].astype(np.int64)
        base_weights = {
            int(base): float(np.sum(weights[bases == base]))
            for base in np.unique(bases)
        }
        expected_base_weight = 1.0 / len(base_weights)
        if any(
            not np.isclose(value, expected_base_weight)
            for value in base_weights.values()
        ):
            raise ValueError("base scenarios do not have equal total weight")
        rotation_failures = 0
        for base in np.unique(bases):
            selected = bases == base
            present = np.unique(rotations[selected])
            if not np.array_equal(present, np.arange(7)):
                rotation_failures += 1
                continue
            expected_rotation_weight = expected_base_weight / 7.0
            if any(
                not np.isclose(
                    np.sum(weights[selected & (rotations == rotation)]),
                    expected_rotation_weight,
                )
                for rotation in range(7)
            ):
                rotation_failures += 1
        if rotation_failures:
            raise ValueError("matched rotations are missing or unequally weighted")
        return {
            "sample_count": self.size,
            "episode_count": int(len(np.unique(self.arrays["episode_ids"]))),
            "base_scenario_count": int(len(base_weights)),
            "root_seed_count": int(len(np.unique(self.arrays["root_seeds"]))),
            "target_minimum": float(np.min(self.arrays["targets"])),
            "target_maximum": float(np.max(self.arrays["targets"])),
            "base_scenario_weight": expected_base_weight,
            "rotation_weight_within_base": 1.0 / 7.0,
        }

    def save(self, path: str | Path) -> dict[str, str]:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **self.arrays)
        payload = dict(self.manifest)
        payload["dataset_path"] = str(destination.resolve())
        payload["dataset_sha256"] = sha256(destination)
        payload["validation"] = self.validate()
        manifest_path = destination.with_suffix(".manifest.json")
        manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        return {
            "dataset": str(destination.resolve()),
            "dataset_sha256": payload["dataset_sha256"],
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256(manifest_path),
        }


def _matched_weights(arrays: dict[str, np.ndarray]) -> np.ndarray:
    bases = arrays["base_scenario_ids"].astype(np.int64)
    rotations = arrays["schedule_rotations"].astype(np.int64)
    episodes = arrays["episode_ids"].astype(np.int64)
    runs = arrays["action_run_ids"].astype(np.int64)
    weights = np.zeros(len(bases), dtype=np.float64)
    unique_bases = np.unique(bases)
    base_total = 1.0 / len(unique_bases)
    for base in unique_bases:
        base_mask = bases == base
        present_rotations = np.unique(rotations[base_mask])
        if not np.array_equal(present_rotations, np.arange(7)):
            raise ValueError(f"base scenario {base} lacks all seven rotations")
        for rotation in present_rotations:
            rotation_mask = base_mask & (rotations == rotation)
            run_keys = np.stack(
                (episodes[rotation_mask], runs[rotation_mask]), axis=1
            )
            unique_runs, inverse = np.unique(run_keys, axis=0, return_inverse=True)
            if len(unique_runs) == 0:
                raise ValueError("matched rotation has no eligible action run")
            positions = np.flatnonzero(rotation_mask)
            run_total = base_total / 7.0 / len(unique_runs)
            for run_index in range(len(unique_runs)):
                local = positions[inverse == run_index]
                weights[local] = run_total / len(local)
    weights /= np.sum(weights)
    return weights


def build_matched_cyclic_critic_dataset(
    replay_arrays: dict[str, np.ndarray],
    *,
    config: V10EnvConfig,
    source_path: str | Path,
) -> MatchedCyclicCriticDataset:
    decision_seconds = float(
        config.outer_dt
        * np.mean(replay_arrays["block_outer_step_count"].astype(np.float64))
    )
    window_blocks = int(np.ceil(
        config.visual_motor.graded_response_half_time_seconds / decision_seconds
    ))
    if window_blocks != 4:
        raise ValueError("registered matched Critic target must use four blocks")
    macro_gamma = float(np.mean(
        replay_arrays["block_discount_to_next_state"].astype(np.float64)
    ))
    discounts = macro_gamma ** np.arange(window_blocks, dtype=np.float64)
    episode_ids = replay_arrays["episode_ids"].astype(np.int64)
    commands = replay_arrays["commanded_actions"][:, 0].astype(np.float64)
    run_ids = replay_arrays["action_run_ids"].astype(np.int64)
    rewards = replay_arrays["rewards"].astype(np.float64)
    starts: list[int] = []
    targets: list[float] = []
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        for offset in range(len(indices) - window_blocks + 1):
            window = indices[offset : offset + window_blocks]
            if not (
                np.allclose(
                    commands[window], commands[window[0]], rtol=0.0, atol=1e-6
                )
                and np.all(run_ids[window] == run_ids[window[0]])
            ):
                continue
            starts.append(int(window[0]))
            targets.append(float(np.sum(discounts * rewards[window])))
    source_indices = np.asarray(starts, dtype=np.int64)
    sample_episode_ids = episode_ids[source_indices]
    arrays = {
        "observations": replay_arrays["observations"][source_indices].astype(np.float32),
        "actions": replay_arrays["commanded_actions"][source_indices].astype(np.float32),
        "targets": np.asarray(targets, dtype=np.float32),
        "source_transition_indices": source_indices,
        "episode_ids": sample_episode_ids.astype(np.int32),
        "step_indices": replay_arrays["step_indices"][source_indices].astype(np.int16),
        "root_seeds": replay_arrays["seeds"][source_indices].astype(np.int64),
        "group_ids": replay_arrays["group_ids"][source_indices].astype(np.int16),
        "initial_phases_rad": replay_arrays["episode_initial_phases_rad"][sample_episode_ids].astype(np.float32),
        "abilities": replay_arrays["abilities"][source_indices].astype(np.float32),
        "participation_low": replay_arrays["participation_low"][source_indices].astype(np.bool_),
        "gaze_grade_codes": replay_arrays["gaze_grade_codes"][source_indices].astype(np.int8),
        "joint_state_codes": replay_arrays["joint_state_codes"][source_indices].astype(np.int8),
        "action_run_ids": run_ids[source_indices].astype(np.int16),
        "base_scenario_ids": replay_arrays["base_scenario_ids"][source_indices].astype(np.int32),
        "schedule_rotations": replay_arrays["action_schedule_rotations"][source_indices].astype(np.int8),
    }
    arrays["sample_weights"] = _matched_weights(arrays)
    source = Path(source_path)
    manifest = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_data_profile": MATCHED_CYCLIC_CRITIC_PROFILE,
        "split": "train",
        "target_window_blocks": window_blocks,
        "target_window_seconds": window_blocks * decision_seconds,
        "macro_discount_gamma": macro_gamma,
        "weighting": (
            "equal total per base scenario; equal 1/7 per rotation within base; "
            "equal total per eligible action run within rotation; overlapping "
            "windows divide their run weight"
        ),
        "source_replay_path": str(source.resolve()),
        "source_replay_sha256": sha256(source),
    }
    return MatchedCyclicCriticDataset(arrays=arrays, manifest=manifest)


def load_matched_cyclic_critic_dataset(
    path: str | Path,
) -> MatchedCyclicCriticDataset:
    source = Path(path)
    with np.load(source, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    manifest = json.loads(
        source.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    dataset = MatchedCyclicCriticDataset(arrays=arrays, manifest=manifest)
    dataset.validate()
    return dataset
