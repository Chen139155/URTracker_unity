"""Frozen four-block response targets for finite-horizon Critic fitting."""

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


STABLE_WINDOW_CRITIC_PROFILE = "four_block_same_action_return_2p0s_v1"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class StableWindowCriticDataset:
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
            "collection_stratum_codes", "action_run_ids",
        }
        missing = required - set(self.arrays)
        if missing:
            raise ValueError(f"stable-window dataset is missing: {sorted(missing)}")
        if any(self.arrays[name].shape[0] != self.size for name in required):
            raise ValueError("stable-window fields do not share one sample axis")
        if self.arrays["observations"].shape[1] != 14:
            raise ValueError("stable-window observation dimension must be 14")
        if self.arrays["actions"].shape[1] != 1:
            raise ValueError("stable-window action dimension must be one")
        if any(
            not np.all(np.isfinite(values))
            for values in self.arrays.values()
            if np.issubdtype(values.dtype, np.number)
        ):
            raise ValueError("stable-window dataset contains non-finite values")
        weights = self.arrays["sample_weights"].astype(np.float64)
        if np.any(weights <= 0.0) or not np.isclose(np.sum(weights), 1.0):
            raise ValueError("stable-window weights must be positive and sum to one")
        strata = self.arrays["collection_stratum_codes"].astype(np.int64)
        stratum_weights = {
            int(code): float(np.sum(weights[strata == code]))
            for code in np.unique(strata)
        }
        if set(stratum_weights) != {0, 1} or any(
            not np.isclose(value, 0.5) for value in stratum_weights.values()
        ):
            raise ValueError("exploration and reference strata must each weigh 0.5")
        return {
            "sample_count": self.size,
            "episode_count": int(len(np.unique(self.arrays["episode_ids"]))),
            "root_seed_count": int(len(np.unique(self.arrays["root_seeds"]))),
            "stratum_weights": stratum_weights,
            "target_minimum": float(np.min(self.arrays["targets"])),
            "target_maximum": float(np.max(self.arrays["targets"])),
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


def _run_balanced_stratum_weights(
    strata: np.ndarray,
    episode_ids: np.ndarray,
    action_run_ids: np.ndarray,
) -> np.ndarray:
    strata = np.asarray(strata, dtype=np.int64)
    run_keys = (
        np.asarray(episode_ids, dtype=np.int64) * 1_000
        + np.asarray(action_run_ids, dtype=np.int64)
    )
    weights = np.zeros(len(strata), dtype=np.float64)
    for stratum in (0, 1):
        selected = strata == stratum
        unique_runs = np.unique(run_keys[selected])
        if len(unique_runs) == 0:
            raise ValueError(f"stratum {stratum} has no eligible action run")
        run_total = 0.5 / len(unique_runs)
        for run in unique_runs:
            mask = selected & (run_keys == run)
            weights[mask] = run_total / np.sum(mask)
    weights /= np.sum(weights)
    return weights


def build_stable_window_critic_dataset(
    replay_arrays: dict[str, np.ndarray],
    *,
    config: V10EnvConfig,
    split: str,
    source_path: str | Path,
) -> StableWindowCriticDataset:
    decision_seconds = float(
        config.outer_dt
        * np.mean(replay_arrays["block_outer_step_count"].astype(np.float64))
    )
    window_blocks = int(np.ceil(
        config.visual_motor.graded_response_half_time_seconds / decision_seconds
    ))
    if window_blocks != 4:
        raise ValueError("registered stable Critic target must use four blocks")
    macro_gamma = float(np.mean(
        replay_arrays["block_discount_to_next_state"].astype(np.float64)
    ))
    discounts = macro_gamma ** np.arange(window_blocks, dtype=np.float64)
    episode_ids = replay_arrays["episode_ids"].astype(np.int64)
    commands = replay_arrays["commanded_actions"][:, 0].astype(np.float64)
    rewards = replay_arrays["rewards"].astype(np.float64)
    starts: list[int] = []
    targets: list[float] = []
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        for offset in range(len(indices) - window_blocks + 1):
            window = indices[offset : offset + window_blocks]
            if not np.allclose(
                commands[window], commands[window[0]], rtol=0.0, atol=1e-6
            ):
                continue
            starts.append(int(window[0]))
            targets.append(float(np.sum(discounts * rewards[window])))
    source_indices = np.asarray(starts, dtype=np.int64)
    sample_episode_ids = episode_ids[source_indices]
    episode_phases = replay_arrays["episode_initial_phases_rad"]
    arrays = {
        "observations": replay_arrays["observations"][source_indices].astype(np.float32),
        "actions": replay_arrays["commanded_actions"][source_indices].astype(np.float32),
        "targets": np.asarray(targets, dtype=np.float32),
        "source_transition_indices": source_indices,
        "episode_ids": sample_episode_ids.astype(np.int32),
        "step_indices": replay_arrays["step_indices"][source_indices].astype(np.int16),
        "root_seeds": replay_arrays["seeds"][source_indices].astype(np.int64),
        "group_ids": replay_arrays["group_ids"][source_indices].astype(np.int16),
        "initial_phases_rad": episode_phases[sample_episode_ids].astype(np.float32),
        "abilities": replay_arrays["abilities"][source_indices].astype(np.float32),
        "participation_low": replay_arrays["participation_low"][source_indices].astype(np.bool_),
        "gaze_grade_codes": replay_arrays["gaze_grade_codes"][source_indices].astype(np.int8),
        "joint_state_codes": replay_arrays["joint_state_codes"][source_indices].astype(np.int8),
        "collection_stratum_codes": replay_arrays["collection_stratum_codes"][source_indices].astype(np.int8),
        "action_run_ids": replay_arrays["action_run_ids"][source_indices].astype(np.int16),
    }
    arrays["sample_weights"] = _run_balanced_stratum_weights(
        arrays["collection_stratum_codes"],
        arrays["episode_ids"],
        arrays["action_run_ids"],
    )
    source = Path(source_path)
    manifest = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_data_profile": STABLE_WINDOW_CRITIC_PROFILE,
        "split": split,
        "target_window_blocks": window_blocks,
        "target_window_seconds": window_blocks * decision_seconds,
        "macro_discount_gamma": macro_gamma,
        "weighting": (
            "0.5 per stratum; equal total per action run within stratum; "
            "overlapping windows divide their run weight"
        ),
        "source_replay_path": str(source.resolve()),
        "source_replay_sha256": sha256(source),
    }
    return StableWindowCriticDataset(arrays=arrays, manifest=manifest)


def load_stable_window_critic_dataset(
    path: str | Path,
) -> StableWindowCriticDataset:
    source = Path(path)
    with np.load(source, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    manifest = json.loads(
        source.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    dataset = StableWindowCriticDataset(arrays=arrays, manifest=manifest)
    dataset.validate()
    return dataset
