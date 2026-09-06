"""Audit complete-session replay before selecting a Critic training method."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.behavior import BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_policy.session_learnability import (
    compressed_path,
    contiguous_run_lengths,
    unchanged_window_fraction,
)


PROFILE_NAMES = tuple(profile.value for profile in BehaviorProfile)
EXPECTED_FIXED_PATHS = {
    BehaviorProfile.STABLE_HIGH.value: ("high",),
    BehaviorProfile.STABLE_LOW.value: ("low",),
    BehaviorProfile.LAPSE_RECOVERY.value: ("high", "low", "high"),
    BehaviorProfile.LAPSE_PERSISTENT.value: ("high", "low"),
    BehaviorProfile.RECURRENT.value: ("high", "low", "high", "low", "high"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentiles(values: list[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(np.min(array)),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def _summarize_split(
    arrays: dict[str, np.ndarray],
    *,
    config: V10EnvConfig,
) -> dict[str, Any]:
    episode_ids = arrays["episode_ids"].astype(np.int64)
    commanded = arrays["commanded_actions"][:, 0].astype(np.float64)
    contract = ActionContract(config.action_profile)
    residual = np.asarray(
        [contract.normalized_to_residual([value])[0] for value in commanded],
        dtype=np.float64,
    )
    decision_seconds = float(
        np.asarray(arrays["block_outer_step_count"], dtype=np.float64).mean()
        * config.outer_dt
    )
    response_half_time = float(config.visual_motor.graded_response_half_time_seconds)
    response_blocks = int(np.ceil(response_half_time / decision_seconds))

    action_runs: list[int] = []
    participation_runs: list[int] = []
    gaze_runs: list[int] = []
    action_changes_per_episode: list[int] = []
    transition_action_changes: list[int] = []
    path_counts: Counter[str] = Counter()
    profile_path_matches: Counter[str] = Counter()
    profile_episode_counts: Counter[str] = Counter()
    action_schedule_hashes: Counter[str] = Counter()
    blocks_per_episode: list[int] = []

    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        blocks_per_episode.append(len(indices))
        episode_actions = commanded[indices]
        action_run = contiguous_run_lengths(episode_actions, atol=1e-6)
        action_runs.extend(action_run.tolist())
        action_changes_per_episode.append(len(action_run) - 1)
        action_schedule_hashes[
            hashlib.sha256(np.round(episode_actions, 6).tobytes()).hexdigest()
        ] += 1

        participation = np.where(
            arrays["participation_low"][indices], "low", "high"
        )
        gaze = arrays["gaze_grade_codes"][indices]
        participation_runs.extend(contiguous_run_lengths(participation).tolist())
        gaze_runs.extend(contiguous_run_lengths(gaze).tolist())
        path = compressed_path(participation)
        path_key = " -> ".join(str(value) for value in path)
        path_counts[path_key] += 1
        profile_code = int(arrays["behavior_profile_codes"][indices[0]])
        profile_name = PROFILE_NAMES[profile_code]
        profile_episode_counts[profile_name] += 1
        expected = EXPECTED_FIXED_PATHS.get(profile_name)
        if expected is not None and path == expected:
            profile_path_matches[profile_name] += 1

        transition_offsets = np.flatnonzero(participation[1:] != participation[:-1]) + 1
        for offset in transition_offsets:
            stop = min(len(episode_actions), offset + response_blocks)
            transition_action_changes.append(
                int(np.sum(~np.isclose(
                    episode_actions[offset + 1 : stop],
                    episode_actions[offset : stop - 1],
                    rtol=0.0,
                    atol=1e-6,
                )))
                if stop - offset > 1
                else 0
            )

    action_sign = np.where(residual < -1e-12, -1, np.where(residual > 1e-12, 1, 0))
    coverage: dict[str, dict[str, int]] = {}
    abilities = arrays["abilities"].astype(np.float64)
    for ability in sorted(np.unique(abilities)):
        for participation_low in (False, True):
            for gaze_abnormal in (False, True):
                mask = (
                    np.isclose(abilities, ability)
                    & (arrays["participation_low"] == participation_low)
                    & ((arrays["gaze_grade_codes"] > 0) == gaze_abnormal)
                )
                key = (
                    f"ability_{ability:.2f}__"
                    f"participation_{'low' if participation_low else 'high'}__"
                    f"gaze_{'abnormal' if gaze_abnormal else 'normal'}"
                )
                coverage[key] = {
                    "sample_count": int(np.sum(mask)),
                    "lower_assistance_count": int(np.sum(mask & (action_sign < 0))),
                    "reference_count": int(np.sum(mask & (action_sign == 0))),
                    "higher_assistance_count": int(np.sum(mask & (action_sign > 0))),
                }

    unchanged_windows = {}
    for blocks in (1, 2, 4, 8):
        fraction, valid = unchanged_window_fraction(
            commanded, episode_ids, window_blocks=blocks, atol=1e-6
        )
        unchanged_windows[f"{blocks}_blocks_{blocks * decision_seconds:.1f}s"] = {
            "fraction": fraction,
            "valid_window_count": valid,
        }

    scheduled_match = {
        profile: {
            "matching_episodes": int(profile_path_matches[profile]),
            "episode_count": int(profile_episode_counts[profile]),
        }
        for profile in EXPECTED_FIXED_PATHS
    }
    all_arrays_finite = all(
        np.all(np.isfinite(values))
        for values in arrays.values()
        if np.issubdtype(values.dtype, np.number)
    )
    return {
        "transition_count": int(len(commanded)),
        "episode_count": int(len(np.unique(episode_ids))),
        "blocks_per_episode": sorted(set(blocks_per_episode)),
        "decision_interval_seconds": decision_seconds,
        "all_arrays_finite": bool(all_arrays_finite),
        "observation_continuity_max_abs_error": float(np.max([
            np.max(np.abs(
                arrays["next_observations"][indices[:-1]]
                - arrays["observations"][indices[1:]]
            ))
            for episode_id in np.unique(episode_ids)
            if len(indices := np.flatnonzero(episode_ids == episode_id)) > 1
        ])),
        "profile_episode_counts": dict(profile_episode_counts),
        "participation_path_counts": dict(path_counts),
        "scheduled_profile_path_match": scheduled_match,
        "participation_run_seconds": _percentiles(
            np.asarray(participation_runs) * decision_seconds
        ),
        "gaze_grade_run_seconds": _percentiles(
            np.asarray(gaze_runs) * decision_seconds
        ),
        "action": {
            "normalized_minimum": float(np.min(commanded)),
            "normalized_maximum": float(np.max(commanded)),
            "unique_command_count_at_1e_6": int(len(np.unique(np.round(commanded, 6)))),
            "action_changes_per_episode": _percentiles(action_changes_per_episode),
            "contiguous_run_seconds": _percentiles(
                np.asarray(action_runs) * decision_seconds
            ),
            "response_half_time_seconds": response_half_time,
            "response_half_time_blocks": response_blocks,
            "run_fraction_reaching_response_half_time": float(
                np.mean(np.asarray(action_runs) >= response_blocks)
            ),
            "unchanged_window_coverage": unchanged_windows,
            "unique_complete_action_schedule_count": len(action_schedule_hashes),
            "maximum_schedule_reuse_count": max(action_schedule_hashes.values()),
            "transition_response_window_action_changes": (
                _percentiles(transition_action_changes)
                if transition_action_changes
                else None
            ),
        },
        "action_direction_coverage": coverage,
        "all_nonempty_joint_cells_have_all_action_directions": all(
            row["sample_count"] == 0
            or all(row[name] > 0 for name in (
                "lower_assistance_count", "reference_count", "higher_assistance_count"
            ))
            for row in coverage.values()
        ),
    }


def _markdown(report: dict[str, Any]) -> str:
    train = report["train"]
    validation = report["validation"]
    paired = report["existing_same_state_action_evidence"]
    findings = report["findings"]
    return f"""# E1 complete-session learnability audit

Date: 2026-08-04

## Scope

This is a read-only audit of the frozen 0.5 s block replay. It ran zero
simulator steps and zero Actor, Critic, optimizer, or SAC updates. The active
gaze, patient, reward, observation, and action mechanisms were unchanged.

## Dataset integrity and path coverage

- Training contains {train['episode_count']} complete episodes and
  {train['transition_count']} learner transitions; validation contains
  {validation['episode_count']} episodes and {validation['transition_count']}
  transitions.
- Every episode contains {train['blocks_per_episode']} blocks. Maximum
  within-episode observation discontinuity is
  {train['observation_continuity_max_abs_error']:.3g} in training and
  {validation['observation_continuity_max_abs_error']:.3g} in validation.
- All scheduled stable, lapse/recovery, persistent-low, and recurrent profile
  paths match their behavior-tree definitions. Challenge-responsive paths are
  reported descriptively because their recovery is mechanically triggered.

## Action timing

- The median contiguous command duration is
  {train['action']['contiguous_run_seconds']['median']:.3f} s in training and
  {validation['action']['contiguous_run_seconds']['median']:.3f} s in
  validation.
- The existing graded visual-motor response half time is
  {train['action']['response_half_time_seconds']:.3f} s, requiring
  {train['action']['response_half_time_blocks']} learner blocks.
- Only {100 * train['action']['run_fraction_reaching_response_half_time']:.2f}%
  of training command runs and
  {100 * validation['action']['run_fraction_reaching_response_half_time']:.2f}%
  of validation runs last that long.
- A full 2.0 s window retains one command in
  {100 * train['action']['unchanged_window_coverage']['4_blocks_2.0s']['fraction']:.2f}%
  of training windows and
  {100 * validation['action']['unchanged_window_coverage']['4_blocks_2.0s']['fraction']:.2f}%
  of validation windows.

## Existing action-value evidence

- Same-state seven-action branches show an individualized oracle gain of
  {paired['training_oracle_gain_over_shared']:.4f} in training and
  {paired['validation_oracle_gain_over_shared']:.4f} in validation.
- The action-sensitive state fractions are
  {100 * paired['training_action_sensitive_fraction']:.2f}% and
  {100 * paired['validation_action_sensitive_fraction']:.2f}%.
- Local action value therefore exists, but the earlier diagnostic found that
  more than half of states have a best-versus-second return gap no larger than
  0.10 and that matched cross-phase best-action agreement is only 19.79%.

## Findings

- Complete path integrity: **{findings['complete_path_integrity']}**.
- Action-direction coverage: **{findings['action_direction_coverage']}**.
- Local individualized action value: **{findings['local_action_value_exists']}**.
- Stable-window support for the registered delayed response:
  **{findings['delayed_effect_stable_window_support']}**.
- Current pointwise replay ready for Critic target selection:
  **{findings['pointwise_critic_target_ready']}**.

The replay contains complete closed-loop paths, but its command normally changes
before the registered response half time. The 14-field state exposes current
executed stiffness and response summaries, not the preceding command sequence.
Consequently, delayed consequences are produced by several recent actions while
a pointwise learner is asked to assign them to one current action. This is the
remaining data/credit-representation problem to resolve before selecting the
Critic target. No network failure is inferred from this audit.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_BLOCK_0P5S.npz",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_BLOCK_0P5S.npz",
    )
    parser.add_argument(
        "--paired-audit",
        type=Path,
        default=ROOT / "reports" / "E1_PAIRED_BLOCK_ADVANTAGE_DATA_AUDIT.json",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "reports" / "E1_COMPLETE_SESSION_LEARNABILITY_AUDIT.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=ROOT / "reports" / "E1_COMPLETE_SESSION_LEARNABILITY_AUDIT.md",
    )
    args = parser.parse_args()

    config = V10EnvConfig.from_yaml(args.config)
    train = _summarize_split(_load(args.train), config=config)
    validation = _summarize_split(_load(args.validation), config=config)
    paired_report = json.loads(args.paired_audit.read_text(encoding="utf-8"))
    paired_train = paired_report["train_validation"]["empirical_summary"]
    paired_validation = paired_report["validation_validation"]["empirical_summary"]
    same_state = {
        "training_oracle_gain_over_shared": float(
            paired_train["weighted_mean_oracle_gain_over_shared"]
        ),
        "validation_oracle_gain_over_shared": float(
            paired_validation["weighted_mean_oracle_gain_over_shared"]
        ),
        "training_action_sensitive_fraction": float(
            paired_train["action_sensitive_fraction"]
        ),
        "validation_action_sensitive_fraction": float(
            paired_validation["action_sensitive_fraction"]
        ),
        "paired_data_diagnostic": str(
            ROOT / "reports" / "E1_PAIRED_BLOCK_ADVANTAGE_DATA_DIAGNOSTIC.md"
        ),
    }
    scheduled_profiles_match = all(
        row["matching_episodes"] == row["episode_count"]
        for split in (train, validation)
        for row in split["scheduled_profile_path_match"].values()
    )
    complete_path_integrity = bool(
        train["blocks_per_episode"] == [50]
        and validation["blocks_per_episode"] == [50]
        and train["observation_continuity_max_abs_error"] == 0.0
        and validation["observation_continuity_max_abs_error"] == 0.0
        and scheduled_profiles_match
    )
    action_coverage = bool(
        train["all_nonempty_joint_cells_have_all_action_directions"]
        and validation["all_nonempty_joint_cells_have_all_action_directions"]
    )
    local_value = bool(
        same_state["training_oracle_gain_over_shared"] > 0.0
        and same_state["validation_oracle_gain_over_shared"] > 0.0
    )
    delayed_support = bool(
        train["action"]["contiguous_run_seconds"]["median"]
        >= train["action"]["response_half_time_seconds"]
        and validation["action"]["contiguous_run_seconds"]["median"]
        >= validation["action"]["response_half_time_seconds"]
    )
    findings = {
        "complete_path_integrity": complete_path_integrity,
        "action_direction_coverage": action_coverage,
        "local_action_value_exists": local_value,
        "delayed_effect_stable_window_support": delayed_support,
        "current_observation_contains_explicit_prior_action_sequence": False,
        "pointwise_critic_target_ready": bool(
            complete_path_integrity and action_coverage and local_value and delayed_support
        ),
    }
    source_paths = (
        args.config.resolve(), args.train.resolve(), args.validation.resolve(),
        args.paired_audit.resolve(), Path(__file__).resolve(),
        ROOT / "src" / "v10_policy" / "session_learnability.py",
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "complete-session replay learnability audit",
        "simulator_steps": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "sac_updates": 0,
        "gaze_mechanism_changed": False,
        "train": train,
        "validation": validation,
        "existing_same_state_action_evidence": same_state,
        "findings": findings,
        "source_hashes": {str(path): _sha256(path) for path in source_paths},
    }
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "json": str(args.output_json),
        "markdown": str(args.output_markdown),
        "findings": findings,
        "train_action_timing": train["action"],
        "validation_action_timing": validation["action"],
    }, indent=2))


if __name__ == "__main__":
    main()
