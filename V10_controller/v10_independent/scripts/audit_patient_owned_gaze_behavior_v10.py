"""Audit the patient-owned measured-gaze behavior model without learning."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.behavior import BEHAVIOR_PROFILE_NAMES, BehaviorProfile  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_env.gaze_generator import GazeGenerator  # noqa: E402


ACTION_GRID = (-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.00)
TRAINING_GAZE_SOURCES = set(range(48))
RESPONSE_BOUNDARY_SECONDS = 4.0
SUSTAINED_ACTION_SECONDS = RESPONSE_BOUNDARY_SECONDS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _independent_profile(
    samples: np.ndarray,
    config: V10EnvConfig,
) -> tuple[str, list[float]]:
    window_samples = int(round(
        config.gaze.classification_window_seconds * config.gaze.update_hz
    ))
    relative = np.linalg.norm(samples, axis=1) / config.gaze.task_radius_units
    non_normal = np.zeros(len(relative), dtype=bool)
    for index in range(window_samples - 1, len(relative)):
        non_normal[index] = bool(
            np.median(relative[index - window_samples + 1 : index + 1])
            >= config.gaze.mild_loss_threshold_relative_error
        )
    event_lengths: list[int] = []
    index = 0
    while index < len(non_normal):
        if not non_normal[index]:
            index += 1
            continue
        end = index + 1
        while end < len(non_normal) and non_normal[end]:
            end += 1
        event_lengths.append(end - index)
        index = end
    durations = [length / config.gaze.update_hz for length in event_lengths]
    if not durations:
        profile = BehaviorProfile.STABLE_ATTENTIVE.value
    elif len(durations) >= 2:
        profile = BehaviorProfile.RECURRENT_LAPSE.value
    elif durations[0] <= RESPONSE_BOUNDARY_SECONDS:
        profile = BehaviorProfile.TRANSIENT_LAPSE.value
    else:
        profile = BehaviorProfile.SUSTAINED_LAPSE.value
    return profile, durations


def _asset_sequences(config: V10EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    asset = Path(config.gaze.temporal_sequence_asset)
    if not asset.is_absolute():
        asset = ROOT / asset
    with np.load(asset, allow_pickle=False) as payload:
        return (
            np.asarray(payload["error_xy_task"], dtype=np.float64),
            np.asarray(payload["offsets"], dtype=np.int64),
        )


def audit_measured_segments(config: V10EnvConfig) -> dict[str, Any]:
    errors, offsets = _asset_sequences(config)
    sample_count = int(round(
        config.gaze.minimum_contiguous_seconds * config.gaze.update_hz
    ))
    rows: list[dict[str, Any]] = []
    for profile_index, profile in enumerate(BEHAVIOR_PROFILE_NAMES):
        generator = GazeGenerator(np.random.default_rng(2026080500 + profile_index), config.gaze)
        emitted = [
            generator.reset(
                attention_level=1.0,
                behavior_profile=profile,
                allowed_source_indices=TRAINING_GAZE_SOURCES,
                response_window_seconds=RESPONSE_BOUNDARY_SECONDS,
            ).error_xy_task
        ]
        for sample_index in range(1, sample_count):
            emitted.append(
                generator.sample(
                    attention_level=1.0,
                    trial_progress=sample_index / sample_count,
                    dt_seconds=generator.update_period_seconds,
                ).error_xy_task
            )
        emitted_array = np.asarray(emitted, dtype=np.float64)
        source = generator.source_sequence_index
        start = generator.source_start_index
        expected = errors[
            offsets[source] + start : offsets[source] + start + sample_count
        ]
        independent_profile, durations = _independent_profile(emitted_array, config)
        rows.append(
            {
                "requested_profile": profile,
                "selected_profile": generator.segment_behavior_profile,
                "independently_reconstructed_profile": independent_profile,
                "source_sequence_index": source,
                "source_start_index": start,
                "sample_count": sample_count,
                "event_durations_seconds": durations,
                "samples_exactly_equal_asset": bool(
                    np.array_equal(emitted_array, expected)
                ),
            }
        )
    return {
        "rows": rows,
        "gates": {
            "all_four_profiles_extracted": {
                row["requested_profile"] for row in rows
            } == set(BEHAVIOR_PROFILE_NAMES),
            "selected_profiles_match_requests": all(
                row["selected_profile"] == row["requested_profile"]
                for row in rows
            ),
            "independent_classification_matches": all(
                row["independently_reconstructed_profile"]
                == row["requested_profile"]
                for row in rows
            ),
            "sample_values_and_order_unchanged": all(
                row["samples_exactly_equal_asset"] for row in rows
            ),
        },
    }


def _reset_options(profile: str, ability: float) -> dict[str, Any]:
    return {
        "ability": ability,
        "behavior_profile": profile,
        "low_participation_recruitment_fraction": 0.50,
        "initial_phase_rad": 0.0,
        "trajectory_period_seconds": 8.0,
        "initial_joint_offset_rad": np.asarray([0.01, -0.01]),
        "allowed_gaze_source_indices": TRAINING_GAZE_SOURCES,
    }


def _normalized_action(env: V10AssistEnv, residual: float) -> np.ndarray:
    return env.action_contract.residual_to_normalized([residual]).astype(np.float32)


def audit_closed_loop_alignment(config: V10EnvConfig) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_aligned = True
    all_finite = True
    robot_limit_count = 0
    onset_is_gradual = True
    recovery_is_gradual = True
    for profile_index, profile in enumerate(BEHAVIOR_PROFILE_NAMES):
        env = V10AssistEnv(config, seed=2026080520 + profile_index)
        _, info = env.reset(
            seed=2026080520 + profile_index,
            options=_reset_options(profile, 0.8),
        )
        action = _normalized_action(env, 0.0)
        event_count = 0
        recovery_count = 0
        maximum_loss = 0.0
        try:
            while True:
                _, reward, terminated, truncated, info = env.step(action)
                gaze_is_normal = info["gaze_attention_state"] == "normal"
                expected_participation = "high" if gaze_is_normal else "low"
                all_aligned &= info["participation_state"] == expected_participation
                activation = float(info["patient_participation_loss_activation"])
                maximum_loss = max(maximum_loss, activation)
                all_finite &= bool(np.isfinite(reward)) and not terminated
                robot_limit_count += int(bool(info["robot_force_limited"]))
                if info["gaze_deviation_event_onset"]:
                    event_count += 1
                    onset_is_gradual &= 0.0 < activation < 1.0
                if info["gaze_deviation_event_recovery"]:
                    recovery_count += 1
                    recovery_is_gradual &= 0.0 < activation < 1.0
                if terminated or truncated:
                    break
        finally:
            env.close()
        rows.append(
            {
                "profile": profile,
                "event_count": event_count,
                "recovery_count": recovery_count,
                "maximum_participation_loss_activation": maximum_loss,
                "final_participation_state": str(info["participation_state"]),
            }
        )
    by_profile = {row["profile"]: row for row in rows}
    return {
        "rows": rows,
        "robot_force_limit_count": robot_limit_count,
        "gates": {
            "gaze_and_participation_same_step": all_aligned,
            "event_onset_changes_recruitment_gradually": onset_is_gradual,
            "gaze_recovery_changes_recruitment_gradually": recovery_is_gradual,
            "stable_profile_has_no_event": (
                by_profile[BehaviorProfile.STABLE_ATTENTIVE.value]["event_count"] == 0
            ),
            "transient_profile_has_one_event": (
                by_profile[BehaviorProfile.TRANSIENT_LAPSE.value]["event_count"] == 1
            ),
            "sustained_profile_has_one_event": (
                by_profile[BehaviorProfile.SUSTAINED_LAPSE.value]["event_count"] == 1
            ),
            "recurrent_profile_has_multiple_events": (
                by_profile[BehaviorProfile.RECURRENT_LAPSE.value]["event_count"] >= 2
            ),
            "all_transitions_finite": all_finite,
            "no_robot_force_limit": robot_limit_count == 0,
        },
    }


def _mechanical_rollout(
    config: V10EnvConfig,
    *,
    ability: float,
    seed: int,
) -> dict[str, float]:
    env = V10AssistEnv(config, seed=seed)
    _, info = env.reset(
        seed=seed,
        options=_reset_options(BehaviorProfile.STABLE_ATTENTIVE.value, ability),
    )
    action = _normalized_action(env, 0.0)
    active_force: list[float] = []
    tracking: list[float] = []
    limited: list[float] = []
    try:
        while True:
            _, _, terminated, truncated, info = env.step(action)
            active_force.append(float(
                np.linalg.norm(info["patient_active_endpoint_force_n"])
            ))
            tracking.append(float(np.linalg.norm(
                info["target_position_m"] - info["endpoint_position_m"]
            )))
            limited.append(float(bool(info["patient_capacity_limited"])))
            if terminated or truncated:
                break
    finally:
        env.close()
    return {
        "mean_active_force_n": float(np.mean(active_force)),
        "mean_tracking_error_m": float(np.mean(tracking)),
        "capacity_limited_fraction": float(np.mean(limited)),
    }


def audit_ability_separation(config: V10EnvConfig) -> dict[str, Any]:
    low = _mechanical_rollout(config, ability=0.2, seed=2026080540)
    high = _mechanical_rollout(config, ability=0.8, seed=2026080540)
    return {
        "low_ability": low,
        "high_ability": high,
        "gates": {
            "high_ability_has_more_active_force": (
                high["mean_active_force_n"] > low["mean_active_force_n"]
            ),
            "low_ability_is_more_capacity_limited": (
                low["capacity_limited_fraction"]
                > high["capacity_limited_fraction"]
            ),
        },
    }


def _action_value_rollout(
    config: V10EnvConfig,
    *,
    profile: str,
    seed: int,
    residual: float,
) -> dict[str, Any]:
    env = V10AssistEnv(config, seed=seed)
    _, info = env.reset(seed=seed, options=_reset_options(profile, 0.8))
    baseline_action = _normalized_action(env, 0.0)
    candidate_action = _normalized_action(env, residual)
    event_seen = False
    action_started = False
    candidate_elapsed = 0.0
    rewards: list[float] = []
    tracking: list[float] = []
    robot_forces: list[float] = []
    patient_forces: list[float] = []
    robot_limit_count = 0
    numerical_failure = False
    try:
        while True:
            event_seen |= bool(info.get("gaze_deviation_event_onset", False))
            non_normal = info.get("gaze_attention_state", "normal") != "normal"
            if profile == BehaviorProfile.TRANSIENT_LAPSE.value:
                use_candidate = event_seen and non_normal
            else:
                use_candidate = bool(
                    event_seen
                    and non_normal
                    and float(info["gaze_event_elapsed_seconds"])
                    >= RESPONSE_BOUNDARY_SECONDS
                    and candidate_elapsed < SUSTAINED_ACTION_SECONDS
                )
            action = candidate_action if use_candidate else baseline_action
            _, reward, terminated, truncated, next_info = env.step(action)
            if use_candidate:
                action_started = True
                candidate_elapsed += config.outer_dt
                rewards.append(float(reward))
                tracking.append(float(np.linalg.norm(
                    next_info["target_position_m"]
                    - next_info["endpoint_position_m"]
                )))
                robot_forces.append(
                    float(np.linalg.norm(next_info["robot_command_force_n"]))
                )
                patient_forces.append(
                    float(np.linalg.norm(
                        next_info["patient_active_endpoint_force_n"]
                    ))
                )
            robot_limit_count += int(bool(next_info["robot_force_limited"]))
            numerical_failure |= bool(terminated)
            info = next_info
            if terminated or truncated:
                break
    finally:
        env.close()
    return {
        "residual": residual,
        "action_started": action_started,
        "candidate_duration_seconds": candidate_elapsed,
        "return_during_candidate": float(np.sum(rewards)) if rewards else float("nan"),
        "mean_tracking_error_m": float(np.mean(tracking)) if tracking else float("nan"),
        "mean_robot_force_n": float(np.mean(robot_forces)) if robot_forces else float("nan"),
        "mean_patient_active_force_n": (
            float(np.mean(patient_forces)) if patient_forces else float("nan")
        ),
        "robot_force_limit_count": robot_limit_count,
        "numerical_failure": numerical_failure,
    }


def audit_action_value_direction(config: V10EnvConfig) -> dict[str, Any]:
    profiles = (
        BehaviorProfile.TRANSIENT_LAPSE.value,
        BehaviorProfile.SUSTAINED_LAPSE.value,
    )
    seeds = (2026080560, 2026080561)
    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for profile in profiles:
        profile_rows = []
        for seed in seeds:
            branches = [
                _action_value_rollout(
                    config,
                    profile=profile,
                    seed=seed,
                    residual=residual,
                )
                for residual in ACTION_GRID
            ]
            returns = np.asarray(
                [branch["return_during_candidate"] for branch in branches],
                dtype=np.float64,
            )
            best_index = int(np.nanargmax(returns))
            row = {
                "profile": profile,
                "seed": seed,
                "best_residual": ACTION_GRID[best_index],
                "lower_minus_higher_assistance_return": float(
                    returns[ACTION_GRID.index(-0.60)]
                    - returns[ACTION_GRID.index(0.50)]
                ),
                "branches": branches,
            }
            rows.append(row)
            profile_rows.append(row)
        summaries[profile] = {
            "mean_best_residual": float(np.mean([
                row["best_residual"] for row in profile_rows
            ])),
            "mean_lower_minus_higher_assistance_return": float(np.mean([
                row["lower_minus_higher_assistance_return"]
                for row in profile_rows
            ])),
        }
    transient = summaries[BehaviorProfile.TRANSIENT_LAPSE.value]
    sustained = summaries[BehaviorProfile.SUSTAINED_LAPSE.value]
    branches = [branch for row in rows for branch in row["branches"]]
    return {
        "rows": rows,
        "summary": summaries,
        "gates": {
            "all_candidate_windows_present": all(
                branch["action_started"]
                and branch["candidate_duration_seconds"] > 0.0
                and np.isfinite(branch["return_during_candidate"])
                for branch in branches
            ),
            "transient_prefers_lower_assistance": (
                transient["mean_lower_minus_higher_assistance_return"] > 0.0
            ),
            "sustained_prefers_higher_assistance": (
                sustained["mean_lower_minus_higher_assistance_return"] < 0.0
            ),
            "best_action_increases_with_event_persistence": (
                transient["mean_best_residual"] < sustained["mean_best_residual"]
            ),
            "no_numerical_failure": not any(
                branch["numerical_failure"] for branch in branches
            ),
            "no_robot_force_limit": not any(
                branch["robot_force_limit_count"] for branch in branches
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_PATIENT_OWNED_GAZE_BEHAVIOR_AUDIT.json",
    )
    args = parser.parse_args()
    config = V10EnvConfig.from_yaml(args.config)
    measured_segments = audit_measured_segments(config)
    closed_loop_alignment = audit_closed_loop_alignment(config)
    ability_separation = audit_ability_separation(config)
    action_value_direction = audit_action_value_direction(config)
    all_gates = {
        **{
            f"measured_segments.{key}": value
            for key, value in measured_segments["gates"].items()
        },
        **{
            f"closed_loop_alignment.{key}": value
            for key, value in closed_loop_alignment["gates"].items()
        },
        **{
            f"ability_separation.{key}": value
            for key, value in ability_separation["gates"].items()
        },
        **{
            f"action_value_direction.{key}": value
            for key, value in action_value_direction["gates"].items()
        },
    }
    source_paths = (
        args.config,
        ROOT / "src" / "v10_env" / "behavior.py",
        ROOT / "src" / "v10_env" / "gaze_generator.py",
        ROOT / "src" / "v10_env" / "patient.py",
        ROOT / "src" / "v10_env" / "env.py",
        Path(__file__),
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "patient-owned measured-gaze behavior, no learning",
        "learner_training_steps": 0,
        "optimizer_steps": 0,
        "measured_segments": measured_segments,
        "closed_loop_alignment": closed_loop_alignment,
        "ability_separation": ability_separation,
        "action_value_direction": action_value_direction,
        "gates": all_gates,
        "all_gates_passed": bool(all(all_gates.values())),
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_json_value(report), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "all_gates_passed": report["all_gates_passed"],
        "gates": report["gates"],
        "action_value_summary": action_value_direction["summary"],
    }, indent=2, ensure_ascii=True))
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
