"""Run the small, no-learning audit for the action-conditioned patient candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.action_conditioned_patient import (
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _action_for(
    *,
    branch: PatientResponseBranch,
    event_seen: bool,
    event_time: float | None,
    time_seconds: float,
    challenge_enabled: bool,
) -> np.ndarray:
    if (
        branch is PatientResponseBranch.STABLE
        or not challenge_enabled
        or not event_seen
        or event_time is None
    ):
        return np.ones(1, dtype=np.float32)
    # The existing 4 s patient-response window defines the short withdrawal
    # interval used only by this paired audit.
    if time_seconds <= event_time + 4.0:
        return -np.ones(1, dtype=np.float32)
    return np.ones(1, dtype=np.float32)


def _run_episode(
    config: V10EnvConfig,
    *,
    branch: PatientResponseBranch,
    seed: int,
    phase_rad: float,
    ability: float,
    challenge_enabled: bool,
) -> dict[str, Any]:
    env = ActionConditionedPatientEnv(
        config,
        response_branch=branch,
        ability=ability,
        low_participation_recruitment_fraction=0.50,
        seed=seed,
    )
    _, reset_info = env.reset(
        seed=seed,
        options={
            "trajectory_period_seconds": 8.0,
            "initial_phase_rad": phase_rad,
            "initial_joint_offset_rad": [0.01, -0.01],
        },
    )
    rows: list[dict[str, Any]] = []
    state_alignment_violations = 0
    event_seen = False
    event_time: float | None = None
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = _action_for(
            branch=branch,
            event_seen=event_seen,
            event_time=event_time,
            time_seconds=env.time_seconds,
            challenge_enabled=challenge_enabled,
        )
        _, _, terminated, truncated, info = env.step(action)
        if info["gaze_deviation_event_onset"] and not event_seen:
            event_seen = True
            event_time = float(info["time_seconds"])
        gaze_low = info["gaze_attention_state"] != "normal"
        participation_low = info["participation_state"] == "low"
        if gaze_low != participation_low:
            state_alignment_violations += 1
        rows.append(
            {
                "time_seconds": info["time_seconds"],
                "gaze_attention_state": info["gaze_attention_state"],
                "gaze_deviation_event_onset": info[
                    "gaze_deviation_event_onset"
                ],
                "tracking_error_m": float(
                    np.linalg.norm(
                        np.asarray(info["target_position_m"])
                        - np.asarray(info["endpoint_position_m"])
                    )
                ),
                "robot_task_support_n": info["robot_task_support_n"],
                "robot_force_limited": info["robot_force_limited"],
                "policy_action": info["policy_action"],
                "response_triggered": info["candidate_response_triggered"],
            }
        )
    metadata = dict(reset_info)
    metadata.update({key: info[key] for key in info if key.startswith("candidate_")})
    metadata.update(
        {
            "seed": seed,
            "phase_rad": phase_rad,
            "ability": ability,
            "challenge_enabled": challenge_enabled,
            "event_seen": event_seen,
            "event_time_seconds": event_time,
            "terminated": terminated,
            "truncated": truncated,
            "step_count": len(rows),
            "final_time_seconds": float(info["time_seconds"]),
            "max_tracking_error_m": float(max(row["tracking_error_m"] for row in rows)),
            "force_limited_steps": int(
                sum(bool(row.get("robot_force_limited", False)) for row in rows)
            ),
            "gaze_participation_state_alignment_violations": (
                state_alignment_violations
            ),
        }
    )
    env.close()
    return _jsonable(metadata)


def run(output: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(str(ROOT / "configs" / "v10_default.yaml"))
    episodes: list[dict[str, Any]] = []
    phases = (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0)
    abilities = (0.20, 0.50, 0.80)
    seed_base = 20260806
    for ability_index, ability in enumerate(abilities):
        for phase_index, phase in enumerate(phases):
            seed = seed_base + ability_index * 100 + phase_index
            episodes.append(
                {
                    "condition": "stable",
                    **_run_episode(
                        config,
                        branch=PatientResponseBranch.STABLE,
                        seed=seed,
                        phase_rad=phase,
                        ability=ability,
                        challenge_enabled=False,
                    ),
                }
            )
            for condition, branch, enabled in (
                (
                    "challenge_responsive_with_withdrawal",
                    PatientResponseBranch.CHALLENGE_RESPONSIVE,
                    True,
                ),
                (
                    "challenge_responsive_without_withdrawal",
                    PatientResponseBranch.CHALLENGE_RESPONSIVE,
                    False,
                ),
                (
                    "persistent_low_with_withdrawal",
                    PatientResponseBranch.PERSISTENT_LOW,
                    True,
                ),
            ):
                episodes.append(
                    {
                        "condition": condition,
                        **_run_episode(
                            config,
                            branch=branch,
                            seed=seed,
                            phase_rad=phase,
                            ability=ability,
                            challenge_enabled=enabled,
                        ),
                    }
                )

    by_key: dict[tuple[float, float], dict[str, dict[str, Any]]] = {}
    for episode in episodes:
        by_key.setdefault((episode["ability"], episode["phase_rad"]), {})[
            episode["condition"]
        ] = episode
    paired_prefix_violations: list[dict[str, Any]] = []
    for key, group in by_key.items():
        reference = group["challenge_responsive_with_withdrawal"]
        for name in (
            "challenge_responsive_without_withdrawal",
            "persistent_low_with_withdrawal",
        ):
            candidate = group[name]
            if (
                reference["candidate_source_sequence_index"]
                != candidate["candidate_source_sequence_index"]
                or reference["candidate_source_start_index"]
                != candidate["candidate_source_start_index"]
            ):
                paired_prefix_violations.append(
                    {"key": key, "condition": name}
                )

    trigger_count = sum(
        bool(episode["candidate_response_triggered"])
        for episode in episodes
        if episode["condition"] == "challenge_responsive_with_withdrawal"
    )
    persistent_trigger_count = sum(
        bool(episode["candidate_response_triggered"])
        for episode in episodes
        if episode["condition"] == "persistent_low_with_withdrawal"
    )
    stable_event_count = sum(
        bool(episode["event_seen"])
        for episode in episodes
        if episode["condition"] == "stable"
    )
    complete_count = sum(
        episode["step_count"] == config.max_steps for episode in episodes
    )
    triggered = [
        episode for episode in episodes if episode["candidate_response_triggered"]
    ]
    continuity_valid = all(
        episode["candidate_continuity_step_change"]
        <= episode["candidate_continuity_step_limit"] + 1e-12
        and episode["candidate_continuity_velocity_change"]
        <= episode["candidate_continuity_velocity_limit"] + 1e-12
        for episode in triggered
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "contract": "isolated_action_conditioned_patient_response_v1",
        "random_seeds": sorted({episode["seed"] for episode in episodes}),
        "input_sha256": {
            "config": _sha256(ROOT / "configs" / "v10_default.yaml"),
            "candidate_module": _sha256(
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py"
            ),
            "gaze_asset": _sha256(ROOT / config.gaze.temporal_sequence_asset),
        },
        "episode_count": len(episodes),
        "episodes": episodes,
        "checks": {
            "all_episodes_complete": complete_count == len(episodes),
            "complete_episode_count": complete_count,
            "paired_prefix_source_match": not paired_prefix_violations,
            "paired_prefix_violations": paired_prefix_violations,
            "challenge_withdrawal_trigger_count": trigger_count,
            "challenge_response_exercised": trigger_count > 0,
            "persistent_low_trigger_count": persistent_trigger_count,
            "stable_event_count": stable_event_count,
            "persistent_never_reconnects": persistent_trigger_count == 0,
            "stable_has_no_event": stable_event_count == 0,
            "measured_recovery_pool_nonempty": all(
                episode["candidate_recovery_candidate_count"] > 0
                for episode in episodes
                if episode["condition"] != "stable"
            ),
            "trigger_continuity_valid": continuity_valid,
            "no_robot_force_limit": all(
                episode["force_limited_steps"] == 0 for episode in episodes
            ),
            "gaze_participation_state_aligned": all(
                episode["gaze_participation_state_alignment_violations"] == 0
                for episode in episodes
            ),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/V10_ACTION_CONDITIONED_PATIENT_RESPONSE_AUDIT.json"),
    )
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps(report["checks"], indent=2))
    return 0 if all(
        bool(value)
        for key, value in report["checks"].items()
        if key
        in {
            "all_episodes_complete",
            "paired_prefix_source_match",
            "persistent_never_reconnects",
            "stable_has_no_event",
            "measured_recovery_pool_nonempty",
            "challenge_response_exercised",
            "trigger_continuity_valid",
            "no_robot_force_limit",
            "gaze_participation_state_aligned",
        }
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
