"""Audit graded gaze-loss effects through the candidate patient dynamics."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateStatefulVisualTargetEstimateEnv,
    build_visual_target_estimate_profiles,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.gaze_generator import GazeSample  # noqa: E402


OUTPUT = (
    ROOT
    / "reports"
    / "E0_GRADED_VISUAL_MOTOR_EFFECT_DIRECT_GRADE_AUDIT.json"
)
CONTRACT = ROOT / "docs" / "V10_GRADED_VISUAL_MOTOR_EFFECT_AUDIT_CONTRACT.md"
ABILITIES = (0.20, 0.50, 0.80)
PHASES_RAD = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)
REPLICATES = 3
EPISODE_SECONDS = 7.0
EVENT_ONSET_SECONDS = 2.0
EVENT_END_SECONDS = 3.5
RESPONSE_WINDOW = (2.5, 3.5)
RECOVERY_WINDOW = (6.0, 7.0)
BASELINE_GAZE_ERROR = 0.15
CONDITION_GAZE_ERROR = {
    "normal": BASELINE_GAZE_ERROR,
    "mild": 0.45,
    "severe": 1.20,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "standard_deviation": float(np.std(array)),
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "maximum": float(np.max(array)),
    }


def _bootstrap_mean_interval(values: list[float], seed: int) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(5000, dtype=np.float64)
    for index in range(len(means)):
        means[index] = np.mean(rng.choice(array, len(array), replace=True))
    return [float(value) for value in np.quantile(means, (0.025, 0.975))]


class _AuditGazeSchedule:
    """Audit-only 25 Hz gaze schedule with one declared event."""

    def __init__(self, condition: str) -> None:
        if condition not in CONDITION_GAZE_ERROR:
            raise ValueError(f"unknown gaze condition: {condition}")
        self.condition = condition
        self.time_seconds = 0.0
        self._update_accumulator = 0.0
        self._last_state = "normal"
        self._last_sample = self._make_sample(
            relative_error=BASELINE_GAZE_ERROR,
            state="normal",
            updated=True,
            onset=False,
            recovery=False,
        )

    @staticmethod
    def _make_sample(
        *,
        relative_error: float,
        state: str,
        updated: bool,
        onset: bool,
        recovery: bool,
    ) -> GazeSample:
        radial = 4.0 * relative_error
        return GazeSample(
            error_xy_task=np.asarray([radial, 0.0], dtype=np.float64),
            radial_error_task=radial,
            relative_error=relative_error,
            burst_occurred=state != "normal",
            attention_level=0.90,
            engagement_level=1.0,
            trial_progress=0.0,
            sample_updated=updated,
            attention_state=state,
            deviation_event_onset=onset,
            deviation_event_recovery=recovery,
            event_onset_baseline_relative_error=0.0,
            event_onset_increment_relative_error=0.0,
        )

    def reset(self, **_kwargs) -> GazeSample:
        self.time_seconds = 0.0
        self._update_accumulator = 0.0
        self._last_state = "normal"
        self._last_sample = self._make_sample(
            relative_error=BASELINE_GAZE_ERROR,
            state="normal",
            updated=True,
            onset=False,
            recovery=False,
        )
        return self._last_sample

    def sample(self, *, dt_seconds: float, **_kwargs) -> GazeSample:
        self.time_seconds += float(dt_seconds)
        self._update_accumulator += float(dt_seconds)
        if self._update_accumulator < 0.04 - 1e-12:
            previous = self._last_sample
            return replace(
                previous,
                sample_updated=False,
                deviation_event_onset=False,
                deviation_event_recovery=False,
            )
        self._update_accumulator -= 0.04
        active = (
            self.condition != "normal"
            and EVENT_ONSET_SECONDS <= self.time_seconds < EVENT_END_SECONDS
        )
        state = self.condition if active else "normal"
        onset = state != "normal" and self._last_state == "normal"
        recovery = state == "normal" and self._last_state != "normal"
        relative_error = (
            CONDITION_GAZE_ERROR[self.condition]
            if active
            else BASELINE_GAZE_ERROR
        )
        self._last_state = state
        self._last_sample = self._make_sample(
            relative_error=relative_error,
            state=state,
            updated=True,
            onset=onset,
            recovery=recovery,
        )
        return self._last_sample


def _config() -> V10EnvConfig:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    return replace(base, episode_seconds=EPISODE_SECONDS)


def _stable_profile():
    return next(
        profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=2.0,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
        if profile.name == "stable_high_participation"
    )


def _install_schedule(env, condition: str) -> None:
    schedule = _AuditGazeSchedule(condition)
    initial = schedule.reset()
    env.gaze = schedule
    env.last_gaze_sample = initial
    env.visual_motor.reset(initial_gaze_relative_error=initial.relative_error)


def _metrics(info: dict) -> dict[str, float]:
    target = np.asarray(info["target_position_m"], dtype=np.float64)
    endpoint = np.asarray(info["endpoint_position_m"], dtype=np.float64)
    return {
        "tracking_error_m": float(np.linalg.norm(target - endpoint)),
        "patient_active_force_n": float(
            np.linalg.norm(info["patient_active_endpoint_force_n"])
        ),
        "interaction_force_n": float(np.linalg.norm(info["interaction_force_n"])),
        "robot_force_n": float(np.linalg.norm(info["robot_command_force_n"])),
        "offset_norm_m": float(
            np.linalg.norm(info["gaze_motor_target_offset_xy_m"])
        ),
    }


def _run_case(config, *, ability: float, phase: float, seed: int) -> dict:
    stable = _stable_profile()
    profiles = {profile.name: profile for profile in build_visual_target_estimate_profiles()}
    specifications = {
        "normal": (profiles["graded_typical_visual_response"], "normal"),
        "mild": (profiles["graded_typical_visual_response"], "mild"),
        "severe_typical": (profiles["graded_typical_visual_response"], "severe"),
        "severe_upper": (profiles["graded_upper_visual_response"], "severe"),
    }
    envs = {}
    options = {
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": phase,
        "initial_joint_offset_rad": [0.01, -0.01],
    }
    for label, (visual_profile, gaze_condition) in specifications.items():
        env = CandidateStatefulVisualTargetEstimateEnv(
            config,
            visual_estimate_profile=visual_profile,
            profile=stable,
            motor_profile=stable,
            ability=ability,
            seed=seed,
        )
        env.reset(seed=seed, options=options)
        _install_schedule(env, gaze_condition)
        envs[label] = env

    values = {label: [] for label in envs}
    severity_seen = {label: set() for label in envs}
    maximum_direct_force = 0.0
    maximum_extra_delay = 0.0
    force_limited = False
    numerical_failure = False
    zero = np.zeros(1, dtype=np.float32)
    while envs["normal"].time_seconds < EPISODE_SECONDS - 1e-12:
        step_infos = {}
        for label, env in envs.items():
            _, _, terminated, truncated, info = env.step(zero)
            numerical_failure |= bool(terminated)
            if truncated and env.time_seconds < EPISODE_SECONDS - 1e-9:
                numerical_failure = True
            step_infos[label] = info
            severity_seen[label].add(env.visual_motor.last_response_severity)
            maximum_direct_force = max(
                maximum_direct_force,
                float(np.linalg.norm(info["gaze_motor_patient_disturbance_xy_n"])),
            )
            maximum_extra_delay = max(
                maximum_extra_delay,
                float(info["gaze_motor_extra_delay_seconds"]),
            )
            force_limited |= bool(info["robot_force_limited"])
        normal_endpoint = np.asarray(
            step_infos["normal"]["endpoint_position_m"], dtype=np.float64
        )
        for label, info in step_infos.items():
            row = _metrics(info)
            row["time_seconds"] = float(info["time_seconds"])
            row["endpoint_separation_m"] = float(
                np.linalg.norm(
                    np.asarray(info["endpoint_position_m"], dtype=np.float64)
                    - normal_endpoint
                )
            )
            values[label].append(row)

    for env in envs.values():
        env.close()

    summaries = {}
    for label, rows in values.items():
        response = [
            row for row in rows
            if RESPONSE_WINDOW[0] <= row["time_seconds"] <= RESPONSE_WINDOW[1]
        ]
        recovery = [
            row for row in rows
            if RECOVERY_WINDOW[0] <= row["time_seconds"] <= RECOVERY_WINDOW[1]
        ]
        summaries[label] = {
            "response": {
                name: float(np.mean([row[name] for row in response]))
                for name in response[0]
                if name != "time_seconds"
            },
            "response_tracking_variance_m2": float(
                np.var([row["tracking_error_m"] for row in response])
            ),
            "recovery": {
                name: float(np.mean([row[name] for row in recovery]))
                for name in recovery[0]
                if name != "time_seconds"
            },
            "maximum_offset_norm_m": float(
                max(row["offset_norm_m"] for row in rows)
            ),
            "severity_seen": sorted(severity_seen[label]),
        }
    return {
        "ability": ability,
        "initial_phase_rad": phase,
        "seed": seed,
        "summaries": summaries,
        "maximum_direct_force_n": maximum_direct_force,
        "maximum_extra_delay_seconds": maximum_extra_delay,
        "robot_force_limited": force_limited,
        "numerical_failure": numerical_failure,
    }


def main() -> None:
    protected = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
    }
    hashes_before = {name: _sha256(path) for name, path in protected.items()}
    config = _config()
    rows = []
    index = 0
    for ability in ABILITIES:
        for phase in PHASES_RAD:
            for _ in range(REPLICATES):
                rows.append(
                    _run_case(
                        config,
                        ability=ability,
                        phase=phase,
                        seed=8400 + index,
                    )
                )
                index += 1
    hashes_after = {name: _sha256(path) for name, path in protected.items()}

    labels = ("normal", "mild", "severe_typical", "severe_upper")
    pooled = {}
    for label in labels:
        pooled[label] = {}
        for metric in (
            "tracking_error_m",
            "endpoint_separation_m",
            "patient_active_force_n",
            "interaction_force_n",
            "robot_force_n",
            "offset_norm_m",
        ):
            values = [
                row["summaries"][label]["response"][metric] for row in rows
            ]
            pooled[label][metric] = {
                **_summary(values),
                "bootstrap_95_interval": _bootstrap_mean_interval(
                    values, 8500 + len(pooled) * 10 + len(pooled[label])
                ),
            }
        variances = [
            row["summaries"][label]["response_tracking_variance_m2"]
            for row in rows
        ]
        pooled[label]["tracking_variance_m2"] = _summary(variances)

    paired_differences = {}
    for label in ("mild", "severe_typical", "severe_upper"):
        paired_differences[label] = {}
        for metric in (
            "tracking_error_m",
            "endpoint_separation_m",
            "patient_active_force_n",
            "interaction_force_n",
            "robot_force_n",
        ):
            differences = [
                row["summaries"][label]["response"][metric]
                - row["summaries"]["normal"]["response"][metric]
                for row in rows
            ]
            paired_differences[label][metric] = {
                **_summary(differences),
                "mean_absolute_difference": float(
                    np.mean(np.abs(differences))
                ),
                "bootstrap_95_interval": _bootstrap_mean_interval(
                    differences,
                    8700 + len(paired_differences) * 10
                    + len(paired_differences[label]),
                ),
            }

    mild_tracking_increase = (
        pooled["mild"]["tracking_error_m"]["mean"]
        > pooled["normal"]["tracking_error_m"]["mean"]
        or pooled["mild"]["tracking_variance_m2"]["mean"]
        > pooled["normal"]["tracking_variance_m2"]["mean"]
    )
    severe_tracking_increase = (
        pooled["severe_typical"]["tracking_error_m"]["mean"]
        > pooled["mild"]["tracking_error_m"]["mean"]
        or pooled["severe_typical"]["tracking_variance_m2"]["mean"]
        > pooled["mild"]["tracking_variance_m2"]["mean"]
    )
    gates = {
        "normal_response_is_zero": all(
            row["summaries"]["normal"]["maximum_offset_norm_m"] <= 1e-12
            for row in rows
        ),
        "mild_and_severe_labels_are_correct": all(
            "mild" in row["summaries"]["mild"]["severity_seen"]
            and "severe" in row["summaries"]["severe_typical"]["severity_seen"]
            and "severe" in row["summaries"]["severe_upper"]["severity_seen"]
            for row in rows
        ),
        "severe_offset_exceeds_mild_in_every_case": all(
            row["summaries"]["severe_typical"]["response"]["offset_norm_m"]
            > row["summaries"]["mild"]["response"]["offset_norm_m"]
            for row in rows
        ),
        "severe_endpoint_separation_exceeds_mild": (
            pooled["severe_typical"]["endpoint_separation_m"]["mean"]
            > pooled["mild"]["endpoint_separation_m"]["mean"]
        ),
        "tracking_effect_increases_by_severity": (
            mild_tracking_increase and severe_tracking_increase
        ),
        "patient_and_interaction_force_respond": (
            paired_differences["mild"]["patient_active_force_n"][
                "mean_absolute_difference"
            ] > 1e-6
            and paired_differences["mild"]["interaction_force_n"][
                "mean_absolute_difference"
            ] > 1e-6
            and (
                paired_differences["severe_typical"]
                ["patient_active_force_n"]["mean_absolute_difference"]
                > 1e-6
            )
            and (
                paired_differences["severe_typical"]
                ["interaction_force_n"]["mean_absolute_difference"]
                > 1e-6
            )
        ),
        "offset_decays_after_recovery": all(
            row["summaries"][label]["recovery"]["offset_norm_m"]
            < row["summaries"][label]["response"]["offset_norm_m"]
            for row in rows
            for label in ("mild", "severe_typical", "severe_upper")
        ),
        "no_direct_force_delay_limit_or_numerical_failure": all(
            row["maximum_direct_force_n"] <= 1e-12
            and row["maximum_extra_delay_seconds"] <= 1e-12
            and not row["robot_force_limited"]
            and not row["numerical_failure"]
            for row in rows
        ),
        "protected_files_unchanged": hashes_before == hashes_after,
    }
    report = {
        "scope": "graded_visual_target_estimate_mechanical_effect",
        "project": "V10",
        "configuration_revision": "V10-R20260804-DIRECT-GRADE",
        "secondary_onset_increment_test": False,
        "contract": str(CONTRACT.relative_to(ROOT)).replace("\\", "/"),
        "training_started": False,
        "case_count": len(rows),
        "condition_gaze_relative_error": CONDITION_GAZE_ERROR,
        "response_window_seconds": list(RESPONSE_WINDOW),
        "recovery_window_seconds": list(RECOVERY_WINDOW),
        "pooled": pooled,
        "paired_differences_from_normal": paired_differences,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "graded_visual_motor_mechanism_ready_for_natural-frequency_audit"
            if all(gates.values())
            else "stop_before_dataset_or_learning"
        ),
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "rows": rows,
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(OUTPUT)
    print(
        json.dumps(
            {
                "case_count": len(rows),
                "pooled": pooled,
                "paired_differences_from_normal": paired_differences,
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
