"""Calibrate observable gaze-attention events on a fixed 25 Hz clock."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data_records"
TASK_RADIUS_UNITS = 4.0
SAMPLE_HZ = 25.0
DT_SECONDS = 1.0 / SAMPLE_HZ
BASELINE_SECONDS = 0.50
BASELINE_SAMPLES = int(round(BASELINE_SECONDS * SAMPLE_HZ))
RECOVERY_STABLE_SAMPLES = 3
RESPONSE_SECONDS = 0.50
RESPONSE_SAMPLES = int(round(RESPONSE_SECONDS * SAMPLE_HZ))
NEGATIVE_CONTROL_SHIFT_SECONDS = 2.0
NEGATIVE_CONTROL_SHIFT_SAMPLES = int(
    round(NEGATIVE_CONTROL_SHIFT_SECONDS * SAMPLE_HZ)
)
BOOTSTRAP_REPETITIONS = 5_000
THRESHOLD_QUANTILES = (0.75, 0.90, 0.95)


def resolve_source(name: str, index: dict[str, list[Path]]) -> Path | None:
    candidates = index.get(Path(name).name.lower(), [])
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda path: (
            "reprocess/raw" not in path.as_posix().lower(),
            len(path.parts),
        ),
    )[0]


def control_stratum(name: str) -> str:
    lower = Path(name).name.lower()
    if "noadjust" in lower or "noadj" in lower or "nadj" in lower:
        return "fixed"
    if "mcts" in lower or "mct" in lower:
        return "adaptive"
    return "unlabelled"


def unit_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 1e-9)


def load_trial(path: Path, source: str) -> dict[str, object] | None:
    columns = (
        "time",
        "target_x",
        "target_y",
        "cursor_x",
        "cursor_y",
        "Gaze_x",
        "Gaze_y",
    )
    frame = pd.read_excel(path, usecols=lambda column: column in columns)
    frame = frame.reindex(columns=columns).apply(pd.to_numeric, errors="coerce")
    frame = (
        frame.dropna(subset=["time", "target_x", "target_y", "cursor_x", "cursor_y"])
        .sort_values("time")
        .drop_duplicates("time", keep="last")
    )
    if len(frame) < 50:
        return None
    source_time = frame["time"].to_numpy(dtype=np.float64)
    grid_time = np.arange(source_time[0], source_time[-1], DT_SECONDS)
    if len(grid_time) < 100:
        return None

    def interpolate_pair(first: str, second: str) -> np.ndarray:
        return np.column_stack(
            (
                np.interp(grid_time, source_time, frame[first].to_numpy()),
                np.interp(grid_time, source_time, frame[second].to_numpy()),
            )
        )

    target = interpolate_pair("target_x", "target_y")
    cursor = interpolate_pair("cursor_x", "cursor_y")
    source_gaze = frame[["Gaze_x", "Gaze_y"]].to_numpy(dtype=np.float64)
    gaze_valid = np.isfinite(source_gaze).all(axis=1) & ~np.all(
        np.isclose(source_gaze, 0.0), axis=1
    )
    if np.sum(gaze_valid) < 50:
        return None
    valid_time = source_time[gaze_valid]
    valid_gaze = source_gaze[gaze_valid]
    gaze = np.column_stack(
        (
            np.interp(grid_time, valid_time, valid_gaze[:, 0]),
            np.interp(grid_time, valid_time, valid_gaze[:, 1]),
        )
    )
    gaze_error_xy = gaze - target
    gaze_error = np.linalg.norm(gaze_error_xy, axis=1) / TASK_RADIUS_UNITS
    baseline = (
        pd.Series(gaze_error)
        .shift(1)
        .rolling(BASELINE_SAMPLES, min_periods=BASELINE_SAMPLES)
        .median()
        .to_numpy(dtype=np.float64)
    )
    increment = np.maximum(gaze_error - baseline, 0.0)
    increment[~np.isfinite(increment)] = 0.0
    tangent = unit_rows(np.gradient(target, DT_SECONDS, axis=0))
    error_motion = np.sum((cursor - target) * tangent, axis=1) / TASK_RADIUS_UNITS
    return {
        "source": source,
        "stratum": control_stratum(source),
        "duration_seconds": float(grid_time[-1] - grid_time[0]),
        "gaze_error_xy": gaze_error_xy,
        "gaze_error": gaze_error,
        "baseline": baseline,
        "increment": increment,
        "error_motion": error_motion,
    }


def detect_episodes(
    gaze_error: np.ndarray,
    baseline: np.ndarray,
    increment: np.ndarray,
    *,
    onset_threshold: float,
    recovery_increment: float,
) -> list[tuple[int, int]]:
    episodes: list[tuple[int, int]] = []
    active = False
    onset = 0
    frozen_baseline = 0.0
    stable_samples = 0
    for index in range(len(gaze_error)):
        if not active:
            if (
                np.isfinite(baseline[index])
                and increment[index] >= onset_threshold
            ):
                active = True
                onset = index
                frozen_baseline = float(baseline[index])
                stable_samples = 0
            continue

        recovered = (
            gaze_error[index] - frozen_baseline <= recovery_increment
        )
        stable_samples = stable_samples + 1 if recovered else 0
        if stable_samples >= RECOVERY_STABLE_SAMPLES:
            episodes.append((onset, index + 1))
            active = False
            stable_samples = 0
    return episodes


def bootstrap_mean(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, (0.025, 0.975))]


def summarize(values: list[float], *, seed: int) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "trial_quantiles": {
            name: float(value)
            for name, value in zip(
                ("p25", "p50", "p75"),
                np.quantile(array, (0.25, 0.50, 0.75)),
            )
        },
        "trial_bootstrap_95_interval": bootstrap_mean(array, seed=seed),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "trials": int(len(array)),
    }


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)

    trials: list[dict[str, object]] = []
    unresolved: list[str] = []
    for number, source in enumerate(source_table["file"].astype(str), start=1):
        path = resolve_source(source, index)
        if path is None:
            unresolved.append(source)
            continue
        print(f"[{number:02d}/{len(source_table):02d}] {source}", flush=True)
        trial = load_trial(path, source)
        if trial is not None:
            trials.append(trial)
    if not trials:
        raise RuntimeError("No synchronized gaze trials could be resampled")

    positive = np.concatenate(
        [
            np.asarray(trial["increment"])[np.asarray(trial["increment"]) > 0.0]
            for trial in trials
        ]
    )
    recovery_increment = float(np.quantile(positive, 0.50))
    thresholds = {
        f"p{int(probability * 100)}": float(np.quantile(positive, probability))
        for probability in THRESHOLD_QUANTILES
    }
    conditions: dict[str, object] = {}
    for condition_index, (name, threshold) in enumerate(thresholds.items()):
        trial_rates: list[float] = []
        trial_durations: list[float] = []
        trial_intervals: list[float] = []
        fixed_responses: list[float] = []
        active_gaze_error: list[np.ndarray] = []
        normal_gaze_error: list[np.ndarray] = []
        onset_gaze_error: list[float] = []
        episode_count = 0
        for trial in trials:
            episodes = detect_episodes(
                np.asarray(trial["gaze_error"]),
                np.asarray(trial["baseline"]),
                np.asarray(trial["increment"]),
                onset_threshold=threshold,
                recovery_increment=recovery_increment,
            )
            episode_count += len(episodes)
            gaze_error = np.asarray(trial["gaze_error"])
            active_mask = np.zeros(len(gaze_error), dtype=bool)
            for onset, end in episodes:
                active_mask[onset:end] = True
                onset_gaze_error.append(float(gaze_error[onset]))
            active_gaze_error.append(gaze_error[active_mask])
            normal_gaze_error.append(gaze_error[~active_mask])
            duration_seconds = float(trial["duration_seconds"])
            trial_rates.append(60.0 * len(episodes) / duration_seconds)
            if episodes:
                trial_durations.append(
                    float(np.mean([(end - start) * DT_SECONDS for start, end in episodes]))
                )
            if len(episodes) > 1:
                trial_intervals.append(
                    float(
                        np.mean(
                            [
                                (episodes[index + 1][0] - episodes[index][1])
                                * DT_SECONDS
                                for index in range(len(episodes) - 1)
                            ]
                        )
                    )
                )
            if trial["stratum"] == "fixed" and episodes:
                motion = np.asarray(trial["error_motion"])
                responses = []
                controls = []
                for onset, _ in episodes:
                    future = onset + RESPONSE_SAMPLES
                    control_onset = onset + NEGATIVE_CONTROL_SHIFT_SAMPLES
                    control_future = control_onset + RESPONSE_SAMPLES
                    if control_future >= len(motion):
                        continue
                    responses.append(motion[future] - motion[onset])
                    controls.append(
                        motion[control_future] - motion[control_onset]
                    )
                if responses:
                    fixed_responses.append(
                        float(np.mean(responses) - np.mean(controls))
                    )

        conditions[name] = {
            "onset_increment_relative_error": threshold,
            "episode_count": episode_count,
            "events_per_minute": summarize(
                trial_rates,
                seed=20266001 + 10 * condition_index,
            ),
            "episode_duration_seconds": summarize(
                trial_durations,
                seed=20266002 + 10 * condition_index,
            ),
            "normal_interval_between_episodes_seconds": summarize(
                trial_intervals,
                seed=20266003 + 10 * condition_index,
            ),
            "fixed_trial_event_minus_shifted_tangential_change_0_5s": summarize(
                fixed_responses,
                seed=20266004 + 10 * condition_index,
            ),
            "gaze_relative_error_distributions": {
                "normal_quantiles": {
                    quantile_name: float(value)
                    for quantile_name, value in zip(
                        ("p25", "p50", "p75", "p90", "p95"),
                        np.quantile(
                            np.concatenate(normal_gaze_error),
                            (0.25, 0.50, 0.75, 0.90, 0.95),
                        ),
                    )
                },
                "deviated_quantiles": {
                    quantile_name: float(value)
                    for quantile_name, value in zip(
                        ("p25", "p50", "p75", "p90", "p95"),
                        np.quantile(
                            np.concatenate(active_gaze_error),
                            (0.25, 0.50, 0.75, 0.90, 0.95),
                        ),
                    )
                },
                "onset_quantiles": {
                    quantile_name: float(value)
                    for quantile_name, value in zip(
                        ("p25", "p50", "p75", "p90", "p95"),
                        np.quantile(
                            np.asarray(onset_gaze_error),
                            (0.25, 0.50, 0.75, 0.90, 0.95),
                        ),
                    )
                },
            },
        }

    report = {
        "scope": "observable_gaze_attention_state_calibration_25hz",
        "source_trials_requested": int(len(source_table)),
        "usable_trials": int(len(trials)),
        "unresolved_sources": unresolved,
        "time_contract": {
            "gaze_update_hz": SAMPLE_HZ,
            "sample_interval_seconds": DT_SECONDS,
            "pre_event_baseline_seconds": BASELINE_SECONDS,
            "pre_event_baseline_samples": BASELINE_SAMPLES,
            "resampling": "linear interpolation on source timestamps",
        },
        "state_contract": {
            "observable_state": "binary normal/deviated gaze-attention state",
            "onset": "current relative gaze error increment crosses threshold",
            "baseline": "median of preceding samples; current sample excluded",
            "recovery_increment_relative_error": recovery_increment,
            "recovery_rule": (
                "gaze error remains within the frozen onset baseline plus "
                "the pooled P50 positive increment for three 25 Hz samples"
            ),
            "continuous_attention_role": (
                "future event-rate propensity only; it must not scale event "
                "magnitude or enter policy observations"
            ),
        },
        "pooled_positive_increment_quantiles": {
            "p50": recovery_increment,
            **thresholds,
        },
        "candidate_conditions": conditions,
        "selection_status": "pending_mechanistic_review_before_simulator_change",
        "training_started": False,
    }
    output = ROOT / "reports" / "E0_GAZE_STATE_25HZ_CALIBRATION.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output, flush=True)


if __name__ == "__main__":
    sys.exit(main())
