"""Audit 25 Hz gaze event incidence and state-conditioned distributions."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.gaze_generator import GazeConfig, GazeGenerator  # noqa: E402


TRIALS_PER_LEVEL = 64
TRIAL_SECONDS = 300.0
BOOTSTRAP_REPETITIONS = 5_000
SEED_START = 20273001


def _bootstrap_mean_interval(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def _run_level(
    config: GazeConfig,
    *,
    attention_level: float,
    seed_offset: int,
) -> dict[str, object]:
    event_rates = []
    event_durations = []
    normal_errors = []
    deviated_errors = []
    for trial in range(TRIALS_PER_LEVEL):
        generator = GazeGenerator(
            np.random.default_rng(SEED_START + seed_offset + trial),
            config,
        )
        generator.reset(attention_level=attention_level)
        event_count = 0
        onset_time = None
        for step in range(int(TRIAL_SECONDS * config.update_hz)):
            sample = generator.sample(
                attention_level=attention_level,
                trial_progress=step / (TRIAL_SECONDS * config.update_hz),
                dt_seconds=1.0 / config.update_hz,
                robot_task_support_n=0.0,
                tracking_error_m=0.02,
                patient_capacity_limited=False,
            )
            if sample.deviation_event_onset:
                event_count += 1
                onset_time = step / config.update_hz
            if sample.deviation_event_recovery and onset_time is not None:
                event_durations.append(step / config.update_hz - onset_time)
                onset_time = None
            if sample.attention_state == "deviated":
                deviated_errors.append(sample.relative_error)
            else:
                normal_errors.append(sample.relative_error)
        event_rates.append(event_count * 60.0 / TRIAL_SECONDS)

    rate_values = np.asarray(event_rates, dtype=np.float64)
    duration_values = np.asarray(event_durations, dtype=np.float64)
    normal_values = np.asarray(normal_errors, dtype=np.float64)
    deviated_values = np.asarray(deviated_errors, dtype=np.float64)
    return {
        "attention_level": attention_level,
        "event_rate_per_minute": {
            "mean": float(np.mean(rate_values)),
            "trial_bootstrap_95_interval": _bootstrap_mean_interval(
                rate_values,
                seed=SEED_START + 10_000 + seed_offset,
            ),
            "trial_quantiles": {
                name: float(value)
                for name, value in zip(
                    ("p25", "p50", "p75"),
                    np.quantile(rate_values, [0.25, 0.50, 0.75]),
                    strict=True,
                )
            },
        },
        "event_duration_seconds_quantiles": {
            name: float(value)
            for name, value in zip(
                ("p25", "p50", "p75"),
                np.quantile(duration_values, [0.25, 0.50, 0.75]),
                strict=True,
            )
        },
        "normal_gaze_relative_error_quantiles": {
            name: float(value)
            for name, value in zip(
                ("p25", "p50", "p75"),
                np.quantile(normal_values, [0.25, 0.50, 0.75]),
                strict=True,
            )
        },
        "deviated_gaze_relative_error_quantiles": {
            name: float(value)
            for name, value in zip(
                ("p25", "p50", "p75"),
                np.quantile(deviated_values, [0.25, 0.50, 0.75]),
                strict=True,
            )
        },
        "event_count": int(np.sum(rate_values * TRIAL_SECONDS / 60.0)),
        "normal_updated_sample_count": int(len(normal_values)),
        "deviated_updated_sample_count": int(len(deviated_values)),
    }


def main() -> None:
    config = GazeConfig()
    levels = []
    for index, attention_level in enumerate(config.attention_rate_levels):
        print(
            f"attention={attention_level:.2f} "
            f"trials={TRIALS_PER_LEVEL} duration={TRIAL_SECONDS:.0f}s",
            flush=True,
        )
        result = _run_level(
            config,
            attention_level=attention_level,
            seed_offset=index * TRIALS_PER_LEVEL,
        )
        result["target_event_rate_per_minute"] = (
            config.event_rates_per_minute[index]
        )
        levels.append(result)

    observed_rates = np.asarray(
        [level["event_rate_per_minute"]["mean"] for level in levels],
        dtype=np.float64,
    )
    target_rates = np.asarray(config.event_rates_per_minute, dtype=np.float64)
    duration_quantiles = np.asarray(
        [
            [
                level["event_duration_seconds_quantiles"][name]
                for name in ("p25", "p50", "p75")
            ]
            for level in levels
        ],
        dtype=np.float64,
    )
    normal_medians = np.asarray(
        [level["normal_gaze_relative_error_quantiles"]["p50"] for level in levels]
    )
    deviated_medians = np.asarray(
        [
            level["deviated_gaze_relative_error_quantiles"]["p50"]
            for level in levels
        ]
    )
    gates = {
        "target_rates_lie_in_monte_carlo_intervals": all(
            level["event_rate_per_minute"]["trial_bootstrap_95_interval"][0]
            <= level["target_event_rate_per_minute"]
            <= level["event_rate_per_minute"]["trial_bootstrap_95_interval"][1]
            for level in levels
        ),
        "lower_attention_stability_has_more_events": bool(
            np.all(np.diff(observed_rates) < 0.0)
        ),
        "event_duration_matches_measured_quartiles_within_two_ticks": bool(
            np.all(
                np.abs(
                    duration_quantiles
                    - np.asarray(config.event_duration_seconds_quantiles)
                )
                <= 2.0 / config.update_hz
            )
        ),
        "normal_gaze_median_is_not_scaled_by_attention": bool(
            np.ptp(normal_medians) <= 0.02
        ),
        "deviated_gaze_median_is_not_scaled_by_attention": bool(
            np.ptp(deviated_medians) <= 0.05
        ),
        "deviated_gaze_is_separated_from_normal_gaze": bool(
            np.min(deviated_medians) > np.max(normal_medians)
        ),
    }
    report = {
        "scope": "stateful_gaze_event_rate_and_distribution_audit",
        "training_started": False,
        "clock_hz": config.update_hz,
        "trial_seconds": TRIAL_SECONDS,
        "trials_per_attention_level": TRIALS_PER_LEVEL,
        "attention_role": (
            "latent stability controls full-trial event incidence only"
        ),
        "state_role": (
            "observable binary gaze state selects measured normal/deviated "
            "gaze-error and duration distributions"
        ),
        "levels": levels,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "next_step": (
            "run combined ability-engagement mechanism audit"
            if all(gates.values())
            else "stop before policy training and revise gaze generator"
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_EVENT_RATE_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output, flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
