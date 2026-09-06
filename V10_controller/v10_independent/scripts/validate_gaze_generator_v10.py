"""Validate gaze generation separately from policy-usefulness ablation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.gaze_generator import GazeConfig, GazeGenerator


def robust_sigma(values: np.ndarray) -> float:
    median = float(np.median(values))
    return 1.4826 * float(np.median(np.abs(values - median)))


def summarize(samples: list[object]) -> dict[str, float]:
    xy = np.asarray([sample.error_xy_task for sample in samples])
    radial = np.asarray([sample.radial_error_task for sample in samples])
    relative = np.asarray([sample.relative_error for sample in samples])
    states = np.asarray([sample.attention_state for sample in samples])
    event_count = int(
        np.sum([sample.deviation_event_onset for sample in samples])
    )
    duration_minutes = len(samples) / 25.0 / 60.0
    summary = {
        "sigma_x_robust_task_units": robust_sigma(xy[:, 0]),
        "sigma_y_robust_task_units": robust_sigma(xy[:, 1]),
        "radial_median_task_units": float(np.median(radial)),
        "radial_sigma_robust_task_units": robust_sigma(radial),
        "relative_error_median": float(np.median(relative)),
        "burst_fraction": float(
            np.mean([sample.burst_occurred for sample in samples])
        ),
        "normal_fraction": float(np.mean(states == "normal")),
        "mild_fraction": float(np.mean(states == "mild")),
        "severe_fraction": float(np.mean(states == "severe")),
        "non_normal_event_count": event_count,
        "non_normal_event_rate_per_minute": event_count / duration_minutes,
    }
    for lag_seconds in (0.04, 0.20, 0.50, 1.00):
        lag = int(round(lag_seconds * 25.0))
        for axis, label in ((0, "x"), (1, "y")):
            first = xy[:-lag, axis]
            second = xy[lag:, axis]
            summary[f"lag_{lag_seconds:.2f}s_{label}_correlation"] = float(
                np.corrcoef(first, second)[0, 1]
            )
    return summary


def draw(
    generator: GazeGenerator,
    *,
    attention: float,
    engagement: float,
    progress: float,
    count: int,
) -> list[object]:
    episode_samples = int(round(
        generator.config.minimum_contiguous_seconds
        * generator.config.update_hz
    ))
    samples: list[object] = []
    while len(samples) < count:
        samples.append(
            generator.reset(
                attention_level=attention,
                engagement_level=engagement,
                trial_progress=progress,
            )
        )
        for _ in range(min(episode_samples - 1, count - len(samples))):
            samples.append(
                generator.sample(
                    attention_level=attention,
                    engagement_level=engagement,
                    trial_progress=progress,
                )
            )
    return samples


def main() -> None:
    source_path = ROOT.parent / "data_records" / "gaze_noise_estimates_dedup.json"
    cfg = GazeConfig()
    source_payload = json.loads(source_path.read_text(encoding="utf-8"))
    source = source_payload["summary"]
    grade_reference = json.loads(
        (ROOT / "reports" / "E0_GRADED_GAZE_25HZ_CALIBRATION.json")
        .read_text(encoding="utf-8")
    )
    sample_count = 1_000_000
    generator = GazeGenerator(np.random.default_rng(20260804), cfg)
    episode_distribution = summarize(
        draw(
            generator,
            attention=0.5,
            engagement=0.5,
            progress=0.5,
            count=sample_count,
        )
    )
    invariance_count = 10_000
    high = draw(
        GazeGenerator(np.random.default_rng(20260805), cfg),
        attention=1.0,
        engagement=1.0,
        progress=0.0,
        count=invariance_count,
    )
    low = draw(
        GazeGenerator(np.random.default_rng(20260805), cfg),
        attention=0.0,
        engagement=0.0,
        progress=1.0,
        count=invariance_count,
    )
    metadata_invariant = bool(np.array_equal(
        np.asarray([sample.error_xy_task for sample in high]),
        np.asarray([sample.error_xy_task for sample in low]),
    ))

    report = {
        "scope": "measured_contiguous_gaze_generation_validation",
        "source_path": str(source_path),
        "source_trials": cfg.source_trial_count,
        "source_valid_samples": cfg.source_valid_sample_count,
        "coordinate_contract": {
            "generator": "Unity visual-task coordinates",
            "task_radius_units": cfg.task_radius_units,
            "policy_feature": (
                "radial gaze-target error divided by visual-task radius"
            ),
            "metre_conversion": False,
        },
        "source_statistics_task_units": {
            **source["aggregate_static_noise"],
            **source["aggregate_burst"],
            **source["aggregate_fatigue"],
        },
        "natural_gaze_model": {
            "temporal_sequence_asset": cfg.temporal_sequence_asset,
            "minimum_contiguous_seconds": cfg.minimum_contiguous_seconds,
            "source": "contiguous 25 Hz error sequences from 64 deduplicated trials",
            "generation_order": (
                "random measured trial and start; consecutive two-axis error "
                "samples first; 0.5 s radial median grade and contiguous-event "
                "construction second"
            ),
            "event_probability_or_duration_fitted": False,
        },
        "sampled_25s_episode_distribution": episode_distribution,
        "metadata_invariance_check": {
            "sample_count": invariance_count,
            "identical_for_matched_seed": metadata_invariant,
        },
        "source_grade_reference": {
            state: {
                "fraction": values["fraction"],
                "count": values["count"],
            }
            for state, values in grade_reference["state_samples"].items()
        },
        "source_event_rate_per_minute": {
            state: values["reference_rate_per_minute"]
            for state, values in grade_reference["events"].items()
        },
        "causal_boundary": (
            "Attention and engagement metadata do not alter gaze generation. "
            "A gaze-to-motor disturbance requires a separate temporal audit."
        ),
        "policy_effectiveness_contract": (
            "Use identical ability, engagement, attention trajectory, target, "
            "disturbances, seeds, and random streams; change only whether the "
            "policy receives the relative gaze feature."
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_NATURAL_GENERATOR_RESTORATION.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
