"""Audit the measured 25 Hz gaze-event onset contract after its repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.gaze_generator import GazeGenerator  # noqa: E402


CONFIG_REVISION = "V10-R20260802-02"
TRIALS_PER_LEVEL = 16
TRIAL_SECONDS = 60.0
SEED_START = 20268301


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    config_path = ROOT / "configs" / "v10_default.yaml"
    env_config = V10EnvConfig.from_yaml(config_path)
    gaze_config = env_config.gaze
    level_rows = []
    all_onsets: list[float] = []
    all_increments: list[float] = []
    for level_index, attention_level in enumerate(
        gaze_config.attention_rate_levels
    ):
        level_onsets: list[float] = []
        level_increments: list[float] = []
        trial_counts = []
        for trial in range(TRIALS_PER_LEVEL):
            seed = SEED_START + level_index * 1_000 + trial
            generator = GazeGenerator(np.random.default_rng(seed), gaze_config)
            generator.reset(attention_level=attention_level)
            event_count = 0
            for step in range(int(TRIAL_SECONDS * gaze_config.update_hz)):
                sample = generator.sample(
                    attention_level=attention_level,
                    trial_progress=step / (TRIAL_SECONDS * gaze_config.update_hz),
                    dt_seconds=1.0 / gaze_config.update_hz,
                    tracking_error_m=0.02,
                )
                if sample.deviation_event_onset:
                    event_count += 1
                    level_onsets.append(sample.relative_error)
                    level_increments.append(
                        sample.event_onset_increment_relative_error
                    )
            trial_counts.append(event_count)
        all_onsets.extend(level_onsets)
        all_increments.extend(level_increments)
        level_rows.append(
            {
                "attention_level": attention_level,
                "event_count": int(sum(trial_counts)),
                "mean_events_per_minute": float(np.mean(trial_counts)),
                "minimum_onset_increment_relative_error": float(
                    np.min(level_increments)
                ),
                "onset_relative_error_quantiles": {
                    name: float(value)
                    for name, value in zip(
                        ("p25", "p50", "p75"),
                        np.quantile(level_onsets, [0.25, 0.50, 0.75]),
                        strict=True,
                    )
                },
            }
        )

    onset_quantiles = np.quantile(all_onsets, [0.25, 0.50, 0.75])
    source_onset_quantiles = np.asarray(
        gaze_config.event_onset_radial_relative_quantiles,
        dtype=np.float64,
    )
    observed_rates = np.asarray(
        [row["mean_events_per_minute"] for row in level_rows],
        dtype=np.float64,
    )
    gates = {
        "every_event_crosses_measured_increment_threshold": bool(
            np.min(all_increments)
            >= gaze_config.event_onset_increment_relative_error - 1.0e-12
        ),
        "state_and_motor_use_same_onset_threshold": bool(
            abs(
                gaze_config.event_onset_increment_relative_error
                - env_config.visual_motor.event_onset_increment_relative_error
            )
            <= 1.0e-12
        ),
        "every_attention_level_produces_events": all(
            row["event_count"] > 0 for row in level_rows
        ),
        "lower_attention_stability_produces_more_events": bool(
            np.all(np.diff(observed_rates) < 0.0)
        ),
        "observed_onset_median_remains_inside_source_iqr": bool(
            source_onset_quantiles[0]
            <= onset_quantiles[1]
            <= source_onset_quantiles[2]
        ),
    }
    report = {
        "scope": "measured_gaze_event_onset_contract_audit",
        "training_started": False,
        "project": "V10",
        "configuration_revision": CONFIG_REVISION,
        "config_source": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "clock_hz": gaze_config.update_hz,
        "event_baseline_seconds": gaze_config.event_baseline_seconds,
        "onset_increment_threshold_relative_error": (
            gaze_config.event_onset_increment_relative_error
        ),
        "source_onset_relative_error_quantiles": source_onset_quantiles.tolist(),
        "observed_onset_relative_error_quantiles": onset_quantiles.tolist(),
        "observed_minimum_onset_increment_relative_error": float(
            np.min(all_increments)
        ),
        "trials_per_attention_level": TRIALS_PER_LEVEL,
        "trial_seconds": TRIAL_SECONDS,
        "levels": level_rows,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "next_step": (
            "run the temporary-withdrawal local-response audit"
            if all(gates.values())
            else "stop before any action-value audit or training"
        ),
    }
    output = ROOT / "reports" / "E0_GAZE_ONSET_CONTRACT_AUDIT.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
