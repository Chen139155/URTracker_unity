"""Build the measured 25 Hz continuous gaze-error sequence asset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate_gaze_state_25hz_v10 import (
    DATA_ROOT,
    PROJECT_ROOT,
    SAMPLE_HZ,
    load_trial,
    resolve_source,
)


ROOT = Path(__file__).resolve().parents[1]
ASSET_PATH = ROOT / "assets" / "gaze_error_sequences_25hz.npz"
REPORT_PATH = ROOT / "reports" / "E0_GAZE_TEMPORAL_SEQUENCE_ASSET.json"


def main() -> None:
    source_table = pd.read_csv(DATA_ROOT / "gaze_noise_sources_dedup_used.csv")
    index: dict[str, list[Path]] = {}
    for path in (PROJECT_ROOT / "URTracker_unity").rglob("*.xlsx"):
        index.setdefault(path.name.lower(), []).append(path)

    sequences: list[np.ndarray] = []
    sources: list[str] = []
    unresolved: list[str] = []
    for number, source in enumerate(source_table["file"].astype(str), start=1):
        path = resolve_source(source, index)
        if path is None:
            unresolved.append(source)
            continue
        print(f"[{number:02d}/{len(source_table):02d}] {source}", flush=True)
        trial = load_trial(path, source)
        if trial is None:
            unresolved.append(source)
            continue
        values = np.asarray(trial["gaze_error_xy"], dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
            unresolved.append(source)
            continue
        sequences.append(values)
        sources.append(source)

    if not sequences:
        raise RuntimeError("No measured gaze sequences were resolved")

    lengths = np.asarray([len(values) for values in sequences], dtype=np.int64)
    offsets = np.concatenate((np.asarray([0], dtype=np.int64), np.cumsum(lengths)))
    values = np.concatenate(sequences, axis=0)
    ASSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ASSET_PATH,
        error_xy_task=values,
        offsets=offsets,
        sources=np.asarray(sources, dtype=np.str_),
        sample_hz=np.asarray([SAMPLE_HZ], dtype=np.float64),
    )

    report = {
        "scope": "measured_contiguous_gaze_error_sequence_asset",
        "generation_contract": (
            "select a measured trial and start index, then emit consecutive "
            "two-axis gaze-minus-target samples before downstream grading"
        ),
        "sampling_hz": SAMPLE_HZ,
        "resolved_trial_count": len(sequences),
        "unresolved_sources": unresolved,
        "total_samples": int(len(values)),
        "total_duration_minutes": float(len(values) / SAMPLE_HZ / 60.0),
        "trial_duration_seconds_p25_p50_p75": [
            float(value / SAMPLE_HZ)
            for value in np.quantile(lengths, (0.25, 0.50, 0.75))
        ],
        "asset_path": str(ASSET_PATH.relative_to(ROOT)),
        "event_probability_or_duration_fitted": False,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
