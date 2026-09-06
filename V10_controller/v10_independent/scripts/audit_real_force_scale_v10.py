"""Derive simulation force-scale anchors from screened real-robot samples."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    ROOT.parent
    / "reports"
    / "task_geometry_force_analysis"
    / "eligible_task_geometry_samples.csv"
)
PERCENTILES = (5, 25, 50, 75, 90, 95, 99, 100)


def _summary(values: np.ndarray) -> dict[str, object]:
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "percentiles": {
            f"p{percentile}": float(np.percentile(values, percentile))
            for percentile in PERCENTILES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_REAL_FORCE_SCALE_AUDIT.json",
    )
    args = parser.parse_args()

    rows: list[dict[str, float]] = []
    with args.source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "run",
            "force_tangent",
            "force_radial_outward",
            "force_toward_path",
            "dt_s",
        }
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"force-scale source is missing columns: {sorted(missing)}")
        for row in reader:
            rows.append({name: float(row[name]) for name in required})
    if not rows:
        raise ValueError("force-scale source contains no rows")

    tangent = np.asarray([row["force_tangent"] for row in rows])
    radial = np.asarray([row["force_radial_outward"] for row in rows])
    toward_path = np.asarray([row["force_toward_path"] for row in rows])
    planar_norm = np.hypot(tangent, radial)
    task_component_pool = np.concatenate(
        [np.abs(tangent), np.abs(toward_path)]
    )
    task_component_median = float(np.median(task_component_pool))

    by_run: dict[str, dict[str, object]] = {}
    for run in sorted({int(row["run"]) for row in rows}):
        mask = np.asarray([int(row["run"]) == run for row in rows])
        by_run[str(run)] = _summary(planar_norm[mask])

    report = {
        "scope": "real_force_scale_anchor_not_patient_force_identification",
        "source": str(args.source.resolve()),
        "source_semantics": (
            "Screened horizontal OnRobot interaction force from four repeated "
            "real-robot runs. It is a coupled human-robot measurement and is "
            "used only to set the simulation force scale."
        ),
        "sample_count": len(rows),
        "duration_seconds": float(sum(row["dt_s"] for row in rows)),
        "planar_force_norm_n": _summary(planar_norm),
        "absolute_tangent_force_n": _summary(np.abs(tangent)),
        "absolute_path_correction_force_n": _summary(np.abs(toward_path)),
        "planar_force_norm_by_run_n": by_run,
        "calibration_anchors": {
            "force_observation_scale_n": 30.0,
            "force_observation_scale_basis": (
                "30 N covers approximately the real-data 99th percentile "
                "and matches the existing 10/20/30 N force interventions."
            ),
            "task_component_reference_n": task_component_median,
            "task_component_reference_basis": (
                "Median absolute value pooled across tangent and path-"
                "correction force components."
            ),
            "force_sensor_dead_zone_n_per_axis": 0.5,
        },
        "interpretation_boundary": (
            "The task-component reference is not labelled voluntary patient "
            "force and cannot identify active and passive patient mechanics "
            "separately. Those parameters require simulation response scans."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
