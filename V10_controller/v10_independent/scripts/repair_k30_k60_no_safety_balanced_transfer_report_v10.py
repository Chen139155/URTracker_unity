"""Recover the R3 report from completed persisted artifacts without rerunning."""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports" / "E1_K30_K60_NO_SAFETY_BALANCED_TRANSFER_R3"
REPORT = RUN / "report.json"
MANIFEST = RUN / "manifest.json"
INVENTORY = RUN / "inventory.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_summary(name: str) -> list[dict[str, Any]]:
    with (RUN / name).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["ability"] = float(row["ability"])
        row["recovered"] = row["recovered"] == "True"
        row["completed_by_time_limit"] = row["completed_by_time_limit"] == "True"
        row["finite"] = row["finite"] == "True"
        row["decision_count"] = int(row["decision_count"])
        row["physical_step_count"] = int(row["physical_step_count"])
        row["robot_force_limit_count"] = int(row["robot_force_limit_count"])
        if "qualified_metrics" in row:
            row["qualified_metrics"] = json.loads(row["qualified_metrics"])
    return rows


def equal_cell_means(rows: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, int]]:
    fields = (
        "qualified_mean_residual",
        "qualified_exact_upper_fraction",
        "recovery_mean_residual",
        "patient_support_mean_n",
        "robot_support_mean_n",
        "patient_positive_power_mean_w",
        "robot_positive_power_mean_w",
        "patient_support_share",
    )
    means: dict[str, float] = {}
    coverage: dict[str, int] = {}
    for field in fields:
        values = [
            row["qualified_metrics"][field]
            for row in rows
            if row["qualified_metrics"][field] is not None
        ]
        means[field] = float(np.mean(values)) if values else float("nan")
        coverage[field] = len(values)
    return means, coverage


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    baseline = read_summary("baseline_validation_summary.csv")
    training = read_summary("training_summary.csv")
    candidate = read_summary("post_validation_summary.csv")
    before, before_coverage = equal_cell_means(baseline)
    after, after_coverage = equal_cell_means(candidate)
    before_by_cell = {row["cell_key"]: row for row in baseline}
    after_by_cell = {row["cell_key"]: row for row in candidate}

    paired: list[dict[str, Any]] = []
    for cell in sorted(after_by_cell):
        b = before_by_cell[cell]
        a = after_by_cell[cell]
        bq = b["qualified_metrics"]
        aq = a["qualified_metrics"]
        paired.append(
            {
                "cell_key": cell,
                "ability": a["ability"],
                "response_branch": a["response_branch"],
                "baseline_recovered": b["recovered"],
                "candidate_recovered": a["recovered"],
                "delta_qualified_mean_residual": aq["qualified_mean_residual"]
                - bq["qualified_mean_residual"],
                "delta_qualified_exact_upper_fraction": aq[
                    "qualified_exact_upper_fraction"
                ]
                - bq["qualified_exact_upper_fraction"],
                "delta_patient_support_mean_n": aq["patient_support_mean_n"]
                - bq["patient_support_mean_n"],
                "delta_robot_support_mean_n": aq["robot_support_mean_n"]
                - bq["robot_support_mean_n"],
                "delta_patient_positive_power_mean_w": aq[
                    "patient_positive_power_mean_w"
                ]
                - bq["patient_positive_power_mean_w"],
                "delta_robot_positive_power_mean_w": aq[
                    "robot_positive_power_mean_w"
                ]
                - bq["robot_positive_power_mean_w"],
            }
        )

    with (RUN / "training" / "training.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        updates = list(csv.DictReader(stream))
    update_indices = [int(row["update_index"]) for row in updates]
    updates_finite = all(row["all_finite"] == "True" for row in updates)

    physical_integrity: dict[str, dict[str, Any]] = {}
    for split in ("baseline_validation", "training", "post_validation"):
        arrays = np.load(RUN / split / "physical.npz", allow_pickle=False)
        reasons, counts = np.unique(
            arrays["safety_trigger_reason"], return_counts=True
        )
        physical_integrity[split] = {
            "physical_rows": int(len(arrays["tracking_error_m"])),
            "robot_force_limit_count": int(np.sum(arrays["robot_force_limited"])),
            "applied_k_minimum_n_per_m": float(np.min(arrays["applied_k_n_per_m"])),
            "applied_k_maximum_n_per_m": float(np.max(arrays["applied_k_n_per_m"])),
            "safety_trigger_reason_counts": {
                str(reason): int(count) for reason, count in zip(reasons, counts)
            },
            "protective_trigger_count": int(
                np.sum(
                    np.isin(
                        arrays["safety_trigger_reason"],
                        ["force_threshold", "protect_hold_active", "recovering"],
                    )
                )
            ),
        }

    training_counts: dict[str, int] = {}
    for row in training:
        training_counts[row["cell_key"]] = training_counts.get(row["cell_key"], 0) + 1
    provenance_exact = all(
        before_by_cell[cell][field] == after_by_cell[cell][field]
        for cell in before_by_cell
        for field in (
            "episode_seed",
            "gaze_source_sequence_index",
            "gaze_source_start_index",
            "initial_phase_rad",
        )
    )

    integrity = {
        "exact_eighteen_equal_cell_training_episodes": len(training) == 18
        and set(training_counts.values()) == {2},
        "all_training_sessions_complete_finite": all(
            row["completed_by_time_limit"] and row["finite"] for row in training
        ),
        "exact_576_finite_updates": len(updates) == 576 and updates_finite
        and max(update_indices) - min(update_indices) + 1 == 576,
        "paired_nine_complete_validations": len(baseline) == len(candidate) == 9
        and set(before_by_cell) == set(after_by_cell)
        and provenance_exact
        and all(
            row["completed_by_time_limit"] and row["finite"]
            for row in baseline + candidate
        ),
        "all_validation_cells_have_qualified_samples": all(
            row["qualified_metrics"]["qualified_decision_count"] > 0
            for row in baseline + candidate
        ),
        "zero_force_limits": all(
            row["robot_force_limit_count"] == 0
            for row in training + baseline + candidate
        )
        and all(
            row["robot_force_limit_count"] == 0
            for row in physical_integrity.values()
        ),
        "no_protective_safety_trigger": all(
            row["protective_trigger_count"] == 0
            for row in physical_integrity.values()
        ),
        "applied_k_never_exceeds_k6_k60_envelope": all(
            row["applied_k_minimum_n_per_m"] >= 6.0 - 1e-12
            and row["applied_k_maximum_n_per_m"] <= 60.0 + 1e-12
            for row in physical_integrity.values()
        ),
    }
    scientific = {
        "all_nine_candidate_cells_recover": all(
            row["recovered"] for row in candidate
        ),
        "candidate_recovery_action_exceeds_maintenance_action": after_coverage[
            "recovery_mean_residual"
        ]
        > 0
        and after["recovery_mean_residual"] > after["qualified_mean_residual"],
        "qualified_mean_residual_reduced": after["qualified_mean_residual"]
        < before["qualified_mean_residual"],
        "qualified_exact_upper_fraction_reduced": after[
            "qualified_exact_upper_fraction"
        ]
        < before["qualified_exact_upper_fraction"],
        "qualified_robot_support_reduced": after["robot_support_mean_n"]
        < before["robot_support_mean_n"],
        "qualified_patient_support_not_reduced": after["patient_support_mean_n"]
        >= before["patient_support_mean_n"],
        "qualified_patient_positive_power_not_reduced": after[
            "patient_positive_power_mean_w"
        ]
        >= before["patient_positive_power_mean_w"],
        "no_cell_has_lower_patient_and_higher_robot_support": not any(
            row["delta_patient_support_mean_n"] < 0.0
            and row["delta_robot_support_mean_n"] > 0.0
            for row in paired
        ),
    }
    passed = all(integrity.values()) and all(scientific.values())
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "stopped_small_transfer_scientific_failure_recovered_from_complete_traces",
        "artifact_role": "small balanced transfer learnability diagnostic",
        "report_recovery": {
            "original_failure": "report aggregation attempted to average a missing recovery phase",
            "experiment_rerun": False,
            "training_and_validation_complete": True,
            "candidate_checkpoint_available": False,
            "candidate_checkpoint_needed_after_scientific_failure": False,
            "aggregation_rule": "average recovery action across the seven validation cells that actually contained recovery decisions; all maintenance metrics remain nine-cell equal means",
        },
        "objective": "recover when needed, then preserve patient contribution while reducing robot substitution",
        "network_updates": len(updates),
        "update_index_range": [min(update_indices), max(update_indices)],
        "baseline_equal_cell_means": before,
        "baseline_metric_coverage_cells": before_coverage,
        "candidate_equal_cell_means": after,
        "candidate_metric_coverage_cells": after_coverage,
        "paired_cell_differences": paired,
        "physical_integrity": physical_integrity,
        "integrity_gates": integrity,
        "scientific_gates": scientific,
        "all_passed": passed,
        "model_retained_for_deployment": False,
        "next_step": "stop; do not increase budget or modify reward, entropy, patient, F, threshold, or network under this contract",
    }
    write_json(REPORT, report)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest.update(
        {
            "status": report["status"],
            "report_recovered_at": report["created_at"],
            "report": str(REPORT.resolve()),
            "experiment_rerun_for_report_recovery": False,
            "model_retained_for_deployment": False,
        }
    )
    write_json(MANIFEST, manifest)

    files = [path for path in RUN.rglob("*") if path.is_file() and path != INVENTORY]
    write_json(
        INVENTORY,
        {
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in sorted(files)
            ]
        },
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_passed": passed,
                "integrity": integrity,
                "scientific": scientific,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
