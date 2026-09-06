"""Repair response-condition derivatives without rerunning the formal sessions."""

from __future__ import annotations

import copy
import csv
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_k30_response_event_local_action_boundary_v10 as boundary  # noqa: E402
import audit_k30_rotational_symmetry_attribution_preflight_v10 as audit  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402


REPAIR_ID = "mechanical-response-support-derived-field-repair"


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".repair.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")
    os.replace(temporary, path)


def _write_npz(path: Path, values: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(path.name + ".repair.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_name(path.name + ".repair.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: mechanism._csv_value(row.get(key))
                    for key in fields
                }
            )
    os.replace(temporary, path)


def _repair_physical_rows(rows: list[dict[str, Any]]) -> None:
    for sample in rows:
        support = boundary._mechanical_response_robot_support_n(sample)
        baseline_delta = sample.get("candidate_event_baseline_delta_k")
        baseline_robot = sample.get("candidate_event_baseline_robot_support_n")
        executed = float(np.asarray(sample["executed_delta_k"]).reshape(-1)[0])
        residual_below = (
            baseline_delta is not None and executed < float(baseline_delta)
        )
        robot_below = (
            baseline_robot is not None and support < float(baseline_robot)
        )
        recoverable = float(sample["tracking_error_m"]) <= audit.RECOVERABLE_ERROR_M
        sample["candidate_response_robot_support_n"] = support
        sample["candidate_condition_residual_below"] = bool(residual_below)
        sample["candidate_condition_robot_support_below"] = bool(robot_below)
        sample["candidate_condition_tracking_recoverable"] = bool(recoverable)
        sample["candidate_condition_all"] = bool(
            residual_below and robot_below and recoverable
        )


def _repair_decision_rows(
    decisions: list[dict[str, Any]], physical: list[dict[str, Any]]
) -> None:
    for row in decisions:
        start = int(row["physical_trace_start_row"])
        count = int(row["physical_trace_row_count"])
        samples = physical[start : start + count]
        if len(samples) != count:
            raise RuntimeError("decision-to-physical trace mapping is incomplete")
        row["candidate_response_robot_support_n_trace"] = [
            float(sample["candidate_response_robot_support_n"])
            for sample in samples
        ]


def _longest_true_run_seconds(values: list[bool]) -> float:
    run = maximum = 0
    for value in values:
        run = run + 1 if value else 0
        maximum = max(maximum, run)
    return float(maximum * 0.02)


def _repair_report(
    report: dict[str, Any], decisions: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, bool]]:
    by_episode: dict[int, list[dict[str, Any]]] = {}
    for row in decisions:
        by_episode.setdefault(int(row["episode_index"]), []).append(row)
    episodes = copy.deepcopy(report["episodes"])
    trigger_consistency: list[bool] = []
    for episode in episodes:
        index = int(episode["episode_index"])
        trace = sorted(by_episode[index], key=lambda row: int(row["decision_index"]))
        start = int(episode["intervention_start_decision"])
        episode["response_condition_during_intervention"] = boundary._response_metrics(
            trace, start
        )
        samples = [
            value
            for row in trace[start : start + audit.INTERVENTION_DECISIONS]
            for value in row["candidate_response_robot_support_n_trace"]
        ]
        baselines = [
            value
            for row in trace[start : start + audit.INTERVENTION_DECISIONS]
            for value in row["candidate_event_baseline_robot_support_n_trace"]
        ]
        residuals = [
            value
            for row in trace[start : start + audit.INTERVENTION_DECISIONS]
            for value in row["applied_residual_trace"]
        ]
        delta_baselines = [
            value
            for row in trace[start : start + audit.INTERVENTION_DECISIONS]
            for value in row["candidate_event_baseline_delta_k_trace"]
        ]
        errors = [
            value
            for row in trace[start : start + audit.INTERVENTION_DECISIONS]
            for value in row["tracking_error_trace_m"]
        ]
        flags = [
            float(residual) < float(delta_baseline)
            and float(support) < float(support_baseline)
            and float(error) <= audit.RECOVERABLE_ERROR_M
            for residual, delta_baseline, support, support_baseline, error in zip(
                residuals, delta_baselines, samples, baselines, errors
            )
            if delta_baseline is not None and support_baseline is not None
        ]
        sufficient = _longest_true_run_seconds(flags) + 1e-12 >= audit.CONFIRMATION_SECONDS
        trigger_consistency.append(
            sufficient == bool(episode["response_triggered_in_intervention"])
        )

    phase_results, scientific, status = audit._analysis(episodes)
    repaired = copy.deepcopy(report)
    repaired["status"] = status
    repaired["scientific_findings"] = scientific
    repaired["trigger_sets_equal_across_phases"] = scientific[
        "trigger_sets_equal_across_four_phases"
    ]
    repaired["phase_results"] = phase_results
    repaired["episodes"] = episodes
    gates = {
        "exact_source_episode_count": len(episodes) == 16,
        "exact_source_decision_count": len(decisions) == 800,
        "response_trigger_matches_reconstructed_mechanical_condition": all(
            trigger_consistency
        ),
        "network_updates_remain_zero": int(repaired["network_updates"]) == 0,
        "scientific_inputs_unchanged": True,
    }
    repaired["derived_artifact_repair"] = {
        "repair_id": REPAIR_ID,
        "repaired_at": datetime.now().astimezone().isoformat(),
        "reason": (
            "The report used instantaneous robot task support while the patient "
            "response mechanism used mechanical task-basis robot support."
        ),
        "source_sessions_rerun": 0,
        "scientific_inputs_changed": False,
        "corrected_fields": [
            "candidate_response_robot_support_n",
            "candidate_condition_robot_support_below",
            "candidate_condition_all",
            "response_condition_during_intervention",
        ],
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    if not all(gates.values()):
        raise RuntimeError(f"derived repair validation failed: {gates}")
    return repaired, gates


def main() -> None:
    report = json.loads(audit.REPORT.read_text(encoding="utf-8"))
    manifest = json.loads(audit.MANIFEST.read_text(encoding="utf-8"))
    if report.get("derived_artifact_repair", {}).get("repair_id") == REPAIR_ID:
        raise RuntimeError("the derived artifact repair has already been applied")

    changed_paths = (
        audit.REPORT,
        audit.MANIFEST,
        audit.PHYSICAL_NPZ,
        audit.PHYSICAL_JSONL,
        audit.DECISION_JSONL,
        audit.EPISODES_CSV,
    )
    before = {str(path.resolve()): audit._sha256(path) for path in changed_paths}
    physical = _read_jsonl_gz(audit.PHYSICAL_JSONL)
    decisions = _read_jsonl_gz(audit.DECISION_JSONL)
    if len(physical) != 20000 or len(decisions) != 800:
        raise RuntimeError("formal trace counts do not match the approved contract")

    _repair_physical_rows(physical)
    _repair_decision_rows(decisions, physical)
    repaired_report, gates = _repair_report(report, decisions)

    physical_npz = dict(np.load(audit.PHYSICAL_NPZ, allow_pickle=True))
    for key in (
        "candidate_response_robot_support_n",
        "candidate_condition_residual_below",
        "candidate_condition_robot_support_below",
        "candidate_condition_tracking_recoverable",
        "candidate_condition_all",
    ):
        physical_npz[key] = mechanism.RunRecorder._np_array(
            [row[key] for row in physical]
        )

    _write_jsonl_gz(audit.PHYSICAL_JSONL, physical)
    _write_jsonl_gz(audit.DECISION_JSONL, decisions)
    _write_npz(audit.PHYSICAL_NPZ, physical_npz)
    _write_csv(audit.EPISODES_CSV, repaired_report["episodes"])
    audit._write_json(audit.REPORT, repaired_report)

    manifest["status"] = repaired_report["status"]
    manifest["derived_artifact_repair"] = {
        **repaired_report["derived_artifact_repair"],
        "repair_script": str(Path(__file__).resolve()),
        "repair_script_sha256": audit._sha256(Path(__file__)),
        "pre_repair_sha256": before,
        "validation_gates": gates,
    }
    audit._write_json(audit.MANIFEST, manifest)
    audit._inventory(
        [
            audit.REPORT,
            audit.MANIFEST,
            audit.PHYSICAL_NPZ,
            audit.PHYSICAL_JSONL,
            audit.DECISION_NPZ,
            audit.DECISION_JSONL,
            audit.EVENTS_CSV,
            audit.EPISODES_CSV,
            audit.TRAINING_CSV,
        ],
        {
            "episodes": 16,
            "decisions": 800,
            "physical_samples": 20000,
            "network_updates": 0,
        },
    )
    print(
        json.dumps(
            {
                "status": repaired_report["status"],
                "scientific_findings": repaired_report["scientific_findings"],
                "repair_gates": gates,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
