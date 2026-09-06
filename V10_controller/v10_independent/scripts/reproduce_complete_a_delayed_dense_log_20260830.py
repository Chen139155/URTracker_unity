"""Reproduce the complete-A delayed visual-history adaptation with dense logs.

This review script does not overwrite the accepted complete-A artifact. It
reuses the accepted causal-A checkpoint, the same delayed-feasibility source
data, the same replay construction, the same seed, and the same learner update
path as the accepted run. The only added output is a per-update CSV log for
paper-figure review.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import train_v10_10hz_complete_a_on_frozen_b as complete
import train_v10_gaze_delayed_feasibility_small_a as delayed
from v10_bridge.action_contract import ActionContract
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates
from v10_env.approved_simulation import assert_approved_simulation_config


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED_A_ROOT = ROOT / "reports" / "V10_10HZ_COMPLETE_A_ON_FINAL_B_20260815"
ACCEPTED_DELAYED_REPORT = ACCEPTED_A_ROOT / "delayed_training" / "training_report.json"
ACCEPTED_CAUSAL_A = ACCEPTED_A_ROOT / "causal_training" / "paired_gaze_causal_small_a.checkpoint.pt"
ACCEPTED_CAUSAL_REPORT = ACCEPTED_A_ROOT / "causal_training" / "training_report.json"
OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_COMPLETE_A_DELAYED_DENSE_REPRO_20260830"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _configure_complete_context() -> None:
    delayed.CONTRACT = complete.CONTRACT
    complete._configure_complete_delayed_source()
    delayed.CURRENT_A = ACCEPTED_CAUSAL_A
    delayed.CURRENT_A_REPORT = ACCEPTED_CAUSAL_REPORT
    delayed.CHECKPOINT_FILENAME = "complete_A_gaze_paths_dense_repro.checkpoint.pt"
    delayed.CONDITION_NAME = "A_complete_on_accepted_frozen_B_dense_log_reproduction"
    delayed.SCOPE_NAME = "complete A visual-history path dense-log reproduction"


def _old_snapshot_map() -> dict[int, dict[str, float]]:
    report = json.loads(ACCEPTED_DELAYED_REPORT.read_text(encoding="utf-8"))
    return {
        int(row["update"]): {
            "loss": float(row["loss"]),
            "absolute_error_mean": float(row["absolute_error_mean"]),
            "twin_gap_mean": float(row["twin_gap_mean"]),
        }
        for row in report["training"]["snapshots"]
    }


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError("dense reproduction requires the same CUDA training path")

    _configure_complete_context()
    source_report = json.loads((delayed.SOURCE / "report.json").read_text(encoding="utf-8"))
    current_report = json.loads(delayed.CURRENT_A_REPORT.read_text(encoding="utf-8"))
    current_checkpoint = torch.load(delayed.CURRENT_A, map_location="cpu", weights_only=False)
    b_path = Path(current_checkpoint["base_B_checkpoint"])
    b_hash_before = delayed._sha256(b_path)
    a_hash_before = delayed._sha256(delayed.CURRENT_A)
    b_checkpoint = torch.load(b_path, map_location="cpu", weights_only=False)

    config = delayed.legacy72.approved_simulation_config("A")
    simulation_config = assert_approved_simulation_config(config, "A")
    action_contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    replay, reconstruction = delayed.reconstruct_delayed_replay(
        source_report, action_contract
    )
    counts = reconstruction["target_counts_by_cell"]
    preflight = {
        "approved_contract_present": delayed.CONTRACT.is_file(),
        "current_causal_A_training_integrity_passed": bool(current_report["all_passed"]),
        "exact_declared_complete_source_sessions": (
            len(source_report["sessions"]) == delayed.EXPECTED_SESSIONS
        ),
        "exact_declared_complete_four_second_targets": (
            len(replay) == delayed.EXPECTED_TRANSITIONS
        ),
        "six_equal_cells": (
            len(counts) == 6
            and set(counts.values()) == {delayed.EXPECTED_PER_CELL}
        ),
        "both_target_signs_in_every_cell": all(
            reconstruction["feasible_counts_by_cell"][cell] > 0
            and reconstruction["infeasible_counts_by_cell"][cell] > 0
            for cell in counts
        ),
        "broad_continuous_action_support_in_every_cell": all(
            value >= 70
            for value in reconstruction["action_bin_counts_by_cell"].values()
        ),
        "no_ability_branch_or_future_network_input": not bool(
            reconstruction["network_receives_ability_branch_or_future"]
        ),
        "B_checkpoint_hash_matches_current_A": (
            b_hash_before == current_checkpoint["base_B_checkpoint_sha256"]
        ),
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError(f"dense delayed reproduction preflight failed: {preflight}")

    output.mkdir(parents=True)
    _write_json(
        output / "preflight.json",
        {
            "scope": "dense-log reproduction preflight",
            "source_run": str(ACCEPTED_DELAYED_REPORT.resolve()),
            "reconstruction": reconstruction,
            "gates": preflight,
            "all_passed": all(preflight.values()),
        },
    )

    learner = delayed.DeviceDelayedFeasibleGazeTaskFirstSAC(
        base_training_state=b_checkpoint["learner"],
        action_contract=action_contract,
        seed=delayed.legacy72.TRAIN_SEED,
        gamma=float(delayed.common.TIMING.learner_gamma)
        ** delayed.DELAYED_HORIZON_STEPS,
        hidden_dim=48,
        adapter_hidden_dim=32,
        delayed_hidden_dim=32,
        device="cuda",
    )
    learner.load_causal_state(current_checkpoint["learner"])
    parent_before = copy.deepcopy(learner.frozen_parent_states())

    dense_rows: list[dict[str, Any]] = []
    retained_snapshots: list[dict[str, Any]] = []
    expected_updates_per_pass = delayed.EXPECTED_PER_CELL // delayed.PER_CELL
    expected_updates = delayed.PASSES * expected_updates_per_pass
    started = time.perf_counter()
    update_index = 0
    for pass_index in range(delayed.PASSES):
        replay.reset_pass()
        while not replay.pass_empty():
            update_index += 1
            result = learner.update_delayed_feasibility(
                replay.sample_pass_batch(delayed.PER_CELL)
            )
            if not result.all_finite:
                raise RuntimeError("dense delayed reproduction produced a non-finite update")
            row = {"pass": pass_index + 1, "update": update_index, **result.__dict__}
            dense_rows.append(row)
            if update_index in (1, expected_updates_per_pass, expected_updates):
                retained_snapshots.append(row)

    elapsed = time.perf_counter() - started
    parent_after = learner.frozen_parent_states()
    exposure = replay.exposure[: len(replay)]
    training_gates = {
        "exact_declared_updates": update_index == expected_updates,
        "every_transition_exposed_exactly_twice": bool(np.all(exposure == delayed.PASSES)),
        "all_frozen_B_and_causal_A_tensors_unchanged": delayed._states_equal(
            parent_before, parent_after
        ),
        "B_checkpoint_hash_unchanged": delayed._sha256(b_path) == b_hash_before,
        "causal_A_checkpoint_hash_unchanged": (
            delayed._sha256(delayed.CURRENT_A) == a_hash_before
        ),
    }
    assert_patient_specific_primary_gates(training_gates)
    if not all(training_gates.values()):
        raise RuntimeError(f"dense delayed training integrity failed: {training_gates}")

    checkpoint_path = output / delayed.CHECKPOINT_FILENAME
    torch.save(
        {
            "condition": delayed.CONDITION_NAME,
            "project": "V10",
            "observation_dim": 13,
            "base_B_checkpoint": str(b_path.resolve()),
            "base_B_checkpoint_sha256": b_hash_before,
            "base_causal_A_checkpoint": str(delayed.CURRENT_A.resolve()),
            "base_causal_A_checkpoint_sha256": a_hash_before,
            "simulation_config": simulation_config["effective"],
            "learner": learner.state_dict(),
            "passes": delayed.PASSES,
            "training_seed": delayed.legacy72.TRAIN_SEED,
        },
        checkpoint_path,
    )

    dense_csv = output / "dense_update_log.csv"
    fieldnames = [
        "pass",
        "update",
        "loss",
        "prediction_mean",
        "target_mean",
        "absolute_error_mean",
        "twin_gap_mean",
        "all_finite",
    ]
    with dense_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in dense_rows:
            writer.writerow({name: row[name] for name in fieldnames})

    old = _old_snapshot_map()
    reproduction_checks: dict[str, Any] = {}
    max_abs_difference = 0.0
    for row in retained_snapshots:
        update = int(row["update"])
        diffs = {
            key: abs(float(row[key]) - old[update][key])
            for key in ("loss", "absolute_error_mean", "twin_gap_mean")
        }
        max_abs_difference = max(max_abs_difference, *diffs.values())
        reproduction_checks[str(update)] = {
            "new": {
                key: float(row[key])
                for key in ("loss", "absolute_error_mean", "twin_gap_mean")
            },
            "accepted": old[update],
            "absolute_difference": diffs,
        }

    report = {
        "scope": delayed.SCOPE_NAME,
        "source_accepted_report": str(ACCEPTED_DELAYED_REPORT.resolve()),
        "dense_update_log": str(dense_csv.resolve()),
        "contract": str(delayed.CONTRACT.resolve()),
        "simulation_config": simulation_config,
        "source_report": str((delayed.SOURCE / "report.json").resolve()),
        "source_report_sha256": delayed._sha256(delayed.SOURCE / "report.json"),
        "base_B_checkpoint": str(b_path.resolve()),
        "base_B_checkpoint_sha256": b_hash_before,
        "base_causal_A_checkpoint": str(delayed.CURRENT_A.resolve()),
        "base_causal_A_checkpoint_sha256": a_hash_before,
        "reconstruction": reconstruction,
        "preflight": preflight,
        "training": {
            "device": "cuda",
            "passes": delayed.PASSES,
            "per_cell_batch": delayed.PER_CELL,
            "updates_per_pass": expected_updates_per_pass,
            "total_updates": update_index,
            "elapsed_seconds": elapsed,
            "exposure_minimum": int(exposure.min()),
            "exposure_median": float(np.median(exposure)),
            "exposure_maximum": int(exposure.max()),
            "retained_snapshots": retained_snapshots,
            "dense_log_rows": len(dense_rows),
        },
        "training_gates": training_gates,
        "reproduction_checks_against_accepted_snapshots": reproduction_checks,
        "max_abs_difference_against_accepted_snapshots": max_abs_difference,
        "accepted_snapshots_reproduced_exactly": max_abs_difference == 0.0,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": delayed._sha256(checkpoint_path),
        "all_passed": all(preflight.values()) and all(training_gates.values()),
        "figure_use_note": (
            "Use dense_update_log.csv for the visual-history adaptation panel. "
            "The accepted 1/420/840 snapshots are reproduced and should be "
            "reported as a reproduction check, not as an additional experiment."
        ),
    }
    _write_json(output / "dense_reproduction_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "all_passed": report["all_passed"],
                "dense_update_log": report["dense_update_log"],
                "total_updates": report["training"]["total_updates"],
                "max_abs_difference_against_accepted_snapshots": report[
                    "max_abs_difference_against_accepted_snapshots"
                ],
                "accepted_snapshots_reproduced_exactly": report[
                    "accepted_snapshots_reproduced_exactly"
                ],
                "checkpoint": report["checkpoint"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
