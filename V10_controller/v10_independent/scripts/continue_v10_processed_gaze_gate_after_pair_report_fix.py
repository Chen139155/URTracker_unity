"""Repair the pair-level report from retained sessions, then run timing gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_v10_processed_gaze_delayed_feasibility_small_a as current  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


OUTPUT_DEFAULT = current.OUTPUT_DEFAULT


def run(output: Path) -> dict:
    current._configure_base()
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report["timing_gate"].get("not_run", False):
        raise RuntimeError("timing gate was already executed; repair continuation refused")

    sessions = {
        (row["context"], float(row["ability"]), row["branch"]): row
        for row in report["balanced_gate"]["sessions"]
    }
    shards = {key: Path(value["shard"]) for key, value in sessions.items()}
    participation = []
    for context, ability, branch in sorted(sessions):
        if branch != "challenge_responsive":
            continue
        responsive = current.base._rows(shards[(context, ability, branch)])
        persistent = current.base._rows(
            shards[(context, ability, "persistent_low")]
        )
        onset = float(
            sessions[(context, ability, branch)]["registered_onset_seconds"]
        )
        pair = current._pair_result(responsive, persistent, onset)
        sessions[(context, ability, branch)]["participation_pair_result"] = pair
        participation.append(pair)

    balanced = report["balanced_gate"]
    balanced["sessions"] = list(sessions.values())
    balanced["participation_routes"] = [
        value["continuation"]["route"] for value in participation
    ]
    balanced["gates"]["all_participation_pairs_equal_before_response"] = all(
        value["paths_equal_before_response"] for value in participation
    )
    balanced["gates"]["all_participation_pairs_task_consistent"] = all(
        value["passed"] for value in participation
    )
    balanced["gates"]["at_least_one_consequence_dependent_continuation"] = any(
        value["consequence_dependent_continuation"] for value in participation
    )
    balanced["all_passed"] = all(balanced["gates"].values())
    assert_patient_specific_primary_gates(balanced["gates"])
    if not balanced["all_passed"]:
        raise RuntimeError("corrected retained-session balanced gate still failed")

    learner, _, b_path, causal_path = current.base._learner()
    b_hash = current.base._sha256(b_path)
    causal_hash = current.base._sha256(causal_path)
    delayed_hash = current.base._sha256(current.TRAINED)
    timing = current.base._timing_gate(learner, output, shards)
    frozen = {
        "B_unchanged": current.base._sha256(b_path) == b_hash,
        "causal_A_unchanged": current.base._sha256(causal_path) == causal_hash,
        "delayed_checkpoint_unchanged": (
            current.base._sha256(current.TRAINED) == delayed_hash
        ),
    }
    gates = {
        "balanced_gate_passed": bool(balanced["all_passed"]),
        "timing_gate_passed": bool(timing["all_passed"]),
        **frozen,
    }
    assert_patient_specific_primary_gates(gates)
    report["timing_gate"] = timing
    report["frozen_hashes"] = frozen
    report["gates"] = gates
    report["all_passed"] = all(gates.values())
    report["stop_decision"] = (
        "eligible_to_prepare_complete_A_training"
        if report["all_passed"]
        else "stop_before_complete_A_training"
    )
    report["report_repair"] = {
        "reason": (
            "pair gate compared pre-hold B target with post-hold requested action"
        ),
        "balanced_sessions_rerun": 0,
        "network_updates": 0,
        "corrected_layer": "decision-level B_fallback_used",
    }
    backup = output / "report_before_pair_level_fix.json"
    backup.write_text(
        report_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "balanced_routes": report["balanced_gate"]["participation_routes"],
                "balanced_gates": report["balanced_gate"]["gates"],
                "timing_gate": report["timing_gate"],
                "gates": report["gates"],
                "all_passed": report["all_passed"],
                "stop_decision": report["stop_decision"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

