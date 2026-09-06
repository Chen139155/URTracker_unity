"""Repair E2 phase attribution from persisted traces without rerunning anything."""

from __future__ import annotations

from datetime import datetime
import gzip
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_k30_k60_fresh_initialization_existing_replay_v10 as fresh  # noqa: E402


def load_rows(path: Path) -> list[dict[str, object]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main() -> None:
    old_rows = load_rows(fresh.R3_ROOT / "post_validation" / "decision.jsonl.gz")
    new_rows = load_rows(fresh.OUTPUT / "post_validation" / "decision.jsonl.gz")
    old_phase = fresh.phase_equal_cell_metrics(old_rows)
    new_phase = fresh.phase_equal_cell_metrics(new_rows)
    old_maintenance = old_phase["maintenance"]
    new_maintenance = new_phase["maintenance"]

    report = json.loads(fresh.REPORT.read_text(encoding="utf-8"))
    report["report_recovery"] = {
        "reason": "the original gate classified actions by post-action error and mixed successful recovery actions into maintenance",
        "method": "recomputed exclusively from persisted decision traces; no simulation, interaction, or network update rerun",
        "repaired_at": datetime.now().astimezone().isoformat(),
    }
    report["old_r3_phase_equal_cell_metrics"] = old_phase
    report["fresh_phase_equal_cell_metrics"] = new_phase
    report["scientific_gates"] = {
        "all_nine_cells_recover": report["scientific_gates"]["all_nine_cells_recover"],
        "recovery_action_exceeds_maintenance_action": new_phase["recovery"][
            "mean_residual"
        ]
        > new_maintenance["mean_residual"],
        "maintenance_residual_below_r3_failed_candidate": new_maintenance[
            "mean_residual"
        ]
        < old_maintenance["mean_residual"],
        "maintenance_upper_fraction_not_above_r3_failed_candidate": new_maintenance[
            "exact_upper_fraction"
        ]
        <= old_maintenance["exact_upper_fraction"],
        "patient_support_not_below_r3_failed_candidate": new_maintenance[
            "patient_support_mean_n"
        ]
        >= old_maintenance["patient_support_mean_n"],
        "patient_positive_power_not_below_r3_failed_candidate": new_maintenance[
            "patient_positive_power_mean_w"
        ]
        >= old_maintenance["patient_positive_power_mean_w"],
        "robot_support_not_above_r3_failed_candidate": new_maintenance[
            "robot_support_mean_n"
        ]
        <= old_maintenance["robot_support_mean_n"],
    }
    report["all_passed"] = all(report["integrity_gates"].values()) and all(
        report["scientific_gates"].values()
    )
    report["status"] = (
        "fresh_initialization_small_test_passed_no_checkpoint"
        if report["all_passed"]
        else "stopped_fresh_initialization_small_test_failure"
    )
    report["model_retained_for_deployment"] = False
    fresh.write_json(fresh.REPORT, report)

    manifest = json.loads(fresh.MANIFEST.read_text(encoding="utf-8"))
    manifest.update(
        {
            "status": report["status"],
            "all_passed": report["all_passed"],
            "phase_attribution_repaired_from_existing_trace": True,
            "model_retained_for_deployment": False,
        }
    )
    fresh.write_json(fresh.MANIFEST, manifest)
    fresh.inventory()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
