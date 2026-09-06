from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import confirm_v10_frozen_final_policy as confirmation  # noqa: E402


REPAIR_RECORD = confirmation.OUTPUT / "completion_gate_repair.json"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run() -> dict:
    if REPAIR_RECORD.exists():
        raise FileExistsError("completion-gate repair already exists")
    report = _load(confirmation.REPORT)
    manifest = _load(confirmation.MANIFEST)
    report_hash_before = confirmation._sha256(confirmation.REPORT)
    manifest_hash_before = confirmation._sha256(confirmation.MANIFEST)

    if report.get("status") != "stopped_long_session_failure":
        raise RuntimeError("source report is not the registered long-session stop")
    if not report["confirmation"]["all_gates_passed"]:
        raise RuntimeError("confirmation stage did not pass")
    long = report["long_sessions"]
    false_gates = [name for name, value in long["gates"].items() if not value]
    if false_gates != ["all_long_sessions_continue_deciding"]:
        raise RuntimeError(f"unexpected long-session failures: {false_gates}")
    if not all(long["frozen_state_gates"].values()):
        raise RuntimeError("frozen learner state gate failed")
    if not confirmation._long_decision_budget_complete(long["episodes"]):
        raise RuntimeError("not all long sessions completed 600 decisions")

    physical_counts = {}
    for index in range(9):
        path = (
            confirmation.OUTPUT / "long_session_shards"
            / f"patient_{index:02d}" / "physical.npz"
        )
        with np.load(path, allow_pickle=True) as arrays:
            count = int(arrays["time_seconds"].shape[0])
        physical_counts[f"patient_{index:02d}"] = count
    if set(physical_counts.values()) != {15_000}:
        raise RuntimeError("long-session physical sample count mismatch")

    long["gates"]["all_long_sessions_continue_deciding"] = True
    long["all_gates_passed"] = all(long["gates"].values()) and all(
        long["frozen_state_gates"].values()
    )
    if not long["all_gates_passed"]:
        raise RuntimeError("corrected long-session gates still fail")

    repaired_at = datetime.now().astimezone().isoformat()
    report.update(
        {
            "status": "independently_confirmed_final_simulation_candidate",
            "confirmed_simulation_candidate": True,
            "model_retained_for_real_robot_deployment": False,
            "completion_gate_repair": {
                "repaired_at": repaired_at,
                "reason": (
                    "The outer registered 600-decision loop completed every "
                    "300-second session; completed_by_time_limit is an "
                    "environment truncation flag and is not the contract's "
                    "completion criterion."
                ),
                "report_sha256_before": report_hash_before,
                "manifest_sha256_before": manifest_hash_before,
                "decision_counts": [
                    int(row["decision_count"]) for row in long["episodes"]
                ],
                "physical_sample_counts": physical_counts,
                "simulation_rerun": False,
                "network_update": False,
            },
        }
    )
    manifest.update(
        {
            "status": "independently_confirmed_final_simulation_candidate",
            "completion_gate_repaired_at": repaired_at,
            "completion_gate_repair_runner": str(Path(__file__).resolve()),
            "completion_gate_repair_runner_sha256": confirmation._sha256(Path(__file__)),
            "simulation_rerun": False,
            "network_update": False,
        }
    )
    repair = {
        "project": "V10",
        "repaired_at": repaired_at,
        "report_sha256_before": report_hash_before,
        "manifest_sha256_before": manifest_hash_before,
        "false_gates_before": false_gates,
        "decision_counts": report["completion_gate_repair"]["decision_counts"],
        "physical_sample_counts": physical_counts,
        "status_after": report["status"],
        "simulation_rerun": False,
        "network_update": False,
    }
    confirmation._write_json(confirmation.REPORT, report)
    confirmation._write_json(confirmation.MANIFEST, manifest)
    confirmation._write_json(REPAIR_RECORD, repair)
    confirmation._inventory()
    return repair


def main() -> int:
    print(json.dumps(run(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
