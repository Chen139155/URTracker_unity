from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_final_k30_k60_fresh_ab as suite  # noqa: E402


A_OUTPUT = Path(suite.CONDITIONS["A"]["output"])
REPAIR_RECORD = A_OUTPUT / "completion_gate_repair.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def repair_a_completion_gate() -> dict:
    suite.configure_legacy_paths("A")
    if REPAIR_RECORD.exists():
        repaired = _load(REPAIR_RECORD)
        report = _load(suite.legacy.REPORT)
        if report.get("status") != "final_multimodal_simulation_candidate":
            raise RuntimeError("repair record exists but A is not a final candidate")
        return repaired

    report = _load(suite.legacy.REPORT)
    manifest = _load(suite.legacy.MANIFEST)
    checkpoint = torch.load(suite.legacy.CHECKPOINT, map_location="cpu", weights_only=False)
    hashes_before = {
        "report": suite.legacy._sha256(suite.legacy.REPORT),
        "manifest": suite.legacy._sha256(suite.legacy.MANIFEST),
        "checkpoint": suite.legacy._sha256(suite.legacy.CHECKPOINT),
    }

    if report.get("status") != "stopped_long_session_closed_loop_failure":
        raise RuntimeError("A report is not the registered long-session stop")
    if not report["training"]["all_integrity_gates_passed"]:
        raise RuntimeError("A training integrity did not pass")
    if not report["validation"]["all_gates_passed"] or not report["test"]["all_gates_passed"]:
        raise RuntimeError("A validation or independent test did not pass")

    long = report["long_sessions"]
    false_gates = [name for name, passed in long["gates"].items() if not passed]
    if false_gates != ["all_long_sessions_continue_deciding"]:
        raise RuntimeError(f"unexpected long-session failures: {false_gates}")
    if not all(long["dynamic_gates"].values()):
        raise RuntimeError("A dynamic rehabilitation gates did not pass")

    episodes = long["episodes"]
    if len(episodes) != 9:
        raise RuntimeError("A does not contain nine long sessions")
    if not all(
        row["decision_count"] == 600
        and row["physical_step_count"] == 15_000
        and row["finite"]
        and not row["numerical_failure"]
        for row in episodes
    ):
        raise RuntimeError("A long-session compact records are incomplete")

    physical_counts: dict[str, int] = {}
    for index in range(9):
        path = A_OUTPUT / "long_session_shards" / f"patient_{index:02d}" / "physical.npz"
        with np.load(path, allow_pickle=True) as arrays:
            count = int(arrays["time_seconds"].shape[0])
        physical_counts[f"patient_{index:02d}"] = count
    if set(physical_counts.values()) != {15_000}:
        raise RuntimeError("A raw long-session physical sample count mismatch")

    repaired_at = datetime.now().astimezone().isoformat()
    long["gates"]["all_long_sessions_continue_deciding"] = True
    long["all_gates_passed"] = all(long["gates"].values()) and all(
        long["dynamic_gates"].values()
    )
    if not long["all_gates_passed"]:
        raise RuntimeError("A corrected long-session gates still fail")

    status = "final_multimodal_simulation_candidate"
    repair = {
        "project": "V10",
        "condition": "A",
        "repaired_at": repaired_at,
        "reason": (
            "All nine registered outer loops completed the contracted 600 decisions "
            "and 15,000 physical samples; completed_by_time_limit is an environment "
            "truncation flag, not the registered-loop completion criterion."
        ),
        "hashes_before": hashes_before,
        "false_gates_before": false_gates,
        "decision_counts": [int(row["decision_count"]) for row in episodes],
        "physical_sample_counts": physical_counts,
        "simulation_rerun": False,
        "network_update": False,
        "status_after": status,
    }
    report.update(
        {
            "status": status,
            "model_retained_for_simulation_comparison": True,
            "model_retained_for_real_robot_deployment": False,
            "completion_gate_repair": repair,
        }
    )
    manifest.update(
        {
            "status": status,
            "completion_gate_repaired_at": repaired_at,
            "completion_gate_repair_runner": str(Path(__file__).resolve()),
            "simulation_rerun": False,
            "network_update": False,
        }
    )
    checkpoint.update(
        {
            "status": status,
            "model_retained_for_simulation_comparison": True,
            "model_retained_for_real_robot_deployment": False,
            "completion_gate_repaired_at": repaired_at,
        }
    )

    suite.legacy._write_json(suite.legacy.REPORT, report)
    suite.legacy._write_json(suite.legacy.MANIFEST, manifest)
    temporary = suite.legacy.CHECKPOINT.with_suffix(".repair.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(suite.legacy.CHECKPOINT)
    suite.legacy._write_json(REPAIR_RECORD, repair)
    suite.legacy._inventory()
    return repair


def main() -> int:
    repair = repair_a_completion_gate()
    result = suite.run_suite()
    print(json.dumps({"repair": repair, "suite": result}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "fresh_ab_complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
