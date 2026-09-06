"""Repair duration-aware integrity gates using the completed saved artifact."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402


REPORT = ROOT / "reports" / "E1_K30_BALANCED_HELDOUT_CRITIC_VALIDATION.json"
EXPECTED_EPISODES = 9
EXPECTED_DECISIONS = 48
EXPECTED_PHYSICAL_SAMPLES = 1200
EXPECTED_END_SECONDS = 24.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ordered_trace_complete(episodes: list[dict]) -> bool:
    scalar_fields = (
        *base._PAPER_TRACE_FLOAT_FIELDS,
        "patient_capacity_limited_trace",
        "patient_active_torque_limited_trace",
        "task_support_basis_trace",
        "gaze_attention_state_trace",
    )
    vector_fields = (
        "endpoint_position_trace_m",
        "target_position_trace_m",
        "endpoint_velocity_trace_mps",
        "target_velocity_trace_mps",
        "task_direction_unit_trace_xy",
        "interaction_force_trace_n",
        "robot_force_vector_trace_n",
        "patient_active_force_vector_trace_n",
    )
    return bool(
        len(episodes) == EXPECTED_EPISODES
        and all(
            len(episode.get("decision_trace", [])) == EXPECTED_DECISIONS
            and [row["decision_index"] for row in episode["decision_trace"]]
            == list(range(EXPECTED_DECISIONS))
            and all(
                row["physical_sample_count"] == 25
                and all(len(row[field]) == 25 for field in scalar_fields)
                and all(
                    np.asarray(row[field]).shape == (25, 2)
                    for field in vector_fields
                )
                for row in episode["decision_trace"]
            )
            for episode in episodes
        )
    )


def main() -> int:
    if not REPORT.exists():
        raise FileNotFoundError(REPORT)
    report_hash_before = _sha256(REPORT)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report.get("scope") != "balanced held-out executed-action Critic validation; diagnostic only":
        raise RuntimeError("unexpected report scope")
    if "report_repair" in report:
        raise RuntimeError("report has already been repaired")

    episodes = report["collection"]["episodes"]
    duration_complete = bool(
        len(episodes) == EXPECTED_EPISODES
        and all(
            episode["decision_count"] == EXPECTED_DECISIONS
            and episode["physical_step_count"] == EXPECTED_PHYSICAL_SAMPLES
            and episode["finite"]
            and not episode["numerical_failure"]
            and np.isclose(
                episode["decision_trace"][-1]["end_time_seconds"],
                EXPECTED_END_SECONDS,
                rtol=0.0,
                atol=1e-12,
            )
            for episode in episodes
        )
    )
    for episode in episodes:
        episode["completed_by_contract_duration"] = bool(
            episode["decision_count"] == EXPECTED_DECISIONS
            and episode["physical_step_count"] == EXPECTED_PHYSICAL_SAMPLES
            and episode["finite"]
            and not episode["numerical_failure"]
            and np.isclose(
                episode["decision_trace"][-1]["end_time_seconds"],
                EXPECTED_END_SECONDS,
                rtol=0.0,
                atol=1e-12,
            )
        )

    gates = report["integrity_gates"]
    gates["all_episodes_complete_finite"] = duration_complete
    gates["ordered_decision_trace_complete"] = _ordered_trace_complete(episodes)
    gates["zero_network_updates"] = bool(
        report["actor_updates"] == 0
        and report["critic_updates"] == 0
        and report["alpha_updates"] == 0
        and report["frozen_parameter_hashes_before"]
        == report["frozen_parameter_hashes_after"]
    )
    gates["all_integrity_gates_passed"] = all(
        value
        for name, value in gates.items()
        if name != "all_integrity_gates_passed"
    )
    report["all_integrity_gates_passed"] = bool(
        gates["all_integrity_gates_passed"]
    )
    report["source_checkpoint_update_count"] = 875
    report["diagnostic_network_update_count"] = 0
    report["report_repair"] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "reason": (
            "replace inherited 50-decision completion checks with the approved "
            "48-decision/24-second contract and distinguish source checkpoint "
            "historical updates from zero diagnostic updates"
        ),
        "source_report_sha256_before_repair": report_hash_before,
        "repair_runner_sha256": _sha256(Path(__file__)),
        "simulation_rerun": False,
        "scientific_values_changed": False,
    }
    report["source_hashes"]["repair_runner_sha256"] = _sha256(Path(__file__))

    temporary = REPORT.with_suffix(".json.repaired.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    os.replace(temporary, REPORT)
    print(json.dumps({
        "all_integrity_gates_passed": report["all_integrity_gates_passed"],
        "failed_gates": [name for name, value in gates.items() if not value],
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
