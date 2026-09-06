"""Repair one provenance row by recollecting only scenario 4."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_dk120_nine_case_closed_loop_smoke_v10 as source  # noqa: E402
import collect_training_reference_cost_to_go_v10 as trace_tools  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402


OLD_DATASET = source.DATASET
OLD_REPORT = source.REPORT
NEW_DATASET = ROOT / "reports" / "E1_DK120_NINE_CASE_CLOSED_LOOP_SMOKE_R2.npz"
NEW_REPORT = ROOT / "reports" / "E1_DK120_NINE_CASE_CLOSED_LOOP_SMOKE_R2.json"
REPAIRED_EPISODE_INDEX = 4
PROVENANCE_FIELDS = {
    "physical_gaze_source_sequence_index",
    "physical_gaze_source_start_index",
    "physical_gaze_source_sample_index",
}


def _episode_shaped(value: np.ndarray) -> bool:
    return value.ndim >= 1 and value.shape[0] == 9


def _changed_fields(
    old_payload: dict[str, np.ndarray],
    replacement: dict[str, np.ndarray],
) -> dict[str, int]:
    result = {}
    for name, new_value in replacement.items():
        old_value = old_payload[name][REPAIRED_EPISODE_INDEX]
        changed = int(np.count_nonzero(old_value != new_value))
        if changed:
            result[name] = changed
    return result


def run() -> dict[str, Any]:
    for path in (NEW_DATASET, NEW_REPORT):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(source.CONFIG)
    with np.load(OLD_DATASET, allow_pickle=False) as payload:
        old_payload = {name: np.asarray(payload[name]) for name in payload.files}
    old_report = json.loads(OLD_REPORT.read_text(encoding="utf-8"))
    residual_grid = np.asarray(old_payload["residual_grid"], dtype=np.float64)
    scenario = pilot._training_scenarios()[REPAIRED_EPISODE_INDEX]
    replacement, replacement_summary = source._run_episode(
        config,
        scenario,
        episode_index=REPAIRED_EPISODE_INDEX,
        residual_grid=residual_grid,
    )

    changed = _changed_fields(old_payload, replacement)
    repaired_payload = {name: value.copy() for name, value in old_payload.items()}
    for name, value in replacement.items():
        if name not in repaired_payload:
            raise KeyError(f"replacement field absent from original dataset: {name}")
        if repaired_payload[name][REPAIRED_EPISODE_INDEX].shape != value.shape:
            raise ValueError(f"replacement field shape mismatch: {name}")
        repaired_payload[name][REPAIRED_EPISODE_INDEX] = value
    np.savez_compressed(NEW_DATASET, **repaired_payload)

    reused_indices = np.asarray(
        [index for index in range(9) if index != REPAIRED_EPISODE_INDEX],
        dtype=np.int64,
    )
    reused_exact = all(
        np.array_equal(
            old_payload[name][reused_indices],
            repaired_payload[name][reused_indices],
        )
        for name, value in old_payload.items()
        if _episode_shaped(value)
    )
    non_provenance_recollection_exact = all(
        np.array_equal(
            old_payload[name][REPAIRED_EPISODE_INDEX],
            replacement[name],
        )
        for name in replacement
        if name not in PROVENANCE_FIELDS
    )
    residuals = repaired_payload["commanded_residual_actions"][..., 0]
    counts = np.asarray(
        [
            np.sum(np.isclose(residuals, value, rtol=0.0, atol=1e-12))
            for value in residual_grid
        ],
        dtype=np.int64,
    )
    gaze_consistent = trace_tools._gaze_trace_is_consistent(repaired_payload)
    command_error = float(
        np.max(
            np.abs(
                repaired_payload["commanded_residual_actions"]
                - repaired_payload["executed_residual_actions"]
            )
        )
    )
    gates = {
        "current_configuration_and_contract_exact": (
            CONFIGURATION_REVISION == "V10-R20260807-03"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated"
            and config.action_profile
            == "k_coupled_d_fixed_m_dk_m080_p120"
        ),
        "only_scenario_four_recollected": (
            replacement_summary["scenario_id"] == 4
            and replacement_summary["decision_count"] == 50
            and replacement_summary["physical_step_count"] == 1250
        ),
        "eight_reused_episodes_bitwise_exact": reused_exact,
        "recollected_physics_bitwise_exact": non_provenance_recollection_exact,
        "only_emitted_gaze_provenance_changed": (
            set(changed) == PROVENANCE_FIELDS
            and all(count == 1 for count in changed.values())
        ),
        "physical_gaze_trace_consistent": bool(gaze_consistent),
        "decision_end_actions_reach_commands_at_float32_precision": (
            command_error <= 5e-8
        ),
        "all_sessions_complete_and_finite": all(
            row["decision_count"] == 50
            and row["physical_step_count"] == 1250
            and row["ended_by_time_limit"]
            and row["all_finite"]
            for row in [
                *old_report["episodes"][:REPAIRED_EPISODE_INDEX],
                replacement_summary,
                *old_report["episodes"][REPAIRED_EPISODE_INDEX + 1 :],
            ]
        ),
        "zero_robot_force_limits": int(
            np.sum(repaired_payload["robot_force_limit_counts"])
        )
        == 0,
        "aggregate_action_counts_balanced": int(np.max(counts) - np.min(counts))
        <= 1,
        "zero_network_updates": True,
    }
    summaries = [dict(row) for row in old_report["episodes"]]
    summaries[REPAIRED_EPISODE_INDEX] = replacement_summary
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "partial provenance repair of nine-case closed-loop smoke",
        "network_updates": 0,
        "reused_episode_indices": reused_indices.tolist(),
        "recollected_episode_index": REPAIRED_EPISODE_INDEX,
        "recollected_scenario_id": 4,
        "changed_fields_and_element_counts": changed,
        "maximum_command_roundoff": command_error,
        "dataset": str(NEW_DATASET.resolve()),
        "dataset_sha256": source._sha256(NEW_DATASET),
        "source_dataset": str(OLD_DATASET.resolve()),
        "source_dataset_sha256": source._sha256(OLD_DATASET),
        "source_report": str(OLD_REPORT.resolve()),
        "source_report_sha256": source._sha256(OLD_REPORT),
        "residual_grid": residual_grid.tolist(),
        "action_counts": {
            str(float(value)): int(count)
            for value, count in zip(residual_grid, counts, strict=True)
        },
        "action_summary": source._action_summary(
            residuals,
            repaired_payload["tracking_costs_m_s"],
            repaired_payload["robot_force_impulse_n_s"],
            repaired_payload["abilities"],
            residual_grid,
        ),
        "episodes": summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "formal_collection_authorized": bool(all(gates.values())),
        "interpretation_boundary": old_report["interpretation_boundary"],
        "source_hashes": {
            str(path.resolve()): source._sha256(path)
            for path in (
                source.CONFIG,
                Path(__file__),
                Path(source.__file__),
                ROOT
                / "src"
                / "v10_candidates"
                / "action_conditioned_patient.py",
                ROOT / "src" / "v10_bridge" / "action_contract.py",
                ROOT / "assets" / "gaze_error_sequences_25hz.npz",
            )
        },
    }
    NEW_REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "report": str(NEW_REPORT),
                "dataset": str(NEW_DATASET),
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name for name, value in report["gates"].items() if not value
                ],
                "reused_episode_indices": report["reused_episode_indices"],
                "recollected_scenario_id": report["recollected_scenario_id"],
                "changed_fields_and_element_counts": report[
                    "changed_fields_and_element_counts"
                ],
                "maximum_command_roundoff": report[
                    "maximum_command_roundoff"
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
