"""One-grid closed-loop counterfactual for the unresolved source60 event.

This is a zero-learning audit.  It reuses the persisted corrected-B baseline,
forces only the registered 18.8 s decision from delta_k=-0.725 to -0.8, and
then returns control to the unchanged B policy and existing reduction hold.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_env.approved_simulation import (  # noqa: E402
    assert_approved_simulation_config,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


EVENT_ID = "test_source60_start1097_ability080_episode14"
FORCED_DECISION_INDEX = 188
EXPECTED_BASE_RESIDUAL = -0.725
FORCED_RESIDUAL = -0.8
WINDOW_SECONDS = 4.0
CHECKPOINT = (
    ROOT
    / "reports"
    / "V10_10HZ_CONFIG_CORRECTED_SMALL_AB_20260814"
    / "B"
    / "small_policy.checkpoint.pt"
)
REGISTRATION = (
    ROOT
    / "reports"
    / "E10_V10_10HZ_ABILITY_STRATIFIED_FROZEN_20260813"
    / "registration.json"
)
BASELINE_REPORT = (
    ROOT
    / "reports"
    / "V10_10HZ_CONFIG_CORRECTED_HEADROOM_A_GATE_20260814"
    / "report.json"
)
BASELINE_SHARD = BASELINE_REPORT.parent / (
    "source_60_test_source60_start1097_ability080_episode14"
    "__current_B_responsive"
)
OUTPUT_DEFAULT = (
    ROOT
    / "reports"
    / "V10_10HZ_SOURCE60_START1097_ONE_GRID_COUNTERFACTUAL_20260814"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _load_decisions(shard: Path) -> list[dict[str, Any]]:
    with gzip.open(shard / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _event() -> dict[str, Any]:
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    matches = [row for row in registration["events"] if row["event_id"] == EVENT_ID]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one registered event {EVENT_ID}")
    event = matches[0]
    if not (
        int(event["source_index"]) == 60
        and int(event["source_start_index"]) == 1097
        and np.isclose(float(event["ability"]), 0.8)
        and np.isclose(float(event["event_onset_seconds"]), 18.8)
        and event["event_start_mode"] == "therapy"
    ):
        raise RuntimeError("registered event no longer matches the frozen audit target")
    return event


class OneGridCounterfactualLearner:
    """Override exactly one registered B decision, then pass through forever."""

    def __init__(
        self,
        learner: Any,
        action_contract: ActionContract,
        *,
        decision_index: int = FORCED_DECISION_INDEX,
        expected_base_residual: float = EXPECTED_BASE_RESIDUAL,
        forced_residual: float = FORCED_RESIDUAL,
    ) -> None:
        self.learner = learner
        self.action_contract = action_contract
        self.decision_index = int(decision_index)
        self.expected_base_residual = float(expected_base_residual)
        self.forced_residual = float(forced_residual)
        self.call_count = 0
        self.override_records: list[dict[str, Any]] = []

    def decide(self, *args: Any, **kwargs: Any):
        decision = self.learner.decide(*args, **kwargs)
        index = self.call_count
        self.call_count += 1
        if index != self.decision_index:
            return decision
        mode = kwargs.get("mode")
        if mode is not TaskMode.THERAPY:
            raise RuntimeError(
                f"counterfactual decision {index} was not in therapy mode: {mode}"
            )
        if not np.isclose(
            float(decision.selected_residual_target),
            self.expected_base_residual,
            rtol=0.0,
            atol=1e-9,
        ):
            raise RuntimeError(
                "counterfactual base action changed: "
                f"expected {self.expected_base_residual}, got "
                f"{decision.selected_residual_target}"
            )
        normalized = float(
            self.action_contract.residual_to_normalized([self.forced_residual])[0]
        )
        self.override_records.append(
            {
                "decision_index": index,
                "mode": mode.value,
                "original_selection_branch": decision.selection_branch,
                "original_selected_residual": float(decision.selected_residual_target),
                "forced_selected_residual": self.forced_residual,
                "forced_selected_normalized": normalized,
            }
        )
        return replace(
            decision,
            selected_normalized_target=normalized,
            selected_residual_target=self.forced_residual,
            selection_branch="registered_one_grid_counterfactual",
        )


def _window_summary(
    rows: list[dict[str, Any]], onset: float, seconds: float = WINDOW_SECONDS
) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if onset <= float(row["start_time_seconds"]) < onset + seconds - 1e-12
    ]
    if len(selected) != int(round(seconds / common.TIMING.decision_seconds)):
        raise RuntimeError("counterfactual comparison window is incomplete")
    errors = np.concatenate(
        [np.asarray(row["tracking_error_trace_m"], dtype=float) for row in selected]
    )
    endpoint_speeds = np.concatenate(
        [
            np.linalg.norm(np.asarray(row["endpoint_velocity_trace_mps"], dtype=float), axis=1)
            for row in selected
        ]
    )
    patient_impulse = float(
        sum(float(row["block_patient_active_task_support_impulse_n_s"]) for row in selected)
    )
    robot_impulse = float(
        sum(float(row["block_robot_task_support_impulse_n_s"]) for row in selected)
    )
    denominator = patient_impulse + robot_impulse
    response_times = []
    for row in selected:
        times = np.linspace(
            float(row["start_time_seconds"]) + 0.02,
            float(row["end_time_seconds"]),
            len(row["candidate_response_triggered_trace"]),
        )
        response_times.extend(
            float(t)
            for t, flag in zip(times, row["candidate_response_triggered_trace"])
            if bool(flag)
        )
    return {
        "decision_count": len(selected),
        "requested_delta_k": [float(row["requested_delta_k"]) for row in selected],
        "selection_mode": [str(row["selection_mode"]) for row in selected],
        "reduction_hold_status": [
            str(row["reduction_hold_status"]) for row in selected
        ],
        "tracking_error_m": {
            "median": float(np.median(errors)),
            "maximum": float(np.max(errors)),
            "fraction_above_20mm": float(np.mean(errors > 0.020)),
        },
        "patient_task_support_impulse_n_s": patient_impulse,
        "patient_positive_work_j": float(
            sum(float(row["block_patient_active_task_positive_work_j"]) for row in selected)
        ),
        "robot_task_support_impulse_n_s": robot_impulse,
        "robot_positive_work_j": float(
            sum(float(row["block_robot_task_positive_work_j"]) for row in selected)
        ),
        "patient_support_share": (
            None if denominator <= 0.0 else float(patient_impulse / denominator)
        ),
        "endpoint_speed_mps": {
            "median": float(np.median(endpoint_speeds)),
            "maximum": float(np.max(endpoint_speeds)),
        },
        "robot_force_limit_count": int(
            sum(int(row["robot_force_limit_count"]) for row in selected)
        ),
        "patient_response_triggered": bool(response_times),
        "first_patient_response_seconds": min(response_times) if response_times else None,
        "all_finite": bool(
            np.isfinite(errors).all()
            and np.isfinite(endpoint_speeds).all()
            and np.isfinite(
                [
                    patient_impulse,
                    robot_impulse,
                    sum(float(row["block_patient_active_task_positive_work_j"]) for row in selected),
                    sum(float(row["block_robot_task_positive_work_j"]) for row in selected),
                ]
            ).all()
        ),
    }


def _differences(counterfactual: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    def delta(key: str) -> float:
        return float(counterfactual[key]) - float(baseline[key])

    return {
        "tracking_median_error_m": (
            counterfactual["tracking_error_m"]["median"]
            - baseline["tracking_error_m"]["median"]
        ),
        "tracking_maximum_error_m": (
            counterfactual["tracking_error_m"]["maximum"]
            - baseline["tracking_error_m"]["maximum"]
        ),
        "fraction_above_20mm": (
            counterfactual["tracking_error_m"]["fraction_above_20mm"]
            - baseline["tracking_error_m"]["fraction_above_20mm"]
        ),
        "patient_task_support_impulse_n_s": delta(
            "patient_task_support_impulse_n_s"
        ),
        "patient_positive_work_j": delta("patient_positive_work_j"),
        "robot_task_support_impulse_n_s": delta("robot_task_support_impulse_n_s"),
        "robot_positive_work_j": delta("robot_positive_work_j"),
        "patient_support_share": (
            None
            if counterfactual["patient_support_share"] is None
            or baseline["patient_support_share"] is None
            else counterfactual["patient_support_share"]
            - baseline["patient_support_share"]
        ),
    }


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not BASELINE_SHARD.exists():
        raise FileNotFoundError(f"persisted corrected-B baseline missing: {BASELINE_SHARD}")
    output.mkdir(parents=True)

    event = _event()
    config = no_gaze._no_gaze_config()
    simulation_config = assert_approved_simulation_config(config, "B")
    checkpoint_hash_before = _sha256(CHECKPOINT)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("condition") != "B" or int(checkpoint.get("observation_dim", -1)) != 12:
        raise RuntimeError("counterfactual checkpoint is not the approved 12-D B")
    prior_report = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))
    expected_hash = prior_report["timing_gate"]["current_B_checkpoint_sha256"]
    if checkpoint_hash_before != expected_hash:
        raise RuntimeError("current B checkpoint differs from persisted baseline comparator")

    learner = stage1._new_learner(config, 12, device="cpu")
    learner.load_inference_state(checkpoint["learner"])
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    wrapped = OneGridCounterfactualLearner(learner, contract)
    scenario = replace(
        stage1._evaluation_scenario(event),
        response_branch="challenge_responsive",
    )
    seed = legacy72._seed(
        legacy72.TEST_SEED,
        int(event["source_index"]),
        10,
        2,
    )
    shard = stage1._evaluate_one(
        label=f"{EVENT_ID}__one_grid_counterfactual",
        learner=wrapped,
        config=config,
        scenario=scenario,
        source=int(event["source_index"]),
        seed=seed,
        output=output,
        gaze_delay=0,
    )
    checkpoint_hash_after = _sha256(CHECKPOINT)
    if len(wrapped.override_records) != 1 or wrapped.call_count != common.TIMING.episode_decisions:
        raise RuntimeError("counterfactual did not make exactly one direct override")

    baseline_rows = _load_decisions(BASELINE_SHARD)
    counterfactual_rows = _load_decisions(shard)
    onset = float(event["event_onset_seconds"])
    baseline = _window_summary(baseline_rows, onset)
    counterfactual = _window_summary(counterfactual_rows, onset)
    first = counterfactual_rows[FORCED_DECISION_INDEX]
    structure_gates = {
        "approved_B_configuration": bool(simulation_config["all_passed"]),
        "same_checkpoint_as_persisted_baseline": checkpoint_hash_before == expected_hash,
        "B_checkpoint_unchanged": checkpoint_hash_after == checkpoint_hash_before,
        "exactly_one_direct_override": len(wrapped.override_records) == 1,
        "override_at_registered_onset": bool(
            np.isclose(float(first["start_time_seconds"]), onset)
        ),
        "forced_one_action_grid_step": bool(
            np.isclose(float(first["requested_delta_k"]), FORCED_RESIDUAL)
            and np.isclose(
                wrapped.override_records[0]["original_selected_residual"],
                EXPECTED_BASE_RESIDUAL,
            )
        ),
        "complete_250_decisions": len(counterfactual_rows)
        == common.TIMING.episode_decisions,
        "complete_four_second_windows": (
            baseline["decision_count"] == counterfactual["decision_count"] == 40
        ),
        "all_window_values_finite": bool(
            baseline["all_finite"] and counterfactual["all_finite"]
        ),
        "zero_counterfactual_force_limits": counterfactual[
            "robot_force_limit_count"
        ]
        == 0,
    }
    assert_patient_specific_primary_gates(structure_gates)
    if not all(structure_gates.values()):
        raise RuntimeError(f"counterfactual integrity gates failed: {structure_gates}")

    counterfactual_task_qualified = bool(
        counterfactual["tracking_error_m"]["fraction_above_20mm"] == 0.0
        and counterfactual["tracking_error_m"]["maximum"] <= 0.020 + 1e-12
    )
    # This single branch was contracted to establish task feasibility.  It has
    # no predeclared therapeutic-effect threshold and cannot turn mere
    # feasibility into an obligation to change the action.  Here no patient
    # response occurred and patient/robot work changes were mixed, so benefit
    # is explicitly not established.
    therapeutic_benefit_established = False
    if not counterfactual_task_qualified:
        decision = "registered_high_ability_event_ineligible_for_further_reduction"
        implication = (
            "the one-grid reduction lost the declared task qualification; preserving "
            "B was correct for this onset"
        )
    else:
        decision = "original_A_refusal_reasonable_no_action_change_warranted"
        implication = (
            "the one-grid reduction was feasible but established no rehabilitation "
            "benefit; task feasibility alone does not require A to change the action"
        )

    report = {
        "scope": "zero-learning one-grid closed-loop counterfactual",
        "event": event,
        "network_updates": 0,
        "checkpoint": str(CHECKPOINT.resolve()),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "checkpoint_sha256_after": checkpoint_hash_after,
        "baseline_shard": str(BASELINE_SHARD.resolve()),
        "counterfactual_shard": str(shard.resolve()),
        "simulation_config": simulation_config,
        "direct_override": wrapped.override_records[0],
        "baseline_four_second_window": baseline,
        "counterfactual_four_second_window": counterfactual,
        "counterfactual_minus_baseline": _differences(counterfactual, baseline),
        "structure_gates": structure_gates,
        "counterfactual_task_qualified": counterfactual_task_qualified,
        "therapeutic_benefit_established": therapeutic_benefit_established,
        "decision": decision,
        "implication": implication,
    }
    _write_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "counterfactual_task_qualified": report[
                    "counterfactual_task_qualified"
                ],
                "decision": report["decision"],
                "baseline": report["baseline_four_second_window"],
                "counterfactual": report["counterfactual_four_second_window"],
                "difference": report["counterfactual_minus_baseline"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
