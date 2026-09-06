"""Frozen functional gate for the condition-A gaze processor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_10hz_ability_stratified_frozen_gate as ability_gate  # noqa: E402
import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.gaze_processor_task_first_sac import (  # noqa: E402
    DeviceGazeProcessorTaskFirstSAC,
)


TRAINED = (
    ROOT
    / "reports"
    / "E12_V10_10HZ_GAZE_INPUT_SMALL_A_20260813"
    / "gaze_input_processor_small_a.checkpoint.pt"
)
B_CHECKPOINT = (
    ROOT
    / "reports"
    / "E8_V10_10HZ_STAGE1_SMALL_AB_20260813"
    / "B"
    / "small_policy.checkpoint.pt"
)
REGISTRATION = (
    ROOT
    / "reports"
    / "E10_V10_10HZ_ABILITY_STRATIFIED_FROZEN_20260813"
    / "registration.json"
)
OLD_B_SHARDS = (
    ROOT
    / "reports"
    / "E10_V10_10HZ_ABILITY_STRATIFIED_FROZEN_20260813"
    / "frozen_shards"
)


def _learner() -> Any:
    trained = torch.load(TRAINED, map_location="cpu", weights_only=False)
    base = torch.load(B_CHECKPOINT, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    learner = DeviceGazeProcessorTaskFirstSAC(
        base_training_state=base["learner"],
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=legacy72.TRAIN_SEED,
        gamma=common.TIMING.learner_gamma,
        hidden_dim=48,
        device="cpu",
    )
    learner.load_inference_state(trained["learner"])
    return learner


def _run_a(event: dict[str, Any], output: Path, *, delay: int, label: str) -> Path:
    learner = _learner()
    scenario = stage1._evaluation_scenario(event)
    seed = legacy72._seed(legacy72.TEST_SEED, int(event["source_index"]), 10, 2)
    return stage1._evaluate_one(
        label=label,
        learner=learner,
        config=legacy72.approved_simulation_config("A"),
        scenario=scenario,
        source=int(event["source_index"]),
        seed=seed,
        output=output,
        gaze_delay=delay,
    )


def _old_b_shard(event: dict[str, Any]) -> Path:
    return OLD_B_SHARDS / f"source_{event['source_index']}_{event['event_id']}__B_responsive"


def _first_action_change(
    rows: list[dict[str, Any]], onset: float
) -> tuple[float | None, float, float]:
    pre = [
        row for row in rows
        if onset - 2.0 <= float(row["start_time_seconds"]) < onset
    ]
    post = [
        row for row in rows
        if onset <= float(row["start_time_seconds"]) < onset + 2.0
    ]
    center = float(np.median([row["requested_delta_k"] for row in pre]))
    mad = float(np.median(np.abs(
        np.asarray([row["requested_delta_k"] for row in pre], dtype=float) - center
    )))
    boundary = max(3.0 * 1.4826 * mad, 0.02)
    for row in post:
        if abs(float(row["requested_delta_k"]) - center) > boundary:
            return float(row["start_time_seconds"]), center, boundary
    return None, center, boundary


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    events = registration["events"]
    rows = []
    for event in events:
        event_id = event["event_id"]
        correct_shard = _run_a(
            event, output, delay=0, label=f"{event_id}__A_correct"
        )
        shifted_shard = _run_a(
            event,
            output,
            delay=stage1.SHIFT_DECISIONS,
            label=f"{event_id}__A_shifted",
        )
        traces = {
            "A": stage1._load_trace(correct_shard)[0],
            "A_shifted": stage1._load_trace(shifted_shard)[0],
            "B": stage1._load_trace(_old_b_shard(event))[0],
        }
        onset = float(event["event_onset_seconds"])
        changes = {
            name: _first_action_change(trace, onset)
            for name, trace in traces.items()
        }
        therapy = {
            name: ability_gate._therapy_metrics(trace)
            for name, trace in traces.items()
        }
        rows.append(
            {
                "event_id": event_id,
                "ability": event["ability"],
                "source_index": event["source_index"],
                "onset_seconds": onset,
                "first_action_change_seconds": {
                    name: value[0] for name, value in changes.items()
                },
                "pre_event_action_median": {
                    name: value[1] for name, value in changes.items()
                },
                "change_boundary": {
                    name: value[2] for name, value in changes.items()
                },
                "therapy_metrics": therapy,
            }
        )
    finite_a = [
        row["first_action_change_seconds"]["A"]
        for row in rows
        if row["first_action_change_seconds"]["A"] is not None
    ]
    earlier_b = [
        row["first_action_change_seconds"]["A"] is not None
        and (
            row["first_action_change_seconds"]["B"] is None
            or row["first_action_change_seconds"]["A"]
            < row["first_action_change_seconds"]["B"]
        )
        for row in rows
    ]
    timing_sensitive = [
        row["first_action_change_seconds"]["A"] is not None
        and (
            row["first_action_change_seconds"]["A_shifted"] is None
            or row["first_action_change_seconds"]["A"]
            < row["first_action_change_seconds"]["A_shifted"]
        )
        for row in rows
    ]
    gates = {
        "exact_four_registered_events": len(rows) == 4,
        "A_responds_after_gaze_on_all_events": len(finite_a) == 4,
        "A_responds_before_B_on_strict_majority": sum(earlier_b) > len(rows) / 2,
        "correct_gaze_precedes_shifted_gaze_on_all_events": all(timing_sensitive),
        "A_does_not_saturate_extra_assistance_in_therapy": all(
            abs(float(row["therapy_metrics"]["A"]["median_delta_k"])) < 1.2 - 1e-9
            for row in rows
        ),
    }
    report = {
        "scope": "frozen functional gate for the A-only gaze processor",
        "B_reused_without_rerun": True,
        "events": rows,
        "gates": gates,
        "all_passed": all(gates.values()),
        "stop_decision": "proceed" if all(gates.values()) else "stop_before_complete_training",
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
