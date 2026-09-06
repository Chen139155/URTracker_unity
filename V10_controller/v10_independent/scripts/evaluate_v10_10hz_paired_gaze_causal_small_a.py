"""Frozen four-event gate for the paired causal-return gaze adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_v10_10hz_a_only_gaze_response_small as previous  # noqa: E402
import evaluate_v10_10hz_matched_exploration_small_a as old  # noqa: E402
import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.paired_gaze_causal_task_first_sac import (  # noqa: E402
    DevicePairedGazeCausalTaskFirstSAC,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


TRAINED = (
    ROOT
    / "reports"
    / "GAZE_CAUSAL_RETURN_SMALL_A_20260814"
    / "paired_gaze_causal_small_a.checkpoint.pt"
)
TRAINING_REPORT = TRAINED.parent / "training_report.json"
CONTRACT = ROOT / "docs" / "V10_10HZ_GAZE_CAUSAL_CREDIT_DIAGNOSIS.md"
OUTPUT_DEFAULT = ROOT / "reports" / "GAZE_CAUSAL_RETURN_SMALL_A_GATE_20260814"
GRID_STEP = 0.025
POST_RESPONSE_SECONDS = 4.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _learners():
    trained = torch.load(TRAINED, map_location="cpu", weights_only=False)
    base_path = Path(trained["base_B_checkpoint"])
    if _sha256(base_path) != trained["base_B_checkpoint_sha256"]:
        raise RuntimeError("the frozen B checkpoint changed after causal A training")
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    a = DevicePairedGazeCausalTaskFirstSAC(
        base_training_state=base["learner"],
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=legacy72.TRAIN_SEED,
        gamma=float(common.TIMING.learner_gamma) ** 40,
        hidden_dim=48,
        adapter_hidden_dim=32,
        device="cpu",
    )
    a.load_inference_state(trained["learner"])
    return a, old._learners()[1], base_path


def _post_response_four_second_result(responsive, persistent):
    response_time = next(
        (
            float(row["start_time_seconds"])
            + 0.02
            * (
                tuple(bool(x) for x in row["candidate_response_triggered_trace"]).index(True)
                + 1
            )
            for row in responsive
            if any(bool(x) for x in row["candidate_response_triggered_trace"])
        ),
        None,
    )
    if response_time is None:
        return {"response_observed": False, "passed": False}
    window_r = [
        row
        for row in responsive
        if response_time
        <= float(row["start_time_seconds"])
        < response_time + POST_RESPONSE_SECONDS
    ]
    window_p = [
        row
        for row in persistent
        if response_time
        <= float(row["start_time_seconds"])
        < response_time + POST_RESPONSE_SECONDS
    ]
    if not window_r or len(window_r) != len(window_p):
        return {"response_observed": True, "passed": False}
    responsive_action = float(
        np.mean([row["requested_delta_k"] for row in window_r])
    )
    persistent_action = float(
        np.mean([row["requested_delta_k"] for row in window_p])
    )
    responsive_patient = float(
        sum(
            row["block_patient_active_task_support_impulse_n_s"]
            for row in window_r
        )
    )
    persistent_patient = float(
        sum(
            row["block_patient_active_task_support_impulse_n_s"]
            for row in window_p
        )
    )
    responsive_robot = float(
        sum(row["block_robot_task_support_impulse_n_s"] for row in window_r)
    )
    persistent_robot = float(
        sum(row["block_robot_task_support_impulse_n_s"] for row in window_p)
    )
    return {
        "response_observed": True,
        "window_seconds": POST_RESPONSE_SECONDS,
        "responsive_mean_delta_k": responsive_action,
        "persistent_mean_delta_k": persistent_action,
        "responsive_minus_persistent_patient_impulse_n_s": (
            responsive_patient - persistent_patient
        ),
        "responsive_minus_persistent_robot_impulse_n_s": (
            responsive_robot - persistent_robot
        ),
        "passed": bool(
            responsive_action <= persistent_action - GRID_STEP + 1e-12
            and responsive_patient > persistent_patient
        ),
    }


def run(output: Path):
    if output.exists():
        raise FileExistsError(output)
    training = json.loads(TRAINING_REPORT.read_text(encoding="utf-8"))
    preflight = {
        "small_causal_training_integrity_passed": bool(training["all_passed"]),
        "approved_contract_present": CONTRACT.is_file(),
        "registered_event_file_present": old.REGISTRATION.is_file(),
        "retained_B_traces_present": old.B_SHARDS.is_dir(),
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError(f"causal frozen evaluation preflight failed: {preflight}")
    output.mkdir(parents=True)
    a, b, b_path = _learners()
    normal = old._normal_identity(a, b)
    registration = json.loads(old.REGISTRATION.read_text(encoding="utf-8"))
    events = []
    ability_actions = {0.2: [], 0.5: [], 0.8: []}
    for event in registration["events"]:
        event_id = str(event["event_id"])
        traces = {
            "correct": stage1._load_trace(
                old._run(
                    a,
                    event,
                    output,
                    branch="challenge_responsive",
                    delay=0,
                    label=f"{event_id}__A_correct",
                )
            )[0],
            "shifted": stage1._load_trace(
                old._run(
                    a,
                    event,
                    output,
                    branch="challenge_responsive",
                    delay=stage1.SHIFT_DECISIONS,
                    label=f"{event_id}__A_shifted",
                )
            )[0],
            "persistent": stage1._load_trace(
                old._run(
                    a,
                    event,
                    output,
                    branch="persistent_low",
                    delay=0,
                    label=f"{event_id}__A_persistent",
                )
            )[0],
            "B": old._b_trace(event),
        }
        therapy = [
            float(row["requested_delta_k"])
            for row in traces["correct"]
            if row["mode"] == "therapy"
        ]
        ability_actions[float(event["ability"])].extend(therapy)
        events.append(
            {
                "event_id": event_id,
                "ability": float(event["ability"]),
                "immediate_reduction": previous._immediate_reduction(
                    traces["correct"], traces["shifted"], traces["B"]
                ),
                "branch_after_response": _post_response_four_second_result(
                    traces["correct"], traces["persistent"]
                ),
            }
        )

    low_event = dict(registration["events"][2])
    low_event["event_id"] = "registered_low_ability_ordering_source60_start1097"
    low_event["ability"] = 0.2
    low = stage1._load_trace(
        old._run(
            a,
            low_event,
            output,
            branch="challenge_responsive",
            delay=0,
            label="low_ability_ordering_A",
        )
    )[0]
    ability_actions[0.2].extend(
        float(row["requested_delta_k"])
        for row in low
        if row["mode"] == "therapy"
    )
    medians = {
        str(key): float(np.median(values))
        for key, values in ability_actions.items()
        if values
    }
    immediate = [row["immediate_reduction"] for row in events]
    branch = [row["branch_after_response"] for row in events]
    gates = {
        "normal_gaze_A_exactly_matches_frozen_B": bool(normal["passed"]),
        "all_four_registered_events_have_processed_gaze": all(
            row["eligible"] for row in immediate
        ),
        "correct_A_reduces_before_shifted_and_B_on_every_event": all(
            row["passed"] for row in immediate
        ),
        "responsive_and_persistent_histories_diverge_therapeutically": (
            sum(row["passed"] for row in branch)
            == sum(row["response_observed"] for row in branch)
            and sum(row["response_observed"] for row in branch) >= 2
        ),
        "low_medium_high_ability_assistance_is_decreasing": (
            all(key in medians for key in ("0.2", "0.5", "0.8"))
            and medians["0.2"] > medians["0.5"] > medians["0.8"]
        ),
        "frozen_B_checkpoint_hash_unchanged": (
            _sha256(b_path) == training["B_checkpoint_sha256"]
        ),
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "scope": "frozen paired four-second gaze causal-return A gate",
        "project": "V10",
        "configuration_revision": "V10-R20260807-04",
        "observation_contract": "1.0-immediate-task-frame-observable",
        "action_contract": "0.5-upper-range-calibrated",
        "contract": str(CONTRACT.resolve()),
        "B_modified_or_retrained": False,
        "B_traces_reused_without_rerun": True,
        "normal_gaze_identity": normal,
        "events": events,
        "ability_therapy_median_delta_k": medians,
        "gates": gates,
        "all_passed": all(gates.values()),
        "stop_decision": (
            "eligible_for_complete_A_training"
            if all(gates.values())
            else "stop_before_complete_A_training"
        ),
    }
    (output / "report.json").write_text(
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
                "events": report["events"],
                "ability": report["ability_therapy_median_delta_k"],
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
