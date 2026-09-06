"""Frozen functional gate for the learned A gaze-history value adapter."""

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
from v10_candidates.learned_gaze_history_task_first_sac import (  # noqa: E402
    DeviceLearnedGazeHistoryTaskFirstSAC,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


TRAINED = (
    ROOT
    / "reports"
    / "E16_V10_10HZ_LEARNED_GAZE_HISTORY_SMALL_A_20260813"
    / "learned_gaze_history_small_a.checkpoint.pt"
)
TRAINING_REPORT = TRAINED.parent / "training_report.json"
OUTPUT_DEFAULT = (
    ROOT / "reports" / "E16_V10_10HZ_LEARNED_GAZE_HISTORY_SMALL_A_GATE_20260813"
)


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
        raise RuntimeError("the frozen B checkpoint changed after A training")
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    a = DeviceLearnedGazeHistoryTaskFirstSAC(
        base_training_state=base["learner"],
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=legacy72.TRAIN_SEED,
        gamma=float(common.TIMING.learner_gamma) ** 20,
        hidden_dim=48,
        adapter_hidden_dim=32,
        device="cpu",
    )
    a.load_inference_state(trained["learner"])
    return a, old._learners()[1], base_path


def run(output: Path):
    if output.exists():
        raise FileExistsError(output)
    training = json.loads(TRAINING_REPORT.read_text(encoding="utf-8"))
    preflight = {
        "small_training_integrity_passed": bool(training["all_passed"]),
        "registered_event_file_present": old.REGISTRATION.is_file(),
        "retained_B_traces_present": old.B_SHARDS.is_dir(),
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError(f"frozen evaluation preflight failed: {preflight}")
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
                "branch_after_response": previous._post_response_branch_result(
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
        "correct_A_reduces_within_two_decisions_on_every_event": all(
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
            _sha256(b_path) == training["B_checkpoint_sha256_before"]
        ),
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "scope": "frozen learned gaze-history A mechanism gate",
        "contract": str(
            (ROOT / "docs" / "V10_10HZ_LEARNED_GAZE_HISTORY_ADAPTER_CONTRACT.md").resolve()
        ),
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
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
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
