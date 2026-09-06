"""Frozen functional gate for the expanded A-only gaze-response learner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_v10_10hz_matched_exploration_small_a as old  # noqa: E402
import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.gaze_processor_task_first_sac import (  # noqa: E402
    DeviceGazeProcessorTaskFirstSAC,
)


TRAINED = (
    ROOT / "reports" / "E15_V10_10HZ_A_ONLY_GAZE_RESPONSE_SMALL_20260813"
    / "matched_exploration_small_a.checkpoint.pt"
)
GRID_STEP = 0.025


def _learners():
    trained = torch.load(TRAINED, map_location="cpu", weights_only=False)
    base = torch.load(old.B_CHECKPOINT, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    a = DeviceGazeProcessorTaskFirstSAC(
        base_training_state=base["learner"],
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=legacy72.TRAIN_SEED,
        gamma=common.TIMING.learner_gamma,
        hidden_dim=48,
        device="cpu",
    )
    a.load_inference_state(trained["learner"])
    return a, old._learners()[1]


def _processed(rows, index):
    values = [float(row["start_observation"][0]) for row in rows[: index + 1]]
    window = ([0.0] * 4 + values)[-5:]
    return max(0.0, float(np.median(window)) - 0.35)


def _first_processed_index(rows):
    return next((i for i in range(len(rows)) if _processed(rows, i) > 0.0), None)


def _immediate_reduction(correct, shifted, frozen_b):
    start = _first_processed_index(correct)
    if start is None:
        return {"eligible": False, "passed": False}
    for i in range(start, min(len(correct), start + 3)):
        left, right = correct[i], shifted[i]
        prior_equal = all(
            np.allclose(
                np.asarray(correct[j]["start_observation"], dtype=float)[1:],
                np.asarray(shifted[j]["start_observation"], dtype=float)[1:],
                atol=1e-10,
                rtol=0.0,
            )
            and np.isclose(
                float(correct[j]["requested_delta_k"]),
                float(shifted[j]["requested_delta_k"]),
                atol=1e-10,
                rtol=0.0,
            )
            and np.allclose(
                np.asarray(correct[j]["start_observation"], dtype=float)[1:],
                np.asarray(frozen_b[j]["start_observation"], dtype=float),
                atol=1e-10,
                rtol=0.0,
            )
            and np.isclose(
                float(correct[j]["requested_delta_k"]),
                float(frozen_b[j]["requested_delta_k"]),
                atol=1e-10,
                rtol=0.0,
            )
            for j in range(i)
        )
        shifted_difference = float(
            left["requested_delta_k"] - right["requested_delta_k"]
        )
        b_difference = float(
            left["requested_delta_k"] - frozen_b[i]["requested_delta_k"]
        )
        if (
            prior_equal
            and shifted_difference <= -GRID_STEP + 1e-12
            and b_difference <= -GRID_STEP + 1e-12
        ):
            return {
                "eligible": True,
                "passed": True,
                "processed_onset_seconds": float(correct[start]["start_time_seconds"]),
                "response_seconds": float(left["start_time_seconds"]),
                "correct_minus_shifted_delta_k": shifted_difference,
                "correct_minus_frozen_B_delta_k": b_difference,
            }
    return {
        "eligible": True,
        "passed": False,
        "processed_onset_seconds": float(correct[start]["start_time_seconds"]),
    }


def _post_response_branch_result(responsive, persistent):
    response_time = next(
        (
            float(row["start_time_seconds"])
            + 0.02 * (tuple(bool(x) for x in row["candidate_response_triggered_trace"]).index(True) + 1)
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
        if response_time <= float(row["start_time_seconds"]) < response_time + 2.0
    ]
    window_p = [
        row
        for row in persistent
        if response_time <= float(row["start_time_seconds"]) < response_time + 2.0
    ]
    if not window_r or len(window_r) != len(window_p):
        return {"response_observed": True, "passed": False}
    r_action = float(np.mean([row["requested_delta_k"] for row in window_r]))
    p_action = float(np.mean([row["requested_delta_k"] for row in window_p]))
    r_patient = float(
        sum(row["block_patient_active_task_support_impulse_n_s"] for row in window_r)
    )
    p_patient = float(
        sum(row["block_patient_active_task_support_impulse_n_s"] for row in window_p)
    )
    return {
        "response_observed": True,
        "responsive_mean_delta_k": r_action,
        "persistent_mean_delta_k": p_action,
        "responsive_minus_persistent_patient_impulse_n_s": r_patient - p_patient,
        "passed": bool(
            r_action <= p_action - GRID_STEP + 1e-12 and r_patient > p_patient
        ),
    }


def run(output: Path):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    a, b = _learners()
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
                "immediate_reduction": _immediate_reduction(
                    traces["correct"], traces["shifted"], traces["B"]
                ),
                "branch_after_response": _post_response_branch_result(
                    traces["correct"], traces["persistent"]
                ),
            }
        )

    # Retain the existing low-ability derivative only for the already approved
    # ability-ordering diagnostic, never for the gaze timing gate.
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
        "normal_gaze_A_exactly_matches_frozen_B": normal["passed"],
        "all_four_registered_events_have_processed_gaze": all(
            row["eligible"] for row in immediate
        ),
        "correct_A_reduces_within_two_decisions_on_every_event": all(
            row["passed"] for row in immediate
        ),
        "responsive_and_persistent_paths_diverge_therapeutically_after_response": (
            sum(row["passed"] for row in branch)
            == sum(row["response_observed"] for row in branch)
            and sum(row["response_observed"] for row in branch) >= 2
        ),
        "low_medium_high_ability_assistance_is_decreasing": (
            all(key in medians for key in ("0.2", "0.5", "0.8"))
            and medians["0.2"] > medians["0.5"] > medians["0.8"]
        ),
    }
    report = {
        "scope": "A-only immediate gaze response and closed-loop participation gate",
        "B_modified_or_retrained": False,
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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "events": report["events"],
                "ability": report["ability_therapy_median_delta_k"],
                "gates": report["gates"],
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
