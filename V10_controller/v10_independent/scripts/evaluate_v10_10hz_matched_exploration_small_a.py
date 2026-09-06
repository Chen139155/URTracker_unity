"""Frozen timing, participation and ability gate for matched-exploration A."""

from __future__ import annotations

from dataclasses import replace
import argparse
import copy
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
import run_v10_10hz_two_stage_small_ab as two_stage  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.gaze_processor_task_first_sac import (  # noqa: E402
    DeviceGazeProcessorTaskFirstSAC,
)


TRAINED = (
    ROOT / "reports" / "E14_V10_10HZ_MATCHED_EXPLORATION_SMALL_A_20260813"
    / "matched_exploration_small_a.checkpoint.pt"
)
B_CHECKPOINT = (
    ROOT / "reports" / "E9_V10_10HZ_TWO_STAGE_SMALL_AB_20260813"
    / "B" / "small_policy.checkpoint.pt"
)
REGISTRATION = (
    ROOT / "reports" / "E10_V10_10HZ_ABILITY_STRATIFIED_FROZEN_20260813"
    / "registration.json"
)
B_SHARDS = (
    ROOT / "reports" / "E10_V10_10HZ_ABILITY_STRATIFIED_FROZEN_20260813"
    / "frozen_shards"
)
# The deployed residual grid is piecewise; the reduction side contains 0.025
# increments.  Use the smallest real grid separation so a one-grid action
# change is not discarded by the timing gate.
GRID_STEP = 0.025


def _learners() -> tuple[Any, Any]:
    trained = torch.load(TRAINED, map_location="cpu", weights_only=False)
    base = torch.load(B_CHECKPOINT, map_location="cpu", weights_only=False)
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
    b = stage1._new_learner(no_gaze._no_gaze_config(), 12, device="cpu")
    b.load_inference_state(base["learner"])
    return a, b


def _normal_identity(a: Any, b: Any) -> dict[str, Any]:
    rng = np.random.default_rng(2026081314)
    differences = []
    for mode in (TaskMode.RECOVERY, TaskMode.CONFIRM, TaskMode.THERAPY):
        for current in (-0.4, 0.0, 0.6, 1.0):
            mechanical = rng.normal(0.0, 0.2, size=(40, 12)).astype(np.float32)
            gaze = rng.uniform(0.0, 0.34, size=(40, 1)).astype(np.float32)
            multimodal = np.concatenate((gaze, mechanical), axis=1)
            previous = rng.uniform(-1.0, 1.0, size=(40, 1)).astype(np.float32)
            valid = np.ones(40, dtype=np.float32)
            da = a.decide(multimodal, previous, valid, mode=mode, current_applied_residual=current, deterministic=True)
            db = b.decide(mechanical, previous, valid, mode=mode, current_applied_residual=current, deterministic=True)
            differences.append(abs(da.selected_residual_target - db.selected_residual_target))
    return {"maximum_selected_residual_difference": float(max(differences)), "passed": max(differences) <= 1e-7}


def _run(a: Any, event: dict[str, Any], output: Path, *, branch: str, delay: int, label: str) -> Path:
    scenario = replace(stage1._evaluation_scenario(event), response_branch=branch)
    seed = legacy72._seed(legacy72.TEST_SEED, int(event["source_index"]), 10, 2)
    return stage1._evaluate_one(
        label=label, learner=a, config=legacy72.approved_simulation_config("A"),
        scenario=scenario, source=int(event["source_index"]), seed=seed,
        output=output, gaze_delay=delay,
    )


def _b_trace(event: dict[str, Any]) -> list[dict[str, Any]]:
    path = B_SHARDS / f"source_{event['source_index']}_{event['event_id']}__B_responsive"
    return stage1._load_trace(path)[0]


def _processed_latest(rows: list[dict[str, Any]], index: int, delay: int) -> float:
    values = [float(row["start_observation"][0]) for row in rows[: index + 1]]
    if delay:
        values = [values[max(0, i - delay)] for i in range(len(values))]
    window = ([0.0] * 4 + values)[-5:]
    return max(0.0, float(np.median(window)) - 0.35)


def _first_pair_divergence(correct: list[dict[str, Any]], shifted: list[dict[str, Any]], onset: float) -> dict[str, Any] | None:
    for index, (left, right) in enumerate(zip(correct, shifted, strict=True)):
        time = float(left["start_time_seconds"])
        if time < onset or time >= onset + 2.0:
            continue
        difference = float(left["requested_delta_k"] - right["requested_delta_k"])
        if abs(difference) + 1e-12 < GRID_STEP:
            continue
        prior_equal = all(
            np.allclose(
                np.asarray(correct[j]["start_observation"][1:], dtype=float),
                np.asarray(shifted[j]["start_observation"][1:], dtype=float),
                atol=1e-10, rtol=0.0,
            )
            and np.isclose(correct[j]["requested_delta_k"], shifted[j]["requested_delta_k"], atol=1e-10, rtol=0.0)
            for j in range(index)
        )
        return {
            "decision_index": index,
            "time_seconds": time,
            "correct_minus_shifted_delta_k": difference,
            "prior_mechanics_and_actions_equal": prior_equal,
            "correct_processed_gaze": _processed_latest(correct, index, 0),
            "shifted_processed_gaze": _processed_latest(correct, index, stage1.SHIFT_DECISIONS),
        }
    return None


def _equal_before_response(responsive: list[dict[str, Any]], persistent: list[dict[str, Any]], response_time: float | None) -> bool:
    for left, right in zip(responsive, persistent, strict=True):
        if response_time is not None and float(left["end_time_seconds"]) >= response_time - 1e-12:
            break
        if not np.isclose(left["requested_delta_k"], right["requested_delta_k"], atol=1e-10, rtol=0.0):
            return False
        if not np.allclose(np.asarray(left["start_observation"], dtype=float), np.asarray(right["start_observation"], dtype=float), atol=1e-10, rtol=0.0):
            return False
    return True


def _post_response_action_diverges(responsive: list[dict[str, Any]], persistent: list[dict[str, Any]], response_time: float | None) -> bool:
    if response_time is None:
        return False
    return any(
        response_time <= float(left["start_time_seconds"]) < min(25.0, response_time + 2.0)
        and abs(float(left["requested_delta_k"] - right["requested_delta_k"])) + 1e-12 >= GRID_STEP
        for left, right in zip(responsive, persistent, strict=True)
    )


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    a, b = _learners()
    normal = _normal_identity(a, b)
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    event_results = []
    therapy_by_ability: dict[float, list[float]] = {0.2: [], 0.5: [], 0.8: []}
    for event in registration["events"]:
        event_id = str(event["event_id"])
        traces = {
            "A": stage1._load_trace(_run(a, event, output, branch="challenge_responsive", delay=0, label=f"{event_id}__A_correct"))[0],
            "A_shifted": stage1._load_trace(_run(a, event, output, branch="challenge_responsive", delay=stage1.SHIFT_DECISIONS, label=f"{event_id}__A_shifted"))[0],
            "A_persistent": stage1._load_trace(_run(a, event, output, branch="persistent_low", delay=0, label=f"{event_id}__A_persistent"))[0],
            "B": _b_trace(event),
        }
        onset = float(event["event_onset_seconds"])
        summaries = {
            "A": two_stage._condition_summary(traces["A"], onset, "challenge_responsive"),
            "A_shifted": two_stage._condition_summary(traces["A_shifted"], onset, "challenge_responsive"),
            "A_persistent": two_stage._condition_summary(traces["A_persistent"], onset, "persistent_low"),
            "B": two_stage._condition_summary(traces["B"], onset, "challenge_responsive"),
        }
        divergence = _first_pair_divergence(traces["A"], traces["A_shifted"], onset)
        response_time = summaries["A"].get("response_time_seconds")
        therapy_actions = [float(row["requested_delta_k"]) for row in traces["A"] if row["mode"] == "therapy"]
        therapy_by_ability[float(event["ability"])].append(float(np.median(therapy_actions)))
        event_results.append({
            "event_id": event_id, "ability": float(event["ability"]), "onset_seconds": onset,
            "correct_shifted_first_divergence": divergence,
            "summaries": summaries,
            "responsive_persistent_equal_before_response": _equal_before_response(traces["A"], traces["A_persistent"], response_time),
            "responsive_persistent_diverge_after_response": _post_response_action_diverges(traces["A"], traces["A_persistent"], response_time),
        })

    base_event = copy.deepcopy(registration["events"][2])
    base_event["event_id"] = "registered_low_ability_ordering_source60_start1097"
    base_event["ability"] = 0.2
    low_trace = stage1._load_trace(_run(a, base_event, output, branch="challenge_responsive", delay=0, label="low_ability_ordering_A"))[0]
    therapy_by_ability[0.2].append(float(np.median([row["requested_delta_k"] for row in low_trace if row["mode"] == "therapy"])))
    ability_medians = {str(key): float(np.median(values)) for key, values in therapy_by_ability.items() if values}

    def challenge_time(summary: dict[str, Any]) -> float:
        challenge = summary.get("challenge")
        return 25.0 if challenge is None else float(challenge["start_time_seconds"])

    gates = {
        "normal_gaze_A_matches_B": normal["passed"],
        "exact_four_retained_timing_events": len(event_results) == 4,
        "correct_gaze_reduces_before_shifted_on_every_event": all(
            row["correct_shifted_first_divergence"] is not None
            and row["correct_shifted_first_divergence"]["prior_mechanics_and_actions_equal"]
            and row["correct_shifted_first_divergence"]["correct_processed_gaze"] > row["correct_shifted_first_divergence"]["shifted_processed_gaze"]
            and row["correct_shifted_first_divergence"]["correct_minus_shifted_delta_k"] <= -GRID_STEP + 1e-12
            for row in event_results
        ),
        "A_controlled_challenge_precedes_shifted_on_every_event": all(
            challenge_time(row["summaries"]["A"]) < challenge_time(row["summaries"]["A_shifted"])
            for row in event_results
        ),
        "A_controlled_challenge_precedes_B_on_strict_majority": sum(
            challenge_time(row["summaries"]["A"]) < challenge_time(row["summaries"]["B"])
            for row in event_results
        ) > len(event_results) / 2,
        "responsive_recovery_increases_patient_contribution": all(
            row["summaries"]["A"].get("response_time_seconds") is not None
            and row["summaries"]["A"].get("post_patient_support_n", -np.inf) > row["summaries"]["A"].get("pre_patient_support_n", np.inf)
            for row in event_results
        ),
        "persistent_low_never_manufactures_response": all(
            row["summaries"]["A_persistent"].get("response_time_seconds") is None
            for row in event_results
        ),
        "participation_paths_equal_before_and_diverge_after_consequence": all(
            row["responsive_persistent_equal_before_response"] and row["responsive_persistent_diverge_after_response"]
            for row in event_results
        ),
        "low_medium_high_ability_assistance_is_decreasing": all(key in ability_medians for key in ("0.2", "0.5", "0.8"))
        and ability_medians["0.2"] > ability_medians["0.5"] > ability_medians["0.8"],
    }
    report = {
        "scope": "matched-exploration small-A frozen timing participation and ability gate",
        "normal_gaze_identity": normal,
        "events": event_results,
        "ability_therapy_median_delta_k": ability_medians,
        "gates": gates,
        "all_passed": all(gates.values()),
        "stop_decision": "eligible_for_complete_A_training" if all(gates.values()) else "stop_before_complete_A_training",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(json.dumps({"normal": report["normal_gaze_identity"], "ability": report["ability_therapy_median_delta_k"], "gates": report["gates"], "all_passed": report["all_passed"]}, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
