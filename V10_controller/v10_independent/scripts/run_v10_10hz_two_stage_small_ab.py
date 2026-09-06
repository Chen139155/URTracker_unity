"""Fresh paired A/B learner gate for the corrected two-stage gaze mechanism."""

from __future__ import annotations

from dataclasses import replace
import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_10hz_stage1_small_ab as legacy_stage1  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402


def _first_response_time(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        flags = tuple(bool(value) for value in row.get("candidate_response_triggered_trace", ()))
        if any(flags):
            times = np.linspace(
                float(row["start_time_seconds"]) + 0.02,
                float(row["end_time_seconds"]),
                len(flags),
            )
            return float(times[flags.index(True)])
    return None


def _first_controlled_challenge(
    rows: list[dict[str, Any]], onset: float
) -> dict[str, Any] | None:
    pre = [
        row
        for row in rows
        if onset - 1.0 <= float(row["start_time_seconds"]) < onset
    ]
    if len(pre) < 5:
        return None
    baseline = float(np.median([row["requested_delta_k"] for row in pre]))
    candidates = [
        (index, row)
        for index, row in enumerate(rows)
        if onset <= float(row["start_time_seconds"]) < onset + 2.0
    ]
    for offset in range(max(0, len(candidates) - 4)):
        group = candidates[offset : offset + 5]
        indices = [item[0] for item in group]
        if indices != list(range(indices[0], indices[0] + 5)):
            continue
        values = np.asarray([item[1]["requested_delta_k"] for item in group], dtype=float)
        statuses = [item[1]["reduction_hold_status"] for item in group]
        if (
            values[0] < baseline - 0.02
            and np.allclose(values, values[0], atol=1e-12, rtol=0.0)
            and statuses == ["started_reduction"] + ["holding_reduction"] * 4
        ):
            return {
                "start_time_seconds": float(group[0][1]["start_time_seconds"]),
                "end_time_seconds": float(group[-1][1]["end_time_seconds"]),
                "target_delta_k": float(values[0]),
                "pre_event_baseline_delta_k": baseline,
            }
    return None


def _window(rows: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if start <= float(row["start_time_seconds"]) < end
    ]


def _condition_summary(
    rows: list[dict[str, Any]], onset: float, branch: str
) -> dict[str, Any]:
    challenge = _first_controlled_challenge(rows, onset)
    response_time = _first_response_time(rows)
    result: dict[str, Any] = {
        "branch": branch,
        "challenge": challenge,
        "response_time_seconds": response_time,
    }
    if challenge is None:
        return result
    challenge_end = float(challenge["end_time_seconds"])
    pre = _window(rows, onset - 1.0, onset)
    after = _window(rows, challenge_end, min(challenge_end + 2.0, 25.0))
    patient_pre = float(np.mean([row["block_mean_patient_active_task_support_n"] for row in pre]))
    robot_pre = float(np.mean([row["block_mean_robot_task_support_n"] for row in pre]))
    patient_after = float(np.mean([row["block_mean_patient_active_task_support_n"] for row in after]))
    robot_after = float(np.mean([row["block_mean_robot_task_support_n"] for row in after]))
    action_after = float(np.median([row["requested_delta_k"] for row in after]))
    recovery_rows = [
        row
        for row in after
        if row["mode"] == "recovery"
        or row["selection_mode"].startswith("therapy_tracking_override")
        or float(row["requested_delta_k"]) > float(challenge["target_delta_k"]) + 0.02
    ]
    later_therapy = [row for row in rows if float(row["start_time_seconds"]) >= challenge_end and row["mode"] == "therapy"]
    withdrew_after_recovery = False
    if recovery_rows and later_therapy:
        recovery_time = float(recovery_rows[0]["start_time_seconds"])
        recovery_action = float(recovery_rows[0]["requested_delta_k"])
        withdrew_after_recovery = any(
            float(row["start_time_seconds"]) > recovery_time
            and float(row["requested_delta_k"]) < recovery_action - 0.02
            for row in later_therapy
        )
    result.update(
        {
            "pre_patient_support_n": patient_pre,
            "post_patient_support_n": patient_after,
            "pre_robot_support_n": robot_pre,
            "post_robot_support_n": robot_after,
            "post_median_delta_k": action_after,
            "task_recovery_after_nonresponse": bool(recovery_rows),
            "withdrew_after_later_recovery": withdrew_after_recovery,
        }
    )
    return result


def _paired_evaluation(output: Path, learner_a: Any, learner_b: Any) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    config_a = legacy72.approved_simulation_config("A")
    config_b = no_gaze._no_gaze_config()
    event_rows = []
    for event in legacy_stage1._registered_events():
        source = int(event["source_index"])
        seed = legacy72._seed(legacy72.TEST_SEED, source, 10, 2)
        onset = float(event["event_onset_seconds"])
        branch_rows: dict[str, Any] = {}
        for branch in ("challenge_responsive", "persistent_low"):
            scenario = replace(
                legacy_stage1._evaluation_scenario(event),
                response_branch=branch,
            )
            shards = {
                "A": legacy_stage1._evaluate_one(
                    label=f"A_{branch}", learner=learner_a, config=config_a,
                    scenario=scenario, source=source, seed=seed, output=output,
                ),
                "B": legacy_stage1._evaluate_one(
                    label=f"B_{branch}", learner=learner_b, config=config_b,
                    scenario=scenario, source=source, seed=seed, output=output,
                ),
                "A_shifted": legacy_stage1._evaluate_one(
                    label=f"A_shifted_{branch}", learner=learner_a,
                    config=config_a, scenario=scenario, source=source, seed=seed,
                    output=output, gaze_delay=legacy_stage1.SHIFT_DECISIONS,
                ),
            }
            traces = {
                label: legacy_stage1._load_trace(shard)[0]
                for label, shard in shards.items()
            }
            measured_onsets = [legacy_stage1._first_event_onset(trace) for trace in traces.values()]
            branch_rows[branch] = {
                "paired_onsets_equal": all(
                    value is not None and np.isclose(value, onset, atol=0.04, rtol=0.0)
                    for value in measured_onsets
                ),
                "conditions": {
                    label: _condition_summary(trace, onset, branch)
                    for label, trace in traces.items()
                },
            }
        event_rows.append(
            {
                "event_id": event["event_id"],
                "source_index": source,
                "event_onset_seconds": onset,
                "branches": branch_rows,
            }
        )

    eligible = all(
        row["branches"][branch]["paired_onsets_equal"]
        for row in event_rows
        for branch in ("challenge_responsive", "persistent_low")
    )
    responsive_a = [row["branches"]["challenge_responsive"]["conditions"]["A"] for row in event_rows]
    responsive_b = [row["branches"]["challenge_responsive"]["conditions"]["B"] for row in event_rows]
    responsive_shifted = [row["branches"]["challenge_responsive"]["conditions"]["A_shifted"] for row in event_rows]
    persistent_a = [row["branches"]["persistent_low"]["conditions"]["A"] for row in event_rows]

    def challenge_time(item: dict[str, Any]) -> float:
        challenge = item.get("challenge")
        return 25.0 if challenge is None else float(challenge["start_time_seconds"])

    gates = {
        "all_registered_branch_pairs_reproduced": eligible,
        "A_forms_controlled_challenges_on_responsive_pairs": all(item.get("challenge") is not None for item in responsive_a),
        "A_challenges_earlier_than_B_on_majority": sum(
            challenge_time(a) < challenge_time(b)
            for a, b in zip(responsive_a, responsive_b, strict=True)
        ) > len(responsive_a) / 2,
        "correctly_timed_A_precedes_shifted_A_on_all_sources": all(
            challenge_time(a) < challenge_time(shifted)
            for a, shifted in zip(responsive_a, responsive_shifted, strict=True)
        ),
        "responsive_pairs_trigger_after_challenge": all(
            item.get("response_time_seconds") is not None
            and item.get("challenge") is not None
            and float(item["response_time_seconds"]) + 1e-12
            >= float(item["challenge"]["end_time_seconds"])
            for item in responsive_a
        ),
        "responsive_recovery_increases_patient_contribution": all(
            item.get("post_patient_support_n", -np.inf)
            > item.get("pre_patient_support_n", np.inf)
            for item in responsive_a
        ),
        "persistent_pairs_do_not_manufacture_response": all(
            item.get("response_time_seconds") is None for item in persistent_a
        ),
        "persistent_nonresponse_returns_to_task_recovery": all(
            item.get("challenge") is not None
            and item.get("task_recovery_after_nonresponse", False)
            for item in persistent_a
        ),
        "assistance_withdraws_after_later_recovery": all(
            item.get("withdrew_after_later_recovery", False) for item in persistent_a
        ),
    }
    return {"events": event_rows, "gates": gates, "all_passed": all(gates.values())}


def run(output: Path, worker_count: int) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    scenarios = legacy_stage1.small_scenarios()
    learner_a, training_a = legacy_stage1._train_condition(
        "A", output / "A", scenarios, worker_count
    )
    learner_b, training_b = legacy_stage1._train_condition(
        "B", output / "B", scenarios, worker_count
    )
    evaluation = _paired_evaluation(output / "paired_evaluation", learner_a, learner_b)
    report = {
        "scope": "corrected two-stage 10 Hz fresh small A/B gate",
        "fresh_A_and_B": True,
        "timing": legacy_stage1.common.TIMING.manifest(),
        "A_training": training_a,
        "B_training": training_b,
        "paired_evaluation": evaluation,
        "all_passed": bool(training_a["all_passed"] and training_b["all_passed"] and evaluation["all_passed"]),
    }
    legacy_stage1._write_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = run(args.output.resolve(), args.workers)
    print(json.dumps({
        "all_passed": report["all_passed"],
        "A_training_gates": report["A_training"]["gates"],
        "B_training_gates": report["B_training"]["gates"],
        "paired_gates": report["paired_evaluation"]["gates"],
    }, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
