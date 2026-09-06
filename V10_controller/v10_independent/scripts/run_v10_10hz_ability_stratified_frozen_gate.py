"""Fast frozen ability-stratified gaze gate using retained fixed-K30 provenance."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import run_v10_10hz_two_stage_small_ab as two_stage  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402


SOURCE_ROOT = ROOT / "reports" / "E6_V10_FINAL_K30_K60_MULTIMODAL_A"
SMALL_ROOT = ROOT / "reports" / "E9_V10_10HZ_TWO_STAGE_SMALL_AB_20260813"
OUTPUT = ROOT / "reports" / "E10_V10_10HZ_ABILITY_STRATIFIED_FROZEN_20260813"
REGISTRATION = OUTPUT / "registration.json"
REPORT = OUTPUT / "report.json"
SHIFT_DECISIONS = stage1.SHIFT_DECISIONS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=stage1._json_default)
        + "\n",
        encoding="utf-8",
    )


def _load_decisions(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _first_gaze_onset(rows: list[dict[str, Any]]) -> float | None:
    previous = "normal"
    for row in rows:
        times = np.linspace(
            float(row["start_time_seconds"]) + 0.02,
            float(row["end_time_seconds"]),
            len(row["gaze_attention_state_trace"]),
        )
        for timestamp, state in zip(times, row["gaze_attention_state_trace"], strict=True):
            if state != "normal" and previous == "normal":
                return float(timestamp)
            previous = str(state)
    return None


def _scenario_seed(split: str, episode_index: int) -> int:
    if split == "validation_fixed_k30":
        scenarios = legacy72._evaluation_scenarios(
            phases=legacy72.VALIDATION_PHASES,
            period=legacy72.VALIDATION_PERIOD,
            seed_namespace=legacy72.VALIDATION_SEED,
        )
    elif split == "test_fixed_k30":
        scenarios = legacy72._evaluation_scenarios(
            phases=legacy72.TEST_PHASES,
            period=legacy72.TEST_PERIOD,
            seed_namespace=legacy72.TEST_SEED,
        )
    else:
        raise ValueError(split)
    return int(scenarios[episode_index].seed)


def _register_events() -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    screened: list[dict[str, Any]] = []
    for split in ("validation_fixed_k30", "test_fixed_k30"):
        shard = SOURCE_ROOT / "evaluation_shards" / split
        decision_path = shard / "decision.jsonl.gz"
        episode_path = shard / "episodes.csv"
        with episode_path.open(newline="", encoding="utf-8") as stream:
            episode_rows = {
                int(row["episode_index"]): row for row in csv.DictReader(stream)
            }
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in _load_decisions(decision_path):
            grouped.setdefault(int(row["episode_index"]), []).append(row)

        for episode_index, rows in grouped.items():
            metadata = episode_rows[episode_index]
            ability = float(metadata["ability"])
            if ability not in (0.50, 0.80):
                continue
            if metadata["response_branch"] != "challenge_responsive":
                continue
            onset = _first_gaze_onset(rows)
            if onset is None:
                continue
            onset_row = next(
                row
                for row in rows
                if float(row["start_time_seconds"]) <= onset
                < float(row["end_time_seconds"]) + 1e-12
            )
            pre = [
                row
                for row in rows
                if onset - 2.0 <= float(row["start_time_seconds"]) < onset
            ]
            later = [
                row
                for row in rows
                if onset + 0.08 <= float(row["start_time_seconds"]) < onset + 0.8
            ]
            if len(pre) < 4 or not later:
                raise RuntimeError("retained fixed-K30 event has an incomplete window")
            pre_error = float(
                np.median([row["block_median_tracking_error_m"] for row in pre])
            )
            later_error = float(
                np.median([row["block_median_tracking_error_m"] for row in later])
            )
            baseline = float(np.median([row["requested_delta_k"] for row in pre]))
            eligible = bool(
                onset_row["mode"] == "therapy"
                and baseline > -0.8 + 1e-12
                and later_error > pre_error
            )
            audit = {
                "split": split,
                "episode_index": episode_index,
                "ability": ability,
                "initial_phase_rad": float(metadata["initial_phase_rad"]),
                "event_onset_seconds": onset,
                "event_start_mode": onset_row["mode"],
                "event_delta_k": baseline,
                "pre_event_median_tracking_error_m": pre_error,
                "later_mechanical_median_tracking_error_m": later_error,
                "later_minus_pre_tracking_error_m": later_error - pre_error,
                "reduction_headroom": baseline > -0.8 + 1e-12,
                "eligible": eligible,
            }
            screened.append(audit)
            if not eligible:
                continue
            source = int(metadata["gaze_source_sequence_index"])
            start_index = int(metadata["gaze_source_start_index"])
            period = (
                legacy72.VALIDATION_PERIOD
                if split == "validation_fixed_k30"
                else legacy72.TEST_PERIOD
            )
            event_id = (
                f"{split.removesuffix('_fixed_k30')}_source{source}_start{start_index}"
                f"_ability{int(round(ability * 100)):03d}_episode{episode_index}"
            )
            events.append(
                {
                    "event_id": event_id,
                    "source_split": split,
                    "source_index": source,
                    "source_start_index": start_index,
                    "ability": ability,
                    "response_branch": "challenge_responsive",
                    "low_recruitment_fraction": 0.5,
                    "initial_phase_rad": float(metadata["initial_phase_rad"]),
                    "trajectory_period_seconds": float(period),
                    "initial_tracking_error_m": float(metadata["initial_tracking_error_m"]),
                    "initial_endpoint_at_trajectory_center": True,
                    "declared_scenario_seed": _scenario_seed(split, episode_index),
                    "source_episode_index": episode_index,
                    "source_episode_seed": int(metadata["episode_seed"]),
                    "event_onset_seconds": onset,
                    "event_start_mode": onset_row["mode"],
                    "event_controller": "fixed_k30",
                    "event_delta_k": baseline,
                    "required_challenge_direction": -1,
                    "pre_event_median_tracking_error_m": pre_error,
                    "later_mechanical_median_tracking_error_m": later_error,
                    "later_minus_pre_tracking_error_m": later_error - pre_error,
                    "source_decision_trace": str(decision_path.resolve()),
                    "source_decision_trace_sha256": _sha256(decision_path),
                    "source_episode_table": str(episode_path.resolve()),
                    "source_episode_table_sha256": _sha256(episode_path),
                }
            )
    registration = {
        "project": "V10",
        "purpose": "policy-independent medium/high-ability frozen gaze gate",
        "registered_before_stratified_policy_evaluation": True,
        "selection_rule": {
            "source_controller": "fixed_k30",
            "abilities": [0.50, 0.80],
            "required_event_start_mode": "therapy",
            "pre_event_window_seconds": 2.0,
            "later_mechanical_window_seconds": [0.08, 0.8],
            "required_challenge_direction": "controlled reduction",
            "required_residual_headroom": "event baseline above delta_k=-0.8",
            "required_later_mechanical_change": "later median tracking error exceeds pre-event median",
            "policy_outputs_used_for_selection": False,
            "new_numerical_threshold_added": False,
        },
        "screened_candidates": screened,
        "events": events,
    }
    if len(events) != 4:
        raise RuntimeError(f"expected four retained eligible events, found {len(events)}")
    return registration


def _worker(task: dict[str, Any]) -> dict[str, str]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    condition = task["condition"]
    checkpoint = torch.load(task["checkpoint"], map_location="cpu", weights_only=False)
    config = (
        legacy72.approved_simulation_config("A")
        if condition == "A"
        else no_gaze._no_gaze_config()
    )
    learner = stage1._new_learner(config, int(checkpoint["observation_dim"]), device="cpu")
    learner.load_inference_state(checkpoint["learner"])
    event = dict(task["event"])
    event["response_branch"] = task["branch"]
    scenario = stage1._evaluation_scenario(event)
    label = task["label"]
    shard = stage1._evaluate_one(
        label=label,
        learner=learner,
        config=config,
        scenario=scenario,
        source=int(event["source_index"]),
        seed=int(task["reset_seed"]),
        output=Path(task["output"]),
        gaze_delay=int(task["gaze_delay"]),
    )
    return {"task_id": task["task_id"], "shard": str(shard.resolve())}


def _tasks(events: list[dict[str, Any]], output: Path) -> list[dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=False)
    tasks = []
    checkpoints = {
        "A": SMALL_ROOT / "A" / "small_policy.checkpoint.pt",
        "B": SMALL_ROOT / "B" / "small_policy.checkpoint.pt",
    }
    for event in events:
        event_id = event["event_id"]
        reset_seed = legacy72._seed(
            legacy72.TEST_SEED, int(event["source_index"]), 10, 2
        )
        variants = (
            ("A", "challenge_responsive", 0, "A_responsive"),
            ("B", "challenge_responsive", 0, "B_responsive"),
            ("A", "challenge_responsive", SHIFT_DECISIONS, "A_shifted_responsive"),
            ("A", "persistent_low", 0, "A_persistent"),
        )
        for condition, branch, delay, suffix in variants:
            task_id = f"{event_id}__{suffix}"
            tasks.append(
                {
                    "task_id": task_id,
                    "condition": condition,
                    "branch": branch,
                    "gaze_delay": delay,
                    "label": task_id,
                    "event": event,
                    "reset_seed": reset_seed,
                    "checkpoint": str(checkpoints[condition].resolve()),
                    "output": str(output.resolve()),
                }
            )
    return tasks


def _therapy_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    therapy = [row for row in rows if row["mode"] == "therapy"]
    if not therapy:
        return {
            "decision_count": 0,
            "median_delta_k": None,
            "patient_support_n": None,
            "robot_support_n": None,
            "patient_positive_power_w": None,
            "robot_positive_power_w": None,
        }
    duration = sum(float(row["end_time_seconds"]) - float(row["start_time_seconds"]) for row in therapy)
    return {
        "decision_count": len(therapy),
        "median_delta_k": float(np.median([row["requested_delta_k"] for row in therapy])),
        "patient_support_n": float(np.mean([row["block_mean_patient_active_task_support_n"] for row in therapy])),
        "robot_support_n": float(np.mean([row["block_mean_robot_task_support_n"] for row in therapy])),
        "patient_positive_power_w": float(
            sum(float(row["block_patient_active_task_positive_work_j"]) for row in therapy)
            / duration
        ),
        "robot_positive_power_w": float(
            sum(float(row["block_robot_task_positive_work_j"]) for row in therapy)
            / duration
        ),
    }


def _challenge_time(summary: dict[str, Any]) -> float:
    challenge = summary.get("challenge")
    return math.inf if challenge is None else float(challenge["start_time_seconds"])


def _analyse(
    registration: dict[str, Any], results: dict[str, Path], worker_count: int, runtime: float
) -> dict[str, Any]:
    rows = []
    ability_groups: dict[str, dict[float, float]] = {}
    for event in registration["events"]:
        event_id = event["event_id"]
        onset = float(event["event_onset_seconds"])
        traces = {}
        for suffix in ("A_responsive", "B_responsive", "A_shifted_responsive", "A_persistent"):
            trace, _ = stage1._load_trace(results[f"{event_id}__{suffix}"])
            traces[suffix] = trace
        onsets = {name: stage1._first_event_onset(trace) for name, trace in traces.items()}
        summaries = {
            "A": two_stage._condition_summary(traces["A_responsive"], onset, "challenge_responsive"),
            "B": two_stage._condition_summary(traces["B_responsive"], onset, "challenge_responsive"),
            "A_shifted": two_stage._condition_summary(traces["A_shifted_responsive"], onset, "challenge_responsive"),
            "A_persistent": two_stage._condition_summary(traces["A_persistent"], onset, "persistent_low"),
        }
        therapy = {name: _therapy_metrics(trace) for name, trace in traces.items()}
        group = f"source={event['source_index']}|phase={event['initial_phase_rad']:.12f}"
        ability_groups.setdefault(group, {})[float(event["ability"])] = float(
            therapy["A_responsive"]["median_delta_k"]
        )
        rows.append(
            {
                "event": event,
                "measured_onsets": onsets,
                "paired_onsets_exact": all(
                    value is not None and np.isclose(value, onset, atol=0.04, rtol=0.0)
                    for value in onsets.values()
                ),
                "summaries": summaries,
                "therapy_metrics": therapy,
            }
        )

    # Reuse the already-computed low-ability traces at the two exactly matched
    # source/phase contexts. No simulation is repeated for this reference.
    low_refs = {
        f"source=49|phase={math.pi / 4.0:.12f}": SMALL_ROOT / "paired_evaluation" / "source_49_A_challenge_responsive",
        f"source=60|phase={7.0 * math.pi / 4.0:.12f}": SMALL_ROOT / "paired_evaluation" / "source_60_A_challenge_responsive",
    }
    reused_low = {}
    for group, shard in low_refs.items():
        trace, _ = stage1._load_trace(shard)
        value = float(_therapy_metrics(trace)["median_delta_k"])
        ability_groups.setdefault(group, {})[0.20] = value
        reused_low[group] = {
            "source_shard": str(shard.resolve()),
            "source_decision_sha256": _sha256(shard / "decision.jsonl.gz"),
            "median_delta_k": value,
        }

    source49 = ability_groups[f"source=49|phase={math.pi / 4.0:.12f}"]
    source60 = ability_groups[f"source=60|phase={7.0 * math.pi / 4.0:.12f}"]
    responsive_a = [row["summaries"]["A"] for row in rows]
    responsive_b = [row["summaries"]["B"] for row in rows]
    responsive_shifted = [row["summaries"]["A_shifted"] for row in rows]
    persistent_a = [row["summaries"]["A_persistent"] for row in rows]
    gates = {
        "exact_four_policy_independent_medium_high_events": len(rows) == 4,
        "all_sixteen_frozen_sessions_complete": len(results) == 16,
        "all_event_onsets_reproduced": all(row["paired_onsets_exact"] for row in rows),
        "ability_allocation_has_headroom_source49": source49[0.80] < source49[0.20],
        "ability_allocation_orders_low_medium_high_source60": source60[0.20] > source60[0.50] > source60[0.80],
        "A_forms_controlled_challenge_on_all_eligible_events": all(
            item.get("challenge") is not None for item in responsive_a
        ),
        "A_challenges_earlier_than_B_on_majority": sum(
            _challenge_time(a) < _challenge_time(b)
            for a, b in zip(responsive_a, responsive_b, strict=True)
        ) > len(rows) / 2,
        "correctly_timed_A_precedes_shifted_A_on_all_events": all(
            _challenge_time(a) < _challenge_time(shifted)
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
            item.get("post_patient_support_n", -math.inf)
            > item.get("pre_patient_support_n", math.inf)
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
    return {
        "project": "V10",
        "configuration_revision": "V10-R20260807-04",
        "observation_contract": "1.0-immediate-task-frame-observable",
        "condition_A_observation_profile": "global_target_task_local_interaction_robot_force_gaze_applied_k",
        "condition_B_observation_profile": "global_target_task_local_interaction_robot_force_applied_k_no_gaze",
        "action_contract": "0.5-upper-range-calibrated",
        "action_profile": "k_coupled_d_fixed_m_dk_m080_p120",
        "timing_profile": "outer10hz_history4s_outcome0p5s",
        "scope": "fast frozen ability-stratified gaze and participation gate",
        "no_training_or_network_change": True,
        "condition_A_checkpoint_sha256": _sha256(
            SMALL_ROOT / "A" / "small_policy.checkpoint.pt"
        ),
        "condition_B_checkpoint_sha256": _sha256(
            SMALL_ROOT / "B" / "small_policy.checkpoint.pt"
        ),
        "evaluation_seed_rule": "V10 TEST_SEED, source index, 10, 2",
        "new_session_count": len(results),
        "reused_low_ability_session_count": len(reused_low),
        "worker_count": worker_count,
        "runtime_seconds": runtime,
        "registration": str(REGISTRATION.resolve()),
        "registration_sha256": _sha256(REGISTRATION),
        "events": rows,
        "ability_action_groups": {
            group: {str(ability): value for ability, value in sorted(values.items())}
            for group, values in ability_groups.items()
        },
        "reused_low_ability_provenance": reused_low,
        "gates": gates,
        "all_passed": all(gates.values()),
        "stop_decision": (
            "eligible_for_complete_A_then_matched_B_training"
            if all(gates.values())
            else "stop_before_training"
        ),
    }


def run(worker_count: int) -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    registration = _register_events()
    _write_json(REGISTRATION, registration)
    tasks = _tasks(registration["events"], OUTPUT / "frozen_shards")
    started = time.perf_counter()
    completed: dict[str, Path] = {}
    workers = min(max(1, int(worker_count)), len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_worker, task): task["task_id"] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            completed[result["task_id"]] = Path(result["shard"])
    report = _analyse(
        registration,
        completed,
        workers,
        time.perf_counter() - started,
    )
    _write_json(REPORT, report)
    return report


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    report = run(args.workers)
    print(
        json.dumps(
            {
                "all_passed": report["all_passed"],
                "runtime_seconds": report["runtime_seconds"],
                "ability_action_groups": report["ability_action_groups"],
                "gates": report["gates"],
                "stop_decision": report["stop_decision"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
