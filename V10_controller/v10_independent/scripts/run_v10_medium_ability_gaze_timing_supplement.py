"""Prospective medium-ability timing supplement for the corrected small A."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_v10_source60_start1097_one_grid_counterfactual as metrics  # noqa: E402
import evaluate_v10_eight_phase_processed_gaze_small_a as eight  # noqa: E402
import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_env.approved_simulation import assert_approved_simulation_config  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_MEDIUM_ABILITY_GAZE_TIMING_SUPPLEMENT_CONTRACT.md"
OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_MEDIUM_ABILITY_GAZE_TIMING_SUPPLEMENT_20260814"
SOURCE = 60
START = 1097
ABILITY = 0.50
PERIOD = 10.0
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
GRID_STEP = 0.025
PROBE_RESIDUAL = -GRID_STEP
PROBE_DECISIONS = common.TIMING.evidence_decisions


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _scenario(phase: float, branch: str, scenario_seed: int):
    event = {
        "ability": ABILITY,
        "response_branch": branch,
        "initial_phase_rad": float(phase),
        "trajectory_period_seconds": PERIOD,
        "initial_tracking_error_m": 0.080,
        "initial_endpoint_at_trajectory_center": True,
        "declared_scenario_seed": int(scenario_seed),
        "source_index": SOURCE,
        "source_start_index": START,
    }
    return stage1._evaluation_scenario(event)


def fixed_targets(config: Any, *, probe_start: int | None = None) -> np.ndarray:
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    values = np.full(
        common.TIMING.episode_decisions,
        float(contract.residual_to_normalized([0.0])[0]),
        dtype=np.float64,
    )
    if probe_start is not None:
        values[probe_start : probe_start + PROBE_DECISIONS] = float(
            contract.residual_to_normalized([PROBE_RESIDUAL])[0]
        )
    return values


def _run_fixed(
    *,
    output: Path,
    label: str,
    phase: float,
    branch: str,
    scenario_seed: int,
    reset_seed: int,
    probe_start: int | None = None,
) -> Path:
    shard = output / label
    shard.mkdir(parents=True, exist_ok=False)
    config = legacy72.approved_simulation_config("A")
    recorder = mechanism.RunRecorder(root=shard)
    env = common.single_scenario_env(
        config,
        _scenario(phase, branch, scenario_seed),
        scheduler_seed=reset_seed,
        allowed_gaze_trials={SOURCE},
        record=True,
    )
    try:
        common.run_episode(
            env=env,
            config=config,
            learner=None,
            replay=None,
            recorder=recorder,
            episode_index=0,
            split=label,
            exploration_targets=fixed_targets(config, probe_start=probe_start),
            deterministic=True,
            reset_seed=reset_seed,
        )
    finally:
        env.close()
        recorder.close()
    return shard


def _rows(shard: Path) -> list[dict[str, Any]]:
    with gzip.open(shard / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _first_onset(rows: list[dict[str, Any]]) -> float | None:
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


def _registration_candidate(phase: float, shard: Path) -> dict[str, Any]:
    rows = _rows(shard)
    onset = _first_onset(rows)
    if onset is None:
        return {"phase_rad": phase, "eligible": False, "reason": "no_gaze_onset"}
    onset_row = next(
        row
        for row in rows
        if float(row["start_time_seconds"]) <= onset < float(row["end_time_seconds"]) + 1e-12
    )
    pre = [
        row for row in rows if onset - 2.0 <= float(row["start_time_seconds"]) < onset
    ]
    later = [
        row
        for row in rows
        if onset + 0.08 <= float(row["start_time_seconds"]) < onset + 0.8
    ]
    if not pre or not later:
        raise RuntimeError("registration window incomplete")
    pre_error = float(np.median([row["block_median_tracking_error_m"] for row in pre]))
    later_error = float(np.median([row["block_median_tracking_error_m"] for row in later]))
    return {
        "phase_rad": float(phase),
        "shard": str(shard.resolve()),
        "decision_trace_sha256": _sha256(shard / "decision.jsonl.gz"),
        "event_onset_seconds": onset,
        "event_start_mode": onset_row["mode"],
        "pre_event_median_tracking_error_m": pre_error,
        "later_mechanical_median_tracking_error_m": later_error,
        "later_minus_pre_tracking_error_m": later_error - pre_error,
        "eligible": bool(onset_row["mode"] == "therapy" and later_error > pre_error),
    }


def _response_triggered(rows: list[dict[str, Any]]) -> bool:
    return any(
        any(bool(value) for value in row["candidate_response_triggered_trace"])
        for row in rows
    )


def _first_reduction(rows: list[dict[str, Any]], onset: float) -> tuple[float | None, float | None]:
    for row in rows:
        time = float(row["start_time_seconds"])
        if onset <= time < onset + 0.5 and float(row["requested_delta_k"]) <= -GRID_STEP + 1e-12:
            return time, float(row["requested_delta_k"])
    return None, None


def _configure_a() -> tuple[Any, Any, Path]:
    eight.current.CONTRACT = eight.CONTRACT
    eight.current.TRAINED = eight.TRAINED
    eight.current.TRAINING_REPORT = eight.TRAINING_REPORT
    eight.current._configure_base()
    learner_a, learner_b, base_path, _ = eight.current.base._learner()
    return learner_a, learner_b, Path(base_path)


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    config_a = legacy72.approved_simulation_config("A")
    config_b = no_gaze._no_gaze_config()
    config_checks = {
        "A": assert_approved_simulation_config(config_a, "A"),
        "B": assert_approved_simulation_config(config_b, "B"),
    }
    scenario_seed = legacy72._seed(legacy72.TEST_SEED, SOURCE, START, 50)
    reset_seed = legacy72._seed(legacy72.TEST_SEED, SOURCE, 10, 2)

    candidates = []
    for index, phase in enumerate(PHASES):
        shard = _run_fixed(
            output=output,
            label=f"registration_phase_{index}",
            phase=phase,
            branch="challenge_responsive",
            scenario_seed=scenario_seed,
            reset_seed=reset_seed,
        )
        candidates.append(_registration_candidate(phase, shard))
    eligible = [row for row in candidates if row["eligible"]]
    registration = {
        "project": "V10",
        "contract": str(CONTRACT.resolve()),
        "registered_before_any_A_run": True,
        "A_output_used_for_selection": False,
        "source_index": SOURCE,
        "source_start_index": START,
        "ability": ABILITY,
        "phases_in_frozen_order": list(PHASES),
        "candidates": candidates,
        "selected": eligible[0] if eligible else None,
    }
    _write_json(output / "registration.json", registration)
    if not eligible:
        report = {
            "registration": registration,
            "network_updates": 0,
            "all_passed": False,
            "stop_decision": "stop_no_policy_independent_medium_event",
            "acceleration_authorized": False,
        }
        assert_patient_specific_primary_gates({"registration_integrity": True})
        _write_json(output / "report.json", report)
        return report

    selected = eligible[0]
    phase = float(selected["phase_rad"])
    onset = float(selected["event_onset_seconds"])
    probe_start = int(math.ceil((onset - 1e-12) / common.TIMING.decision_seconds))
    probe_rows = {}
    probe_shards = {}
    for branch in ("challenge_responsive", "persistent_low"):
        shard = _run_fixed(
            output=output,
            label=f"benefit_probe_{branch}",
            phase=phase,
            branch=branch,
            scenario_seed=scenario_seed,
            reset_seed=reset_seed,
            probe_start=probe_start,
        )
        probe_shards[branch] = str(shard.resolve())
        probe_rows[branch] = _rows(shard)
    responsive_probe = metrics._window_summary(probe_rows["challenge_responsive"], onset)
    persistent_probe = metrics._window_summary(probe_rows["persistent_low"], onset)
    benefit_gates = {
        "responsive_probe_complete_finite": responsive_probe["all_finite"],
        "persistent_probe_complete_finite": persistent_probe["all_finite"],
        "responsive_response_triggered": _response_triggered(
            probe_rows["challenge_responsive"]
        ),
        "persistent_does_not_manufacture_response": not _response_triggered(
            probe_rows["persistent_low"]
        ),
        "responsive_patient_impulse_higher": responsive_probe[
            "patient_task_support_impulse_n_s"
        ]
        > persistent_probe["patient_task_support_impulse_n_s"],
        "responsive_patient_positive_work_higher": responsive_probe[
            "patient_positive_work_j"
        ]
        > persistent_probe["patient_positive_work_j"],
        "responsive_robot_impulse_lower": responsive_probe[
            "robot_task_support_impulse_n_s"
        ]
        < persistent_probe["robot_task_support_impulse_n_s"],
    }
    assert_patient_specific_primary_gates(benefit_gates)
    benefit_probe = {
        "probe_delta_k": PROBE_RESIDUAL,
        "probe_start_decision": probe_start,
        "probe_duration_seconds": PROBE_DECISIONS * common.TIMING.decision_seconds,
        "shards": probe_shards,
        "responsive": responsive_probe,
        "persistent": persistent_probe,
        "gates": benefit_gates,
        "all_passed": all(benefit_gates.values()),
    }
    if not benefit_probe["all_passed"]:
        report = {
            "registration": registration,
            "benefit_probe": benefit_probe,
            "network_updates": 0,
            "all_passed": False,
            "stop_decision": "stop_medium_event_has_no_demonstrated_rehabilitation_benefit",
            "acceleration_authorized": False,
        }
        _write_json(output / "report.json", report)
        return report

    learner_a, learner_b, b_checkpoint = _configure_a()
    a_checkpoint = eight.TRAINED
    hashes_before = {"A": _sha256(a_checkpoint), "B": _sha256(b_checkpoint)}
    event = {
        "event_id": "medium_source60_start1097_prospective",
        "ability": ABILITY,
        "response_branch": "challenge_responsive",
        "initial_phase_rad": phase,
        "trajectory_period_seconds": PERIOD,
        "initial_tracking_error_m": 0.080,
        "initial_endpoint_at_trajectory_center": True,
        "declared_scenario_seed": scenario_seed,
        "source_index": SOURCE,
        "source_start_index": START,
        "event_onset_seconds": onset,
    }
    scenario = _scenario(phase, "challenge_responsive", scenario_seed)
    shards = {
        "A_correct": stage1._evaluate_one(
            label="medium_A_correct",
            learner=learner_a,
            config=config_a,
            scenario=scenario,
            source=SOURCE,
            seed=reset_seed,
            output=output,
            gaze_delay=0,
        ),
        "A_shifted": stage1._evaluate_one(
            label="medium_A_shifted",
            learner=learner_a,
            config=config_a,
            scenario=scenario,
            source=SOURCE,
            seed=reset_seed,
            output=output,
            gaze_delay=stage1.SHIFT_DECISIONS,
        ),
        "B": stage1._evaluate_one(
            label="medium_B",
            learner=learner_b,
            config=config_b,
            scenario=scenario,
            source=SOURCE,
            seed=reset_seed,
            output=output,
            gaze_delay=0,
        ),
    }
    traces = {name: _rows(path) for name, path in shards.items()}
    reductions = {name: _first_reduction(rows, onset) for name, rows in traces.items()}
    summaries = {name: metrics._window_summary(rows, onset) for name, rows in traces.items()}
    hashes_after = {"A": _sha256(a_checkpoint), "B": _sha256(b_checkpoint)}
    a_time, a_action = reductions["A_correct"]
    shifted_time, _ = reductions["A_shifted"]
    b_time, _ = reductions["B"]
    timing_gates = {
        "A_checkpoint_unchanged": hashes_before["A"] == hashes_after["A"],
        "B_checkpoint_unchanged": hashes_before["B"] == hashes_after["B"],
        "correct_A_forms_controlled_reduction": a_time is not None,
        "correct_A_precedes_shifted_A": a_time is not None
        and (shifted_time is None or a_time + 1e-12 < shifted_time),
        "correct_A_precedes_B": a_time is not None
        and (b_time is None or a_time + 1e-12 < b_time),
        "correct_A_reduction_is_at_least_one_grid_step": a_action is not None
        and a_action <= -GRID_STEP + 1e-12,
        "correct_A_triggers_patient_response": _response_triggered(traces["A_correct"]),
        "all_conditions_complete_finite": all(row["all_finite"] for row in summaries.values()),
        "all_conditions_zero_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in summaries.values()
        ),
    }
    assert_patient_specific_primary_gates(timing_gates)
    report = {
        "project": "V10",
        "contract": str(CONTRACT.resolve()),
        "simulation_config": config_checks,
        "registration": registration,
        "registration_sha256": _sha256(output / "registration.json"),
        "benefit_probe": benefit_probe,
        "event": event,
        "network_updates": 0,
        "checkpoint_hashes_before": hashes_before,
        "checkpoint_hashes_after": hashes_after,
        "shards": {name: str(path.resolve()) for name, path in shards.items()},
        "first_reductions": {
            name: {"time_seconds": value[0], "delta_k": value[1]}
            for name, value in reductions.items()
        },
        "four_second_outcomes": summaries,
        "timing_gates": timing_gates,
        "all_passed": all(timing_gates.values()),
        "stop_decision": (
            "medium_timing_passed_start_acceleration_test"
            if all(timing_gates.values())
            else "stop_before_acceleration"
        ),
        "acceleration_authorized": all(timing_gates.values()),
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
                "selected": report["registration"]["selected"],
                "benefit_probe": report.get("benefit_probe", {}).get("gates"),
                "timing_gates": report.get("timing_gates"),
                "all_passed": report["all_passed"],
                "stop_decision": report["stop_decision"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
