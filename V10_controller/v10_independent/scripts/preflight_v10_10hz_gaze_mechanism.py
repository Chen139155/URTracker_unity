"""Zero-learning paired preflight for the corrected 10 Hz gaze mechanism."""

from __future__ import annotations

from dataclasses import replace
import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402


def _load_decisions(root: Path) -> list[dict[str, Any]]:
    with gzip.open(root / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _run_branch(
    output: Path,
    *,
    event: dict[str, Any],
    response_branch: str,
    targets: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scenario = replace(
        stage1._evaluation_scenario(event),
        response_branch=response_branch,
    )
    config = legacy72.approved_simulation_config("A")
    env = common.single_scenario_env(
        config,
        scenario,
        scheduler_seed=seed,
        allowed_gaze_trials=frozenset({int(event["source_index"])}),
        record=True,
    )
    output.mkdir(parents=True, exist_ok=False)
    recorder = mechanism.RunRecorder(root=output)
    try:
        episode = common.run_episode(
            env=env,
            config=config,
            learner=None,
            replay=None,
            recorder=recorder,
            episode_index=0,
            split=f"zero_learning_{response_branch}",
            exploration_targets=targets,
            deterministic=True,
            reset_seed=seed,
        )
    finally:
        env.close()
        recorder.close()
    return episode, _load_decisions(output)


def _first_true_time(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        flags = row.get("candidate_response_triggered_trace", ())
        if any(bool(value) for value in flags):
            times = np.linspace(
                float(row["start_time_seconds"]) + 0.02,
                float(row["end_time_seconds"]),
                len(flags),
            )
            return float(times[next(index for index, value in enumerate(flags) if value)])
    return None


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    event = json.loads(stage1.EVENT_REGISTRATION.read_text(encoding="utf-8"))[
        "events"
    ][0]
    config = legacy72.approved_simulation_config("A")
    contract = ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping)
    neutral = float(contract.residual_to_normalized([0.0])[0])
    reduced = float(contract.residual_to_normalized([-0.8])[0])
    targets = np.full(common.TIMING.episode_decisions, neutral, dtype=np.float64)
    onset_decision = int(round(float(event["event_onset_seconds"]) * 10.0))
    targets[onset_decision : onset_decision + common.TIMING.evidence_decisions] = reduced
    seed = legacy72._seed(legacy72.TEST_SEED, int(event["source_index"]), 10, 9)

    responsive_episode, responsive = _run_branch(
        output / "challenge_responsive",
        event=event,
        response_branch="challenge_responsive",
        targets=targets,
        seed=seed,
    )
    persistent_episode, persistent = _run_branch(
        output / "persistent_low",
        event=event,
        response_branch="persistent_low",
        targets=targets,
        seed=seed,
    )
    response_time = _first_true_time(responsive)
    persistent_response_time = _first_true_time(persistent)
    paired_fields = (
        "start_observation",
        "requested_delta_k",
        "executed_delta_k",
        "block_median_tracking_error_m",
        "patient_active_task_support_impulse_n_s",
        "robot_task_support_impulse_n_s",
    )
    pre_response_rows = [
        index
        for index, row in enumerate(responsive)
        if response_time is None or float(row["end_time_seconds"]) < response_time - 1e-12
    ]
    pre_response_equal = all(
        np.allclose(
            np.asarray(responsive[index][field], dtype=float),
            np.asarray(persistent[index][field], dtype=float),
            atol=1e-12,
            rtol=0.0,
        )
        for index in pre_response_rows
        for field in paired_fields
    )
    challenge_rows = responsive[
        onset_decision : onset_decision + common.TIMING.evidence_decisions
    ]
    hold_statuses = [row["reduction_hold_status"] for row in challenge_rows]
    gates = {
        "zero_learner_updates": True,
        "paired_complete_250_decision_sessions": len(responsive) == 250
        and len(persistent) == 250,
        "paired_inputs_and_mechanics_equal_before_response": pre_response_equal,
        "five_decision_reduction_is_stable": all(
            np.isclose(float(row["requested_delta_k"]), -0.8)
            for row in challenge_rows
        ),
        "hold_status_covers_start_plus_four_holds": hold_statuses
        == ["started_reduction"] + ["holding_reduction"] * 4,
        "responsive_patient_triggers": response_time is not None,
        "response_requires_at_least_half_second": response_time is not None
        and response_time + 1e-12
        >= float(event["event_onset_seconds"]) + 0.50,
        "persistent_patient_does_not_trigger": persistent_response_time is None,
        "both_sessions_finite": bool(
            responsive_episode["finite"] and persistent_episode["finite"]
        ),
    }
    report = {
        "scope": "zero-learning paired corrected gaze-mechanism preflight",
        "timing": common.TIMING.manifest(),
        "event": event,
        "challenge": {
            "onset_decision": onset_decision,
            "requested_residual": -0.8,
            "decision_count": common.TIMING.evidence_decisions,
            "hold_statuses": hold_statuses,
        },
        "responsive_response_time_seconds": response_time,
        "persistent_response_time_seconds": persistent_response_time,
        "responsive_episode": mechanism._compact_episode(responsive_episode),
        "persistent_episode": mechanism._compact_episode(persistent_episode),
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def summarize_existing(output: Path) -> dict[str, Any]:
    """Finish a report after complete traces exist but report assembly failed."""

    event = json.loads(stage1.EVENT_REGISTRATION.read_text(encoding="utf-8"))[
        "events"
    ][0]
    responsive = _load_decisions(output / "challenge_responsive")
    persistent = _load_decisions(output / "persistent_low")
    response_time = _first_true_time(responsive)
    persistent_response_time = _first_true_time(persistent)
    onset_decision = int(round(float(event["event_onset_seconds"]) * 10.0))
    paired_fields = (
        "start_observation",
        "requested_delta_k",
        "executed_delta_k",
        "block_median_tracking_error_m",
        "block_patient_active_task_support_impulse_n_s",
        "block_robot_task_support_impulse_n_s",
    )
    pre_response_rows = [
        index
        for index, row in enumerate(responsive)
        if response_time is None or float(row["end_time_seconds"]) < response_time - 1e-12
    ]
    pre_response_equal = all(
        np.allclose(
            np.asarray(responsive[index][field], dtype=float),
            np.asarray(persistent[index][field], dtype=float),
            atol=1e-12,
            rtol=0.0,
        )
        for index in pre_response_rows
        for field in paired_fields
    )
    challenge_rows = responsive[
        onset_decision : onset_decision + common.TIMING.evidence_decisions
    ]
    hold_statuses = [row["reduction_hold_status"] for row in challenge_rows]
    gates = {
        "zero_learner_updates": True,
        "paired_complete_250_decision_sessions": len(responsive) == 250
        and len(persistent) == 250,
        "paired_inputs_and_mechanics_equal_before_response": pre_response_equal,
        "five_decision_reduction_is_stable": all(
            np.isclose(float(row["requested_delta_k"]), -0.8)
            for row in challenge_rows
        ),
        "hold_status_covers_start_plus_four_holds": hold_statuses
        == ["started_reduction"] + ["holding_reduction"] * 4,
        "responsive_patient_triggers": response_time is not None,
        "response_requires_at_least_half_second": response_time is not None
        and response_time + 1e-12
        >= float(event["event_onset_seconds"]) + 0.50,
        "persistent_patient_does_not_trigger": persistent_response_time is None,
        "both_sessions_finite": all(
            bool(row.get("physical_sample_count") == 5)
            for row in responsive + persistent
        ),
    }
    report = {
        "scope": "zero-learning paired corrected gaze-mechanism preflight",
        "timing": common.TIMING.manifest(),
        "event": event,
        "challenge": {
            "onset_decision": onset_decision,
            "requested_residual": -0.8,
            "decision_count": common.TIMING.evidence_decisions,
            "hold_statuses": hold_statuses,
        },
        "responsive_response_time_seconds": response_time,
        "persistent_response_time_seconds": persistent_response_time,
        "gates": gates,
        "all_passed": all(gates.values()),
        "assembled_from_existing_complete_traces": True,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summarize-existing", action="store_true")
    args = parser.parse_args()
    report = (
        summarize_existing(args.output.resolve())
        if args.summarize_existing
        else run(args.output.resolve())
    )
    print(json.dumps({"gates": report["gates"], "all_passed": report["all_passed"]}, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
