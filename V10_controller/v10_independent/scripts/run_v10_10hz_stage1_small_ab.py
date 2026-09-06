"""Compressed Stage-1 A/B training and frozen early-gaze evaluation."""

from __future__ import annotations

from dataclasses import asdict, replace
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_v10_10hz_parallel as parallel  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    action_conditioned_training_scenarios,
)
from v10_candidates.device_continuous_task_first_sac import (  # noqa: E402
    DeviceContinuousTaskFirstSAC,
)
from v10_policy.outer_10hz_replay import Outer10HzLevelReplay  # noqa: E402
from v10_env.approved_simulation import (  # noqa: E402
    assert_approved_simulation_config,
    effective_simulation_manifest,
)


SMALL_UPDATES = 2_880
SHIFT_DECISIONS = 5
EVENT_REGISTRATION = (
    ROOT / "reports" / "E8_V10_10HZ_FROZEN_GAZE_EVENT_REGISTRATION_20260813.json"
)
REUSABLE_B_ROOT = ROOT / "reports" / "E8_V10_10HZ_STAGE1_SMALL_AB_20260813" / "B"


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value).__name__)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def small_scenarios():
    return action_conditioned_training_scenarios(
        abilities=legacy72.ABILITIES,
        response_branches=legacy72.BRANCHES,
        phases_rad=(0.0, math.pi),
        periods_seconds=(8.0,),
        initial_tracking_error_m=legacy72.previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=legacy72._seed(legacy72.SCENARIO_SEED, 10, 1),
    )


def _new_learner(config: Any, observation_dim: int, *, device: str):
    return DeviceContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(
            config.action_profile,
            parameter_mapping=config.impedance_parameter_mapping,
        ),
        seed=legacy72.TRAIN_SEED,
        gamma=common.TIMING.learner_gamma,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
        device=device,
    )


def _train_condition(
    condition: str,
    output: Path,
    scenarios: tuple,
    worker_count: int,
) -> tuple[Any, dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=False)
    config = (
        legacy72.approved_simulation_config("A")
        if condition == "A"
        else no_gaze._no_gaze_config()
    )
    simulation_config = assert_approved_simulation_config(config, condition)
    probe = common.single_scenario_env(
        config,
        scenarios[0],
        scheduler_seed=legacy72.SCHEDULER_SEED,
        allowed_gaze_trials=legacy72.TRAIN_GAZE,
        record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    learner = _new_learner(config, observation_dim, device="cuda")
    levels = tuple(legacy72.level_key(scenario) for scenario in scenarios)
    replay = Outer10HzLevelReplay(
        observation_dim,
        levels,
        condition=condition,
        seed=legacy72.TRAIN_SEED,
        capacity=8_192,
    )
    items = parallel.build_work_items(
        scenarios=scenarios,
        global_episode_start=0,
        shard_root=output / "training_shards",
        split=f"stage1_small_{condition}",
        exploration=True,
    )
    collection = parallel.collect_parallel(
        config=config,
        learner=learner,
        replay=replay,
        items=items,
        allowed_gaze_trials=legacy72.TRAIN_GAZE,
        worker_count=worker_count,
    )
    role_counts = replay.counts_by_role()
    if condition == "A" and (
        role_counts["gaze_actionable"] <= 0
        or role_counts["gaze_consequence"] <= 0
    ):
        raise RuntimeError(
            "condition A collection has no actionable/consequence gaze replay; "
            "refusing every learner update"
        )
    if condition == "B" and (
        role_counts["gaze_actionable"] != 0
        or role_counts["gaze_consequence"] != 0
    ):
        raise RuntimeError(
            "condition B retained gaze-event roles; refusing every learner update"
        )
    replay.reset_sample_cycles()
    update_rows = []
    for _ in range(SMALL_UPDATES):
        update = learner.update(replay.sample_equal(1))
        if not update.all_finite:
            raise RuntimeError(f"condition {condition} produced a non-finite update")
        if learner.update_count in {1, SMALL_UPDATES} or learner.update_count % 480 == 0:
            update_rows.append({"update_index": learner.update_count, **asdict(update)})
    checkpoint = output / "small_policy.checkpoint.pt"
    torch.save(
        {
            "condition": condition,
            "timing": common.TIMING.manifest(),
            "observation_dim": observation_dim,
            "simulation_config": simulation_config["effective"],
            "updates": learner.update_count,
            "learner": learner.state_dict(),
        },
        checkpoint,
    )
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restored = _new_learner(config, observation_dim, device="cuda")
    restored.load_training_state(loaded["learner"])
    gates = {
        "exact_18_episodes": collection["episode_count"] == 18,
        "exact_4500_logged_decisions": collection["logged_decision_count"] == 4_500,
        "exact_4428_replay_transitions": collection["replay_transition_count"] == 4_428,
        "exact_22500_physical_samples": collection["physical_sample_count"] == 22_500,
        "exact_2880_cuda_updates": learner.update_count == SMALL_UPDATES,
        "checkpoint_resume_exact_update_count": restored.update_count == SMALL_UPDATES,
        "all_episodes_finite": all(
            row["finite"] and not row["numerical_failure"]
            for row in collection["episodes"]
        ),
        "recovery_and_therapy_both_present": all(
            row["mode_counts"].get("recovery", 0) > 0
            and row["mode_counts"].get("therapy", 0) > 0
            for row in collection["episodes"]
        ),
    }
    report = {
        "condition": condition,
        "config_observation_profile": config.observation_profile,
        "simulation_config": simulation_config,
        "observation_dim": observation_dim,
        "collection": collection,
        "replay_counts_by_role": role_counts,
        "update_snapshots": update_rows,
        "checkpoint": str(checkpoint.resolve()),
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    _write_json(output / "training_report.json", report)
    if not report["all_passed"]:
        raise RuntimeError(f"condition {condition} small training gate failed")
    return restored, report


def _load_reusable_b(root: Path) -> tuple[Any, dict[str, Any]]:
    report_path = root / "training_report.json"
    checkpoint_path = root / "small_policy.checkpoint.pt"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    roles = report.get("replay_counts_by_role", {})
    gates = report.get("gates", {})
    valid = (
        report.get("condition") == "B"
        and int(report.get("observation_dim", -1)) == 12
        and bool(report.get("all_passed", False))
        and gates
        and all(bool(value) for value in gates.values())
        and roles == {
            "gaze_actionable": 0,
            "gaze_consequence": 0,
            "ordinary_closed_loop": 4_428,
        }
    )
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    expected_simulation = effective_simulation_manifest(no_gaze._no_gaze_config())
    valid = valid and (
        loaded.get("condition") == "B"
        and int(loaded.get("observation_dim", -1)) == 12
        and int(loaded.get("updates", -1)) == SMALL_UPDATES
        and loaded.get("timing") == common.TIMING.manifest()
        and loaded.get("simulation_config") == expected_simulation
    )
    if not valid:
        raise RuntimeError("existing B small artifact is not reusable under Stage 1")
    config = no_gaze._no_gaze_config()
    learner = _new_learner(config, 12, device="cuda")
    learner.load_training_state(loaded["learner"])
    reused = dict(report)
    reused["reused_without_retraining"] = True
    reused["source_training_report"] = str(report_path.resolve())
    reused["source_training_report_sha256"] = _sha256(report_path)
    reused["source_checkpoint"] = str(checkpoint_path.resolve())
    reused["source_checkpoint_sha256"] = _sha256(checkpoint_path)
    return learner, reused


def _registered_events() -> tuple[dict[str, Any], ...]:
    registration = json.loads(EVENT_REGISTRATION.read_text(encoding="utf-8"))
    if not registration.get("registered_before_corrected_A_or_B_evaluation", False):
        raise RuntimeError("gaze-event registration was not frozen before evaluation")
    events = tuple(registration["events"])
    if len(events) != 2 or any(
        int(event["required_assistance_direction"]) != 1
        or event["event_start_mode"] != "therapy"
        or not np.isclose(float(event["event_delta_k"]), 0.0)
        or float(event["post_minus_pre_tracking_error_m"]) <= 0.0
        for event in events
    ):
        raise RuntimeError("registered gaze events do not satisfy frozen eligibility")
    return events


def _evaluation_scenario(event: dict[str, Any]):
    scenario = action_conditioned_training_scenarios(
        abilities=(float(event["ability"]),),
        response_branches=(str(event["response_branch"]),),
        phases_rad=(float(event["initial_phase_rad"]),),
        periods_seconds=(float(event["trajectory_period_seconds"]),),
        initial_tracking_error_m=float(event["initial_tracking_error_m"]),
        initial_endpoint_at_trajectory_center=bool(
            event["initial_endpoint_at_trajectory_center"]
        ),
        seed_namespace=0,
    )[0]
    return replace(
        scenario,
        seed=int(event["declared_scenario_seed"]),
        required_gaze_source_index=int(event["source_index"]),
        required_gaze_start_index=int(event["source_start_index"]),
    )


def _evaluate_one(
    *,
    label: str,
    learner: Any,
    config: Any,
    scenario: Any,
    source: int,
    seed: int,
    output: Path,
    gaze_delay: int = 0,
) -> Path:
    shard = output / f"source_{source}_{label}"
    shard.mkdir(parents=True, exist_ok=False)
    recorder = mechanism.RunRecorder(root=shard)
    env = common.single_scenario_env(
        config,
        scenario,
        scheduler_seed=seed,
        allowed_gaze_trials=frozenset({source}),
        record=True,
    )
    try:
        common.run_episode(
            env=env,
            config=config,
            learner=learner,
            replay=None,
            recorder=recorder,
            episode_index=source,
            split=f"stage1_frozen_{label}",
            exploration_targets=None,
            deterministic=True,
            reset_seed=seed,
            gaze_observation_delay_decisions=gaze_delay,
        )
    finally:
        env.close()
        recorder.close()
    return shard


def _load_trace(shard: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    with gzip.open(shard / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        decisions = [json.loads(line) for line in stream]
    with (shard / "events.csv").open(newline="", encoding="utf-8") as stream:
        events = list(csv.DictReader(stream))
    return decisions, events


def _first_event_onset(decisions: list[dict[str, Any]]) -> float | None:
    previous = "normal"
    for row in decisions:
        times = np.linspace(
            float(row["start_time_seconds"]) + 0.02,
            float(row["end_time_seconds"]),
            len(row["gaze_attention_state_trace"]),
        )
        for time_seconds, state in zip(times, row["gaze_attention_state_trace"]):
            if state != "normal" and previous == "normal":
                return float(time_seconds)
            previous = state
    return None


def _mechanical_vector(row: dict[str, Any]) -> np.ndarray:
    observation = np.asarray(row["start_observation"], dtype=float)
    return observation[1:] if len(observation) == 13 else observation


def _response(
    decisions: list[dict[str, Any]], onset: float, *, required_direction: int
) -> dict[str, Any]:
    pre = [
        row for row in decisions
        if onset - 2.0 <= float(row["start_time_seconds"]) < onset
    ]
    post = [
        row for row in decisions
        if onset <= float(row["start_time_seconds"]) < onset + 2.0
    ]
    if len(pre) < 5 or len(post) < 2:
        return {"eligible": False, "reason": "insufficient quiet/post window"}
    actions = np.asarray([row["requested_delta_k"] for row in pre], dtype=float)
    center = float(np.median(actions))
    mad = float(np.median(np.abs(actions - center)))
    boundary = max(3.0 * 1.4826 * mad, 0.02)
    later = [
        row for row in decisions
        if onset + 0.08 <= float(row["start_time_seconds"]) < onset + 0.8
    ]
    pre_error = float(np.median([row["block_median_tracking_error_m"] for row in pre]))
    later_error = float(np.median([row["block_median_tracking_error_m"] for row in later]))
    direction = float(required_direction)
    first = None
    for index in range(len(post) - 1):
        pair = post[index : index + 2]
        changes = direction * (
            np.asarray([row["requested_delta_k"] for row in pair], dtype=float) - center
        )
        if np.all(changes > boundary):
            first = float(pair[0]["start_time_seconds"])
            break
    mechanical = np.asarray([_mechanical_vector(row) for row in pre], dtype=float)
    mechanical_center = np.median(mechanical, axis=0)
    mechanical_mad = np.median(np.abs(mechanical - mechanical_center), axis=0)
    mechanical_scale = np.maximum(1.4826 * mechanical_mad, 1e-3)
    divergence = None
    for row in post:
        score = float(np.max(np.abs(_mechanical_vector(row) - mechanical_center) / mechanical_scale))
        if score > 3.0:
            divergence = float(row["start_time_seconds"])
            break
    recovery_rows = [
        row for row in decisions
        if onset + 1.0 <= float(row["start_time_seconds"]) < onset + 4.0
    ]
    withdrew = bool(
        recovery_rows
        and np.median([row["requested_delta_k"] for row in recovery_rows[-5:]])
        < center + direction * boundary
    ) if direction > 0 else bool(recovery_rows)
    return {
        "response_detected": first is not None,
        "quiet_action_median": center,
        "quiet_action_boundary": boundary,
        "required_assistance_direction": int(direction),
        "response_time_seconds": first,
        "mechanical_divergence_time_seconds": divergence,
        "response_latency_seconds": None if first is None else first - onset,
        "pre_error_m": pre_error,
        "later_error_m": later_error,
        "withdrew_after_recovery": withdrew,
    }


def _frozen_evaluation(
    output: Path, learner_a: Any, learner_b: Any
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    config_a = legacy72.approved_simulation_config("A")
    config_b = no_gaze._no_gaze_config()
    rows = []
    registered = _registered_events()
    for event in registered:
        source = int(event["source_index"])
        scenario = _evaluation_scenario(event)
        seed = legacy72._seed(legacy72.TEST_SEED, source, 10, 1)
        shards = {
            "A": _evaluate_one(
                label="A", learner=learner_a, config=config_a, scenario=scenario,
                source=source, seed=seed, output=output,
            ),
            "B": _evaluate_one(
                label="B", learner=learner_b, config=config_b, scenario=scenario,
                source=source, seed=seed, output=output,
            ),
            "A_shifted": _evaluate_one(
                label="A_shifted", learner=learner_a, config=config_a,
                scenario=scenario, source=source, seed=seed, output=output,
                gaze_delay=SHIFT_DECISIONS,
            ),
        }
        traces = {label: _load_trace(shard)[0] for label, shard in shards.items()}
        onsets = [_first_event_onset(trace) for trace in traces.values()]
        onset = onsets[0]
        row = {
            "event_id": event["event_id"],
            "source": source,
            "source_start_index": int(event["source_start_index"]),
            "registered_onset_seconds": float(event["event_onset_seconds"]),
            "onset_seconds": onset,
            "paired_onsets_equal": onset is not None and all(
                value is not None and np.isclose(value, onset, atol=1e-9, rtol=0.0)
                for value in onsets
            ) and np.isclose(
                onset, float(event["event_onset_seconds"]), atol=0.04, rtol=0.0
            ),
            "registered_eligibility": {
                "event_start_mode": event["event_start_mode"],
                "event_delta_k": event["event_delta_k"],
                "post_minus_pre_tracking_error_m": event[
                    "post_minus_pre_tracking_error_m"
                ],
                "required_assistance_direction": event[
                    "required_assistance_direction"
                ],
            },
            "conditions": {},
        }
        if onset is not None:
            row["conditions"] = {
                label: _response(
                    trace,
                    onset,
                    required_direction=int(event["required_assistance_direction"]),
                )
                for label, trace in traces.items()
            }
        rows.append(row)
    eligible = [
        row for row in rows
        if row["paired_onsets_equal"]
    ]
    earlier = [
        row["conditions"]["A"].get("response_time_seconds") is not None
        and (
            row["conditions"]["B"].get("response_time_seconds") is None
            or row["conditions"]["A"]["response_time_seconds"]
        < row["conditions"]["B"]["response_time_seconds"]
        )
        for row in eligible
    ]
    shifted_delayed = [
        row["conditions"]["A"].get("response_time_seconds") is not None
        and (
            row["conditions"]["A_shifted"].get("response_time_seconds") is None
            or row["conditions"]["A_shifted"]["response_time_seconds"]
        > row["conditions"]["A"]["response_time_seconds"]
        )
        for row in eligible
    ]
    a_latencies = [
        row["conditions"]["A"]["response_latency_seconds"]
        for row in eligible
        if row["conditions"]["A"].get("response_latency_seconds") is not None
    ]
    b_latencies = [
        row["conditions"]["B"].get("response_latency_seconds")
        if row["conditions"]["B"].get("response_latency_seconds") is not None
        else 2.0
        for row in eligible
    ]
    gates = {
        "both_registered_events_reproduced_exactly": len(eligible) == len(registered),
        "median_A_response_precedes_mechanical_divergence": bool(
            len(a_latencies) == len(registered) and np.median([
                row["conditions"]["A"]["response_time_seconds"]
                - row["conditions"]["B"]["mechanical_divergence_time_seconds"]
                for row in eligible
                if row["conditions"]["A"].get("response_time_seconds") is not None
                and row["conditions"]["B"].get("mechanical_divergence_time_seconds")
                is not None
            ]) < 0.0
        ),
        "A_earlier_than_B_strict_majority_sources": bool(
            earlier and sum(earlier) > len(earlier) / 2
        ),
        "A_lower_source_median_latency": bool(
            a_latencies and np.median(a_latencies) < np.median(b_latencies)
        ),
        "shifted_A_removes_or_delays_early_response": bool(
            shifted_delayed and all(shifted_delayed)
        ),
        "A_withdraws_after_recovery": bool(
            eligible and all(row["conditions"]["A"]["withdrew_after_recovery"] for row in eligible)
        ),
    }
    return {
        "registration": str(EVENT_REGISTRATION.resolve()),
        "sources": rows,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def run(
    output: Path,
    worker_count: int,
    *,
    reusable_b_root: Path | None = REUSABLE_B_ROOT,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    scenarios = small_scenarios()
    if len(scenarios) != 18:
        raise RuntimeError("small contract requires exactly 18 scenarios")
    learner_a, report_a = _train_condition("A", output / "A", scenarios, worker_count)
    if reusable_b_root is None:
        learner_b, report_b = _train_condition(
            "B", output / "B", scenarios, worker_count
        )
    else:
        learner_b, report_b = _load_reusable_b(reusable_b_root.resolve())
    frozen = _frozen_evaluation(output / "frozen_evaluation", learner_a, learner_b)
    report = {
        "scope": "compressed 10 Hz Stage-1 small A/B gate",
        "timing": common.TIMING.manifest(),
        "small_updates_per_condition": SMALL_UPDATES,
        "registered_event_ids": [event["event_id"] for event in _registered_events()],
        "A_training": report_a,
        "B_training": report_b,
        "frozen_early_response": frozen,
        "all_passed": report_a["all_passed"] and report_b["all_passed"] and frozen["all_passed"],
    }
    _write_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--retrain-b",
        action="store_true",
        help="retrain B instead of reusing the already passed small B artifact",
    )
    args = parser.parse_args()
    report = run(
        args.output.resolve(),
        args.workers,
        reusable_b_root=None if args.retrain_b else REUSABLE_B_ROOT,
    )
    print(json.dumps({
        "all_passed": report["all_passed"],
        "A_training_gates": report["A_training"]["gates"],
        "B_training_gates": report["B_training"]["gates"],
        "early_response_gates": report["frozen_early_response"]["gates"],
    }, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
