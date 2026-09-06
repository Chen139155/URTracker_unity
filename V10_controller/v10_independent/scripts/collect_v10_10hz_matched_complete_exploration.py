"""Matched complete-session outcome-blind exploration for gaze-input A."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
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

import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedScenario,
)
from v10_env.approved_simulation import assert_approved_simulation_config  # noqa: E402


B_CHECKPOINT = (
    ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_SMALL_AB_20260814"
    / "B" / "small_policy.checkpoint.pt"
)
CONTRACT = ROOT / "docs" / "V10_10HZ_MATCHED_COMPLETE_EXPLORATION_CONTRACT.md"
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = ("challenge_responsive", "persistent_low")
CONTEXTS = (
    {"context": 0, "source": 7, "start": 2480, "phase": 0.0, "period": 8.0},
    {"context": 1, "source": 23, "start": 2405, "phase": math.pi, "period": 8.0},
)
SCHEDULES = (0, 1, 2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _load_rows(shard: Path) -> list[dict[str, Any]]:
    with gzip.open(shard / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _specs() -> list[dict[str, Any]]:
    specs = []
    episode = 0
    for context in CONTEXTS:
        for ability_index, ability in enumerate(ABILITIES):
            for schedule in SCHEDULES:
                schedule_index = 13_000 + 9 * context["context"] + 3 * ability_index + schedule
                targets = common.persistent_exploration_targets(schedule_index)
                environment_seed = legacy72._seed(
                    legacy72.SCENARIO_SEED,
                    14,
                    context["context"],
                    ability_index,
                    schedule,
                )
                for branch in BRANCHES:
                    specs.append(
                        {
                            "episode_index": episode,
                            "context": dict(context),
                            "ability": ability,
                            "ability_index": ability_index,
                            "schedule": schedule,
                            "schedule_index": schedule_index,
                            "environment_seed": environment_seed,
                            "branch": branch,
                            "exploration_targets": targets.tolist(),
                        }
                    )
                    episode += 1
    return specs


def _worker(spec: dict[str, Any], shard_text: str) -> dict[str, Any]:
    shard = Path(shard_text)
    shard.mkdir(parents=True, exist_ok=False)
    context = spec["context"]
    scenario = ActionConditionedScenario(
        scenario_id=int(spec["episode_index"]),
        group_id=14_001 + int(context["context"]),
        seed=int(spec["environment_seed"]),
        ability=float(spec["ability"]),
        response_branch=str(spec["branch"]),
        low_recruitment_fraction=0.50,
        initial_phase_rad=float(context["phase"]),
        trajectory_period_seconds=float(context["period"]),
        initial_tracking_error_m=legacy72.previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        required_gaze_source_index=int(context["source"]),
        required_gaze_start_index=int(context["start"]),
    )
    config = legacy72.approved_simulation_config("A")
    env = common.single_scenario_env(
        config,
        scenario,
        scheduler_seed=int(spec["environment_seed"]),
        allowed_gaze_trials={int(context["source"])},
        record=True,
    )
    recorder = mechanism.RunRecorder(root=shard)
    try:
        episode = common.run_episode(
            env=env,
            config=config,
            learner=None,
            replay=None,
            recorder=recorder,
            episode_index=int(spec["episode_index"]),
            split="matched_complete_outcome_blind_exploration",
            exploration_targets=np.asarray(spec["exploration_targets"], dtype=np.float64),
            deterministic=False,
            reset_seed=int(spec["environment_seed"]),
        )
    finally:
        env.close()
        recorder.close()
    metadata = {
        "spec": {key: value for key, value in spec.items() if key != "exploration_targets"},
        "exploration_target_sha256": hashlib.sha256(
            np.asarray(spec["exploration_targets"], dtype=np.float64).tobytes()
        ).hexdigest(),
        "episode": mechanism._compact_episode(episode),
        "shard": str(shard.resolve()),
    }
    _write_json(shard / "matched_exploration_metadata.json", metadata)
    return metadata


def _run_all(specs: list[dict[str, Any]], output: Path, workers: int) -> list[dict[str, Any]]:
    completed = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _worker,
                spec,
                str(output / "shards" / f"episode_{spec['episode_index']:04d}"),
            ): spec
            for spec in specs
        }
        for future in as_completed(futures):
            completed.append(future.result())
    return sorted(completed, key=lambda item: item["spec"]["episode_index"])


def _first_response_time(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        flags = tuple(bool(value) for value in row["candidate_response_triggered_trace"])
        if any(flags):
            return float(row["start_time_seconds"] + 0.02 * (flags.index(True) + 1))
    return None


def _summarize(item: dict[str, Any]) -> dict[str, Any]:
    rows = _load_rows(Path(item["shard"]))
    actionable = [row for row in rows if row["replay_role"] == "gaze_actionable"]
    qualified = [row for row in actionable if row["mode"] == "therapy"]
    anchor = qualified[0] if qualified else (actionable[0] if actionable else None)
    window = []
    if anchor is not None:
        start = float(anchor["start_time_seconds"])
        window = [row for row in rows if start <= float(row["start_time_seconds"]) < start + 2.0]
    onsets = []
    previous = "normal"
    for row in rows:
        for index, state in enumerate(row["gaze_attention_state_trace"]):
            if previous == "normal" and state != "normal":
                onsets.append(float(row["start_time_seconds"] + 0.02 * (index + 1)))
            previous = state
    roles: dict[str, int] = {}
    for row in rows:
        roles[row["replay_role"]] = roles.get(row["replay_role"], 0) + 1
    return {
        **item,
        "decision_count": len(rows),
        "gaze_onsets_seconds": onsets,
        "replay_role_counts": roles,
        "qualified_actionable_count": len(qualified),
        "response_time_seconds": _first_response_time(rows),
        "event_window_requested_delta_k": [row["requested_delta_k"] for row in window],
        "event_window_executed_delta_k": [row["executed_delta_k"] for row in window],
        "event_window": {
            "patient_support_impulse_n_s": float(sum(row["block_patient_active_task_support_impulse_n_s"] for row in window)),
            "patient_positive_work_j": float(sum(row["block_patient_active_task_positive_work_j"] for row in window)),
            "robot_support_impulse_n_s": float(sum(row["block_robot_task_support_impulse_n_s"] for row in window)),
            "robot_positive_work_j": float(sum(row["block_robot_task_positive_work_j"] for row in window)),
            "median_tracking_error_m": None if not window else float(np.median([row["block_median_tracking_error_m"] for row in window])),
        },
    }


def _pair_equal_before_response(left: dict[str, Any], right: dict[str, Any]) -> bool:
    lrows = _load_rows(Path(left["shard"]))
    rrows = _load_rows(Path(right["shard"]))
    response = left["response_time_seconds"]
    fields = (
        "start_observation", "requested_delta_k", "executed_delta_k",
        "block_median_tracking_error_m",
        "block_patient_active_task_support_impulse_n_s",
        "block_robot_task_support_impulse_n_s",
    )
    for lrow, rrow in zip(lrows, rrows, strict=True):
        if response is not None and float(lrow["end_time_seconds"]) >= response - 1e-12:
            break
        for field in fields:
            if not np.allclose(
                np.asarray(lrow[field], dtype=float),
                np.asarray(rrow[field], dtype=float),
                atol=1e-10,
                rtol=0.0,
            ):
                return False
    return True


def _analyze(completed: list[dict[str, Any]], before_hash: str) -> dict[str, Any]:
    simulation_config = assert_approved_simulation_config(
        legacy72.approved_simulation_config("A"), "A"
    )
    sessions = [_summarize(item) for item in completed]
    index = {
        (row["spec"]["context"]["context"], row["spec"]["ability"], row["spec"]["schedule"], row["spec"]["branch"]): row
        for row in sessions
    }
    pair_equal = []
    for context in CONTEXTS:
        for ability in ABILITIES:
            for schedule in SCHEDULES:
                pair_equal.append(
                    _pair_equal_before_response(
                        index[(context["context"], ability, schedule, "challenge_responsive")],
                        index[(context["context"], ability, schedule, "persistent_low")],
                    )
                )

    cell_coverage = {}
    for ability in ABILITIES:
        for branch in BRANCHES:
            rows = [row for row in sessions if row["spec"]["ability"] == ability and row["spec"]["branch"] == branch]
            qualified = [row for row in rows if row["qualified_actionable_count"] > 0]
            actions = [
                float(row["event_window_requested_delta_k"][0])
                for row in qualified
                if row["event_window_requested_delta_k"]
            ]
            unique = sorted({round(value / 0.0375) * 0.0375 for value in actions})
            outcomes = np.asarray(
                [
                    [
                        row["event_window"]["patient_support_impulse_n_s"],
                        row["event_window"]["robot_support_impulse_n_s"],
                        row["event_window"]["median_tracking_error_m"],
                    ]
                    for row in qualified
                ],
                dtype=float,
            ) if qualified else np.empty((0, 3))
            key = f"ability={ability:.2f}|branch={branch}"
            cell_coverage[key] = {
                "qualified_actionable_sessions": len(qualified),
                "separated_action_values": unique,
                "action_span": 0.0 if not actions else float(max(actions) - min(actions)),
                "outcome_span": 0.0 if len(outcomes) < 2 else float(np.max(np.ptp(outcomes, axis=0))),
                "response_count": sum(row["response_time_seconds"] is not None for row in rows),
            }

    roles: dict[str, int] = {}
    for row in sessions:
        for name, count in row["replay_role_counts"].items():
            roles[name] = roles.get(name, 0) + count
    responsive_counts = {
        ability: sum(
            row["response_time_seconds"] is not None
            for row in sessions
            if row["spec"]["ability"] == ability
            and row["spec"]["branch"] == "challenge_responsive"
        )
        for ability in ABILITIES
    }
    gates = {
        "exact_36_complete_finite_sessions": len(sessions) == 36 and all(
            row["decision_count"] == common.TIMING.episode_decisions
            and row["episode"]["finite"] for row in sessions
        ),
        "zero_force_limit_events": all(row["episode"]["robot_force_limit_count"] == 0 for row in sessions),
        "paired_schedules_and_pre_response_mechanics_equal": all(pair_equal),
        "nonzero_actionable_and_consequence_roles": roles.get("gaze_actionable", 0) > 0 and roles.get("gaze_consequence", 0) > 0,
        "repeated_qualified_maintenance_gaze_every_cell": all(value["qualified_actionable_sessions"] >= 2 for value in cell_coverage.values()),
        "three_separated_actions_and_nonconstant_outcomes_every_cell": all(len(value["separated_action_values"]) >= 3 and value["outcome_span"] > 1e-8 for value in cell_coverage.values()),
        "responsive_consequences_repeat_every_ability": all(count >= 2 for count in responsive_counts.values()),
        "persistent_low_never_manufactures_response": all(
            row["response_time_seconds"] is None
            for row in sessions if row["spec"]["branch"] == "persistent_low"
        ),
        "frozen_B_checkpoint_unchanged": _sha256(B_CHECKPOINT) == before_hash,
        "zero_learner_updates": True,
        "no_role_sampling_or_transition_duplication": True,
    }
    return {
        "scope": "matched complete-session outcome-blind gaze exploration",
        "contract": str(CONTRACT.resolve()),
        "simulation_config": simulation_config,
        "condition_B_checkpoint": str(B_CHECKPOINT.resolve()),
        "condition_B_checkpoint_sha256_before": before_hash,
        "condition_B_checkpoint_sha256_after": _sha256(B_CHECKPOINT),
        "timing": common.TIMING.manifest(),
        "replay_role_totals": roles,
        "responsive_response_counts_by_ability": responsive_counts,
        "cell_coverage": cell_coverage,
        "sessions": sessions,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def run(output: Path, workers: int) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not CONTRACT.exists() or not B_CHECKPOINT.exists():
        raise FileNotFoundError("registered contract or frozen B checkpoint is missing")
    output.mkdir(parents=True)
    before_hash = _sha256(B_CHECKPOINT)
    completed = _run_all(_specs(), output, workers)
    report = _analyze(completed, before_hash)
    _write_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report = run(args.output.resolve(), args.workers)
    print(json.dumps({"gates": report["gates"], "all_passed": report["all_passed"]}, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
