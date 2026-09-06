"""Repair the completed posture-learnability report without rerunning simulation."""

from __future__ import annotations

from collections import Counter
import copy
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_posture_dependent_response_learnability_v10 as runner  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.continuous_task_first_sac import EqualCellContinuousReplay  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


def _load_decisions() -> dict[tuple[str, int], list[dict[str, Any]]]:
    with gzip.open(runner.DECISION_JSONL, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 2400:
        raise RuntimeError(f"expected 2400 immutable decision rows, found {len(rows)}")
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["split"]), int(row["episode_index"]))
        grouped.setdefault(key, []).append(row)
    for key, trace in grouped.items():
        trace.sort(key=lambda row: int(row["decision_index"]))
        if [int(row["decision_index"]) for row in trace] != list(range(50)):
            raise RuntimeError(f"incomplete immutable decision trace: {key}")
    return grouped


def _reset_info(spec: dict[str, Any], episode_index: int) -> dict[str, Any]:
    return {
        "initial_phase_rad": spec["phase_rad"],
        "raw_observation": {"e_current_m": runner.INITIAL_ERROR_M},
        "training_episode_seed": spec["episode_seed"],
        "training_gaze_source_sequence_index": spec["source_sequence_index"],
        "training_gaze_source_start_index": spec["source_start_index"],
        "episode_initial_ability": runner.ABILITY,
        "training_response_branch": runner.BRANCH,
        "training_response_confirmation_seconds": runner.CONFIRMATION_SECONDS,
        "training_scenario_id": episode_index + 1,
    }


def _episode(
    trace: list[dict[str, Any]],
    spec: dict[str, Any],
    *,
    split: str,
    episode_index: int,
) -> dict[str, Any]:
    result = mechanism._episode_summary(
        episode_index=episode_index,
        reset_info=_reset_info(spec, episode_index),
        trace=trace,
        terminated=False,
        truncated=True,
    )
    starts = [
        int(row["exploration_window_start_decision"])
        for row in trace
        if row.get("exploration_window_start_decision") is not None
    ]
    registered = [
        float(row["exploration_registered_residual"])
        for row in trace
        if row.get("exploration_registered_residual") is not None
    ]
    result.update(
        {
            "cell_key": runner.CELL_KEY,
            "phase_name": spec["phase_name"],
            "split": split,
            "exploration_registered_residual": registered[0] if registered else None,
            "exploration_window_start_decision": starts[0] if starts else None,
        }
    )
    return result


def _reconstruct_episodes(
    grouped: dict[tuple[str, int], list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    validation_specs = runner._spec_rows(runner.VALIDATION_SPECS, split="validation")
    training_specs = runner._spec_rows(runner.TRAIN_SPECS, split="training")
    result = {
        "initial": [],
        "stage_a": [],
        "stage_b": [],
        "final": [],
    }
    for index, spec in enumerate(validation_specs):
        result["initial"].append(
            _episode(
                grouped[("validation_random_initialization", 1000 + index)],
                spec,
                split="validation_random_initialization",
                episode_index=1000 + index,
            )
        )
        result["final"].append(
            _episode(
                grouped[("validation_final_frozen", 2000 + index)],
                spec,
                split="validation_final_frozen",
                episode_index=2000 + index,
            )
        )
    for schedule in runner._stage_a_schedule():
        index = int(schedule["episode_index"])
        phase_index = int(schedule["phase_index"])
        result["stage_a"].append(
            _episode(
                grouped[("stage_a_training", index)],
                training_specs[phase_index],
                split="stage_a_training",
                episode_index=index,
            )
        )
    for schedule in runner._stage_b_schedule():
        index = int(schedule["episode_index"])
        phase_index = int(schedule["phase_index"])
        result["stage_b"].append(
            _episode(
                grouped[("stage_b_actor_training", index)],
                training_specs[phase_index],
                split="stage_b_actor_training",
                episode_index=index,
            )
        )
    return result


def _add_trace_to_replay(
    replay: EqualCellContinuousReplay,
    trace: list[dict[str, Any]],
) -> None:
    contract = ActionContract(k30._temporary_k30_config().action_profile)
    previous_executed = 0.0
    for row in trace:
        executed = float(row["executed_delta_k"])
        replay.add(
            observations=np.asarray(row["history_observations"], dtype=np.float32),
            previous_actions=np.asarray(row["history_previous_actions"], dtype=np.float32),
            valid=np.asarray(row["history_valid"], dtype=np.float32),
            action=float(row["requested_normalized_target"]),
            current_applied_action=float(
                contract.residual_to_normalized([previous_executed])[0]
            ),
            next_observations=np.asarray(row["next_history_observations"], dtype=np.float32),
            next_previous_actions=np.asarray(
                row["next_history_previous_actions"], dtype=np.float32
            ),
            next_valid=np.asarray(row["next_history_valid"], dtype=np.float32),
            next_applied_action=float(contract.residual_to_normalized([executed])[0]),
            tracking_signed_margin=float(row["tracking_target"]),
            therapeutic_reward=float(row["therapeutic_reward"]),
            mode=TaskMode(str(row["mode"])),
            next_mode=TaskMode(str(row["next_mode"])),
            terminated=False,
            cell_key=runner.CELL_KEY,
        )
        previous_executed = executed


class _UpdateRecorder:
    def __init__(self) -> None:
        self.training: list[dict[str, Any]] = []


def _existing_update_rows() -> list[dict[str, str]]:
    with runner.TRAINING_CSV.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _verify_updates(
    reconstructed: list[dict[str, Any]], existing: list[dict[str, str]]
) -> None:
    if not (len(reconstructed) == len(existing) == 800):
        raise RuntimeError("update-row count mismatch")
    integer_fields = ("update_index", "after_episode_index")
    boolean_fields = ("actor_update_applied", "alpha_update_applied", "all_finite")
    numeric_fields = (
        "tracking_critic_loss", "therapeutic_critic_loss", "actor_loss",
        "alpha_loss", "alpha", "entropy", "current_feasible_actor_fraction",
        "target_actor_path_fraction", "tracking_prediction_mean",
        "tracking_target_mean", "tracking_td_absolute_mean",
        "therapeutic_prediction_mean", "therapeutic_target_mean",
        "therapeutic_td_absolute_mean", "tracking_twin_gap_mean",
        "therapeutic_twin_gap_mean",
    )
    for index, (actual, expected) in enumerate(zip(reconstructed, existing, strict=True)):
        if any(int(actual[field]) != int(expected[field]) for field in integer_fields):
            raise RuntimeError(f"update integer mismatch at row {index}")
        if actual["update_stage"] != expected["update_stage"]:
            raise RuntimeError(f"update stage mismatch at row {index}")
        if any(str(bool(actual[field])) != expected[field] for field in boolean_fields):
            raise RuntimeError(f"update boolean mismatch at row {index}")
        if any(
            not np.isclose(float(actual[field]), float(expected[field]), atol=1e-10, rtol=1e-9)
            for field in numeric_fields
        ):
            raise RuntimeError(f"update numeric mismatch at row {index}")


def _reconstruct_learner(
    episodes: dict[str, list[dict[str, Any]]],
) -> tuple[Any, dict[str, Any]]:
    config = k30._temporary_k30_config()
    learner = runner._new_learner(config, 13)
    initial_state = copy.deepcopy(learner.state_dict())
    replays = [
        EqualCellContinuousReplay(
            13, runner.HISTORY_STEPS, (runner.CELL_KEY,),
            capacity=runner.REPLAY_CAPACITY,
            seed=int(
                np.random.SeedSequence([runner.TRAIN_SEED, phase_index]).generate_state(1)[0]
            ),
        )
        for phase_index in range(4)
    ]
    for episode in episodes["stage_a"]:
        phase_index = runner.PHASE_NAMES.index(episode["phase_name"])
        _add_trace_to_replay(replays[phase_index], episode["decision_trace"])
    recorder = _UpdateRecorder()
    sampled_counts: Counter[str] = Counter()
    updates = runner._perform_updates(
        learner, replays, recorder,
        count=32, after_episode_index=15, update_stage="post_stage_a",
        sampled_counts=sampled_counts,
    )
    actor_checks = 0
    max_actor_difference = 0.0
    for cycle in range(6):
        cycle_episodes = [
            episode for episode in episodes["stage_b"]
            if (episode["episode_index"] - 16) // 4 == cycle
        ]
        for episode in cycle_episodes:
            previous_executed = 0.0
            for row in episode["decision_trace"]:
                decision = learner.decide(
                    np.asarray(row["history_observations"], dtype=np.float32),
                    np.asarray(row["history_previous_actions"], dtype=np.float32),
                    np.asarray(row["history_valid"], dtype=np.float32),
                    mode=TaskMode(str(row["mode"])),
                    current_applied_residual=previous_executed,
                    deterministic=False,
                )
                difference = abs(
                    float(decision.selected_normalized_target)
                    - float(row["requested_normalized_target"])
                )
                max_actor_difference = max(max_actor_difference, difference)
                if difference > 1e-7 or decision.selection_branch != row["selection_mode"]:
                    raise RuntimeError(
                        f"stochastic Actor reconstruction mismatch at episode {episode['episode_index']} "
                        f"decision {row['decision_index']}: {difference}"
                    )
                previous_executed = float(row["executed_delta_k"])
                actor_checks += 1
            phase_index = runner.PHASE_NAMES.index(episode["phase_name"])
            _add_trace_to_replay(replays[phase_index], episode["decision_trace"])
        updates.extend(
            runner._perform_updates(
                learner, replays, recorder,
                count=128,
                after_episode_index=19 + cycle * 4,
                update_stage=f"stage_b_cycle_{cycle}",
                sampled_counts=sampled_counts,
            )
        )
    _verify_updates(updates, _existing_update_rows())
    checks = {
        "stochastic_actor_decision_checks": actor_checks,
        "maximum_stochastic_actor_action_difference": max_actor_difference,
        "all_800_update_rows_match": True,
        "final_update_count": learner.update_count,
        "phase_replay_sample_counts": dict(sampled_counts),
        "phase_replay_transition_counts": {
            name: len(replays[index]) for index, name in enumerate(runner.PHASE_NAMES)
        },
        "initial_state": initial_state,
    }
    return learner, checks


def run() -> dict[str, Any]:
    if runner.REPORT.exists() or runner.CHECKPOINT.exists():
        raise FileExistsError("repair refuses to overwrite a report or checkpoint")
    manifest = json.loads(runner.MANIFEST.read_text(encoding="utf-8"))
    inventory = json.loads(runner.INVENTORY.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "mechanical_failure"
        or manifest.get("failure_type") != "KeyError"
        or manifest.get("failure_message") != "'decision_count'"
    ):
        raise RuntimeError("formal artifacts are not at the registered report-only stop")
    expected_counts = {
        "physical_rows": 60000,
        "decision_rows": 2400,
        "episode_rows": 48,
        "training_rows": 800,
        "event_rows": 579,
    }
    if inventory.get("counts") != expected_counts:
        raise RuntimeError("completed artifact counts do not match the registered run")
    inventory_entries = {
        Path(row["path"]).resolve(): row for row in inventory["artifacts"]
    }
    immutable_paths = (
        runner.PHYSICAL_NPZ, runner.PHYSICAL_JSONL, runner.DECISION_NPZ,
        runner.DECISION_JSONL, runner.EVENTS_CSV, runner.EPISODES_CSV,
        runner.TRAINING_CSV,
    )
    for path in immutable_paths:
        entry = inventory_entries.get(path.resolve())
        if entry is None or entry["sha256"] != runner._sha256(path):
            raise RuntimeError(f"completed artifact hash mismatch: {path.name}")

    started = time.perf_counter()
    torch.set_num_threads(1)
    grouped = _load_decisions()
    episodes = _reconstruct_episodes(grouped)
    stage_a_gates, stage_a_details = runner._stage_a_gates(episodes["stage_a"])
    if not all(stage_a_gates.values()):
        raise RuntimeError("recorded Stage A does not pass the approved scientific gate")
    learner, reconstruction = _reconstruct_learner(episodes)
    initial_state = reconstruction.pop("initial_state")

    config = k30._temporary_k30_config()
    initial_learner = runner._new_learner(config, 13)
    initial_outcomes = runner._aggregate_outcomes(episodes["initial"])
    final_outcomes = runner._aggregate_outcomes(episodes["final"])
    initial_scan = runner._critic_action_scan(initial_learner, episodes["initial"])
    final_scan = runner._critic_action_scan(learner, episodes["final"])
    scientific_gates, scientific_comparison = runner._scientific_gates(
        initial_outcomes, final_outcomes
    )
    training_episodes = episodes["stage_a"] + episodes["stage_b"]
    phase_episode_counts = Counter(row["phase_name"] for row in training_episodes)
    validation_provenance = [
        runner._canonical_provenance(row) for row in episodes["final"]
    ]
    structure_gates = {
        "exact_forty_complete_training_episodes": len(training_episodes) == 40
        and all(row["completed_by_time_limit"] for row in training_episodes),
        "exact_two_thousand_training_decisions": sum(
            row["decision_count"] for row in training_episodes
        ) == 2000,
        "exact_fifty_thousand_training_physical_samples": sum(
            row["physical_step_count"] for row in training_episodes
        ) == 50000,
        "ten_training_episodes_per_phase": phase_episode_counts
        == Counter({name: 10 for name in runner.PHASE_NAMES}),
        "stage_b_all_actions_reproduced_from_stochastic_actor_and_supervisor": reconstruction[
            "stochastic_actor_decision_checks"
        ] == 1200
        and reconstruction["maximum_stochastic_actor_action_difference"] <= 1e-7,
        "exact_eight_hundred_joint_updates": reconstruction["final_update_count"]
        == runner.EXPECTED_UPDATES,
        "every_update_samples_sixteen_histories_per_phase": all(
            reconstruction["phase_replay_sample_counts"][name]
            == runner.EXPECTED_UPDATES * runner.PER_PHASE_BATCH
            for name in runner.PHASE_NAMES
        ),
        "replay_has_five_hundred_transitions_per_phase": all(
            reconstruction["phase_replay_transition_counts"][name] == 500
            for name in runner.PHASE_NAMES
        ),
        "all_training_and_validation_values_finite": all(
            row["finite"] and not row["numerical_failure"]
            for values in episodes.values() for row in values
        ),
        "no_robot_force_limit": all(
            row["robot_force_limit_count"] == 0
            for values in episodes.values() for row in values
        ),
        "full_ordered_artifact_counts": inventory["counts"]["decision_rows"] == 2400
        and inventory["counts"]["physical_rows"] == 60000,
        "final_validation_provenance_exact": validation_provenance
        == runner._expected_validation_provenance(),
        "all_800_update_rows_reproduced": reconstruction["all_800_update_rows_match"],
    }
    assert_patient_specific_primary_gates({**structure_gates, **scientific_gates})
    passed = all(structure_gates.values()) and all(scientific_gates.values())
    reference = runner._reference_payload()
    runner._save_checkpoint(
        config,
        learner,
        initial_state,
        status=(
            "posture_dependent_response_learnability_passed"
            if passed
            else "posture_dependent_response_learnability_failed"
        ),
    )
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "passed" if passed else "stopped_scientific_failure",
        "scope": "posture-dependent response closed-loop learnability",
        "contract": str(runner.CONTRACT.resolve()),
        "contract_sha256": runner._sha256(runner.CONTRACT),
        "configuration_revision": runner.CONFIGURATION_REVISION,
        "observation_contract": runner.OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": runner.ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "preflight": manifest["preflight"],
        "nonformal_smoke": manifest["nonformal_smoke"],
        "resumed_initial_validation": manifest.get("resumed_initial_validation"),
        "offline_repair": {
            "reason": "the complete run stopped only because the report read decision_count from an outcome row that had not copied that field",
            "simulation_steps": 0,
            "new_data_collection_episodes": 0,
            "immutable_source_inventory_sha256": runner._sha256(runner.INVENTORY),
            "network_reconstruction": reconstruction,
            "repair_runner": str(Path(__file__).resolve()),
            "repair_runner_sha256": runner._sha256(Path(__file__)),
        },
        "stage_a": {
            "episode_count": len(episodes["stage_a"]),
            "gates": stage_a_gates,
            "details": stage_a_details,
            "episodes": [mechanism._compact_episode(row) for row in episodes["stage_a"]],
        },
        "training": {
            "episode_count": len(training_episodes),
            "decision_count": sum(row["decision_count"] for row in training_episodes),
            "physical_sample_count": sum(row["physical_step_count"] for row in training_episodes),
            "joint_update_count": learner.update_count,
            "phase_episode_counts": dict(phase_episode_counts),
            "phase_replay_transition_counts": reconstruction[
                "phase_replay_transition_counts"
            ],
            "phase_replay_sample_counts": reconstruction["phase_replay_sample_counts"],
            "episodes": [mechanism._compact_episode(row) for row in training_episodes],
        },
        "validation": {
            "random_initialization": initial_outcomes,
            "final_frozen": final_outcomes,
            "fixed_k30_reused": reference["fixed_k30"],
            "rule_aan_reused": reference["rule_aan"],
            "provenance": validation_provenance,
        },
        "critic_diagnostics": {
            "random_initialization": initial_scan,
            "final_frozen": final_scan,
        },
        "reference_provenance": reference,
        "structure_gates": structure_gates,
        "scientific_gates": scientific_gates,
        "scientific_comparison": scientific_comparison,
        "all_stage_a_gates_passed": True,
        "all_structure_gates_passed": all(structure_gates.values()),
        "all_scientific_gates_passed": all(scientific_gates.values()),
        "all_gates_passed": passed,
        "model_retained_for_deployment": False,
        "next_step_policy": (
            "separately design the next shared-policy behavior-process expansion"
            if passed else "stop; do not add episodes, switch algorithm, or change the patient"
        ),
        "runtime_seconds": float(time.perf_counter() - started),
    }
    runner._write_json(runner.REPORT, report)

    original_failure = {
        "status": manifest["status"],
        "failure_type": manifest["failure_type"],
        "failure_message": manifest["failure_message"],
    }
    manifest.update(
        {
            "status": report["status"],
            "ended_at": datetime.now().astimezone().isoformat(),
            "all_gates_passed": passed,
            "report_only_repair": {
                "original_failure": original_failure,
                "simulation_steps": 0,
                "network_update_reconstruction_verified": True,
                "repair_runner": str(Path(__file__).resolve()),
                "repair_runner_sha256": runner._sha256(Path(__file__)),
            },
        }
    )
    manifest.pop("failure_type", None)
    manifest.pop("failure_message", None)
    runner._write_json(runner.MANIFEST, manifest)
    paths = [
        runner.REPORT, runner.CHECKPOINT, runner.MANIFEST, runner.PHYSICAL_NPZ,
        runner.PHYSICAL_JSONL, runner.DECISION_NPZ, runner.DECISION_JSONL,
        runner.EVENTS_CSV, runner.EPISODES_CSV, runner.TRAINING_CSV,
        Path(__file__),
    ]
    if runner.CACHE_DIR.exists():
        paths.extend(path for path in runner.CACHE_DIR.iterdir() if path.is_file())
    runner._write_inventory(paths, inventory["counts"])
    return report


def _typed_update_row(row: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in row.items():
        if value in {"True", "False"}:
            result[key] = value == "True"
        elif key in {"update_index", "after_episode_index"} or key.startswith("sample_count_"):
            result[key] = int(value)
        elif key == "update_stage":
            result[key] = value
        else:
            result[key] = float(value)
    return result


def complete_existing_report() -> dict[str, Any]:
    """Add the required final update row without changing scientific results."""
    report = json.loads(runner.REPORT.read_text(encoding="utf-8"))
    if report.get("status") != "stopped_scientific_failure":
        raise RuntimeError("existing report is not the completed scientific stop")
    updates = _existing_update_rows()
    if len(updates) != 800 or int(updates[-1]["update_index"]) != 800:
        raise RuntimeError("training CSV does not contain the exact final update")
    report["training"]["final_update"] = _typed_update_row(updates[-1])
    report["offline_repair"]["required_report_fields_completed_at"] = (
        datetime.now().astimezone().isoformat()
    )
    runner._write_json(runner.REPORT, report)
    manifest = json.loads(runner.MANIFEST.read_text(encoding="utf-8"))
    manifest.setdefault("report_only_repair", {})[
        "final_update_row_restored_from_existing_training_csv"
    ] = True
    runner._write_json(runner.MANIFEST, manifest)
    inventory = json.loads(runner.INVENTORY.read_text(encoding="utf-8"))
    paths = [
        runner.REPORT, runner.CHECKPOINT, runner.MANIFEST, runner.PHYSICAL_NPZ,
        runner.PHYSICAL_JSONL, runner.DECISION_NPZ, runner.DECISION_JSONL,
        runner.EVENTS_CSV, runner.EPISODES_CSV, runner.TRAINING_CSV,
        Path(__file__),
    ]
    if runner.CACHE_DIR.exists():
        paths.extend(path for path in runner.CACHE_DIR.iterdir() if path.is_file())
    runner._write_inventory(paths, inventory["counts"])
    return report


def main() -> int:
    result = complete_existing_report() if runner.REPORT.exists() else run()
    print(
        json.dumps(
            {
                "status": result["status"],
                "all_gates_passed": result["all_gates_passed"],
                "stage_a_passed": result["all_stage_a_gates_passed"],
                "structure_failed": [
                    name for name, passed in result["structure_gates"].items() if not passed
                ],
                "scientific_failed": [
                    name for name, passed in result["scientific_gates"].items() if not passed
                ],
                "scientific_comparison": result["scientific_comparison"],
                "report": str(runner.REPORT.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
