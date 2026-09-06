"""Fresh-initialization test using the already persisted R3 interaction replay."""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import asdict
from datetime import datetime
import gzip
import hashlib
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

import run_k30_k60_no_safety_balanced_transfer_v10 as r3  # noqa: E402
import run_v10_deployment_dynamics_transfer_pilot as prior  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.continuous_task_first_sac import ContinuousOrderedHistory  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_K30_K60_FRESH_INITIALIZATION_REPLAY_TEST_CONTRACT.md"
R3_ROOT = ROOT / "reports" / "E1_K30_K60_NO_SAFETY_BALANCED_TRANSFER_R3"
SOURCE_TRACE = R3_ROOT / "training" / "decision.jsonl.gz"
SOURCE_REPORT = R3_ROOT / "report.json"
OUTPUT = ROOT / "reports" / "E2_K30_K60_FRESH_INITIALIZATION_EXISTING_REPLAY"
REPORT = OUTPUT / "report.json"
MANIFEST = OUTPUT / "manifest.json"
INVENTORY = OUTPUT / "inventory.json"
CHECKPOINT = OUTPUT / "passed_candidate.checkpoint.pt"
UPDATES_PER_EPISODE = 32
PER_CELL_BATCH = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=prior._json_default)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_decisions() -> dict[int, list[dict[str, Any]]]:
    episodes: dict[int, list[dict[str, Any]]] = {}
    with gzip.open(SOURCE_TRACE, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            episodes.setdefault(int(row["episode_index"]), []).append(row)
    for rows in episodes.values():
        rows.sort(key=lambda value: int(value["decision_index"]))
    return episodes


def phase_equal_cell_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Summarize actions by their causal selection role, not post-action error."""

    roles = {
        "recovery": {"measured_recovery", "therapy_tracking_override"},
        "confirmation": {"measured_confirmation_hold"},
        "maintenance": {"qualified_continuous_actor"},
    }
    result: dict[str, dict[str, float]] = {}
    cells = sorted({str(row["cell_key"]) for row in rows})
    for role, branches in roles.items():
        cell_values: list[dict[str, float]] = []
        total_decisions = 0
        for cell in cells:
            selected = [
                row
                for row in rows
                if str(row["cell_key"]) == cell
                and str(row["selection_mode"]) in branches
            ]
            if not selected:
                continue
            total_decisions += len(selected)

            def flatten(field: str) -> np.ndarray:
                return np.asarray(
                    [value for row in selected for value in row[field]],
                    dtype=np.float64,
                )

            residuals = np.asarray(
                [row["executed_delta_k"] for row in selected], dtype=np.float64
            )
            cell_values.append(
                {
                    "mean_residual": float(np.mean(residuals)),
                    "exact_upper_fraction": float(np.mean(np.isclose(residuals, 1.2))),
                    "median_block_error_m": float(
                        np.median(
                            [row["block_median_tracking_error_m"] for row in selected]
                        )
                    ),
                    "patient_support_mean_n": float(
                        np.mean(flatten("patient_active_task_support_trace_n"))
                    ),
                    "robot_support_mean_n": float(
                        np.mean(flatten("robot_task_support_trace_n"))
                    ),
                    "patient_positive_power_mean_w": float(
                        np.mean(flatten("patient_active_task_power_trace_w"))
                    ),
                    "robot_positive_power_mean_w": float(
                        np.mean(flatten("robot_task_power_trace_w"))
                    ),
                }
            )
        if not cell_values:
            raise RuntimeError(f"no decisions found for phase role: {role}")
        result[role] = {
            "decision_count": total_decisions,
            "cell_count": len(cell_values),
            **{
                field: float(np.mean([value[field] for value in cell_values]))
                for field in cell_values[0]
            },
        }
    return result


def add_episode_to_replay(
    *, rows: list[dict[str, Any]], replay: Any, contract: ActionContract
) -> None:
    if len(rows) != 50:
        raise RuntimeError("every persisted training episode must contain 50 decisions")
    replay.active_cell = str(rows[0]["cell_key"])
    history = ContinuousOrderedHistory(len(rows[0]["start_observation"]), 8)
    history.append(np.asarray(rows[0]["start_observation"], dtype=np.float32), None)
    current_applied_residual = 0.0
    for row in rows:
        state = history.snapshot()
        requested = float(row["requested_normalized_target"])
        executed = float(row["executed_delta_k"])
        next_observation = np.asarray(row["next_observation"], dtype=np.float32)
        next_history = copy.deepcopy(history)
        next_history.append(next_observation, requested)
        replay.add(
            observations=state[0],
            previous_actions=state[1],
            valid=state[2],
            action=requested,
            current_applied_action=float(
                contract.residual_to_normalized([current_applied_residual])[0]
            ),
            next_observations=next_history.observations,
            next_previous_actions=next_history.previous_actions,
            next_valid=next_history.valid,
            next_applied_action=float(contract.residual_to_normalized([executed])[0]),
            tracking_signed_margin=float(row["block_median_tracking_error_m"])
            / r3.TOLERANCE_M
            - 1.0,
            therapeutic_reward=float(row["therapeutic_reward"]),
            mode=TaskMode(str(row["mode"])),
            next_mode=TaskMode(str(row["next_mode"])),
            terminated=False,
        )
        history = next_history
        current_applied_residual = executed


def inventory() -> None:
    files = [path for path in OUTPUT.rglob("*") if path.is_file() and path != INVENTORY]
    write_json(
        INVENTORY,
        {
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in sorted(files)
            ]
        },
    )


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"output already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    torch.set_num_threads(1)
    cfg = r3.config()
    stored = read_decisions()
    scenarios = prior._scenarios(prior.TRAIN_SCENARIO_SEED)
    cells = tuple(prior._cell_key(value.ability, value.response_branch) for value in scenarios)
    probe = prior.final._single_scenario_env(
        cfg,
        scenarios[0],
        scheduler_seed=prior._seed(prior.TRAIN_SCHEDULER_SEED, 0),
        allowed_gaze_trials=prior._gaze_sources(scenarios[0].response_branch),
        record=False,
    )
    try:
        observation_dim = int(probe.observation_space.shape[0])
    finally:
        probe.close()
    preflight = {
        "contract_exists": CONTRACT.is_file(),
        "source_trace_exists": SOURCE_TRACE.is_file(),
        "source_report_exists": SOURCE_REPORT.is_file(),
        "exact_eighteen_persisted_episodes": sorted(stored) == list(range(18)),
        "exact_fifty_decisions_each": all(len(rows) == 50 for rows in stored.values()),
        "first_nine_are_random_exploration": all(
            {row["split"] for row in stored[index]} == {"training_exploration"}
            for index in range(9)
        ),
        "last_nine_are_policy_data": all(
            {row["split"] for row in stored[index]} == {"training_policy"}
            for index in range(9, 18)
        ),
        "same_nine_equal_cells": set(cells)
        == {str(stored[index][0]["cell_key"]) for index in range(9)},
        "new_simulation_mapping_unchanged": cfg.impedance_parameter_mapping
        == r3.PARAMETER_MAPPING,
        "simulation_protective_stiffness_disabled": not cfg.simulation_safety_layer_enabled,
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError("fresh-initialization replay preflight failed")

    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "source_trace": str(SOURCE_TRACE.resolve()),
        "source_trace_sha256": sha256(SOURCE_TRACE),
        "initialization": "fresh_actor_tracking_critics_therapeutic_critics_targets_and_alpha",
        "new_training_interactions": 0,
        "planned_updates": 576,
        "planned_validation_sessions": 9,
        "preflight": preflight,
    }
    write_json(MANIFEST, manifest)
    started = time.perf_counter()
    try:
        learner = prior._new_learner(cfg, observation_dim)
        if learner.update_count != 0 or not np.isclose(float(learner.alpha.detach()), 0.2):
            raise RuntimeError("learner did not start from the declared fresh state")
        replay = prior.PilotReplay(observation_dim, cells)
        contract = ActionContract(cfg.action_profile)
        sampled: Counter[str] = Counter()
        updates: list[dict[str, Any]] = []

        for episode_index in range(9):
            add_episode_to_replay(rows=stored[episode_index], replay=replay, contract=contract)
        schedule: list[tuple[int, int]] = [(8, 9 * UPDATES_PER_EPISODE)]
        schedule.extend((index, UPDATES_PER_EPISODE) for index in range(9, 18))
        for after_episode, update_count in schedule:
            if after_episode >= 9:
                add_episode_to_replay(
                    rows=stored[after_episode], replay=replay, contract=contract
                )
            for _ in range(update_count):
                batch = replay.sample_equal(PER_CELL_BATCH)
                sampled.update(batch.cell_keys)
                result = learner.update(batch)
                row = {
                    "update_index": learner.update_count,
                    "after_episode_index": after_episode,
                    **asdict(result),
                }
                if not result.all_finite:
                    raise RuntimeError("fresh replay update became non-finite")
                updates.append(row)
        prior._write_csv(OUTPUT / "training_updates.csv", updates)

        _, validation_rows = r3.run_validation(
            learner=learner,
            cfg=cfg,
            root=OUTPUT / "post_validation",
            split="post_validation",
        )
        candidate = r3.equal_cell_means(validation_rows)
        old = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))[
            "candidate_equal_cell_means"
        ]
        integrity = {
            "fresh_initialization_confirmed": True,
            "zero_new_training_interactions": True,
            "exact_576_finite_updates": len(updates) == 576
            and learner.update_count == 576
            and all(row["all_finite"] for row in updates),
            "exact_equal_cell_replay_sampling": len(set(sampled.values())) == 1,
            "nine_complete_finite_validations": len(validation_rows) == 9
            and all(
                row["completed_by_time_limit"] and row["finite"]
                for row in validation_rows
            ),
            "zero_force_limits": all(
                row["robot_force_limit_count"] == 0 for row in validation_rows
            ),
        }
        scientific = {
            "all_nine_cells_recover": all(row["recovered"] for row in validation_rows),
            "recovery_action_exceeds_maintenance_action": candidate[
                "recovery_mean_residual"
            ]
            > candidate["qualified_mean_residual"],
            "maintenance_residual_below_r3_failed_candidate": candidate[
                "qualified_mean_residual"
            ]
            < old["qualified_mean_residual"],
            "upper_fraction_below_r3_failed_candidate": candidate[
                "qualified_exact_upper_fraction"
            ]
            < old["qualified_exact_upper_fraction"],
            "patient_support_not_below_r3_failed_candidate": candidate[
                "patient_support_mean_n"
            ]
            >= old["patient_support_mean_n"],
            "patient_positive_power_not_below_r3_failed_candidate": candidate[
                "patient_positive_power_mean_w"
            ]
            >= old["patient_positive_power_mean_w"],
            "robot_support_not_above_r3_failed_candidate": candidate[
                "robot_support_mean_n"
            ]
            <= old["robot_support_mean_n"],
        }
        all_passed = all(integrity.values()) and all(scientific.values())
        if all_passed:
            torch.save(
                {
                    "project": "V10",
                    "status": "fresh_initialization_small_test_passed_not_deployment_approved",
                    "model_retained_for_deployment": False,
                    "learner": learner.state_dict(),
                },
                CHECKPOINT,
            )
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": (
                "fresh_initialization_small_test_passed"
                if all_passed
                else "stopped_fresh_initialization_small_test_failure"
            ),
            "artifact_role": "fresh-initialization existing-replay falsifying test",
            "new_training_interactions": 0,
            "network_updates": len(updates),
            "old_r3_failed_candidate_equal_cell_means": old,
            "fresh_candidate_equal_cell_means": candidate,
            "integrity_gates": integrity,
            "scientific_gates": scientific,
            "all_passed": all_passed,
            "model_retained_for_deployment": False,
            "runtime_seconds": time.perf_counter() - started,
        }
        write_json(REPORT, report)
        manifest.update(
            {
                "status": report["status"],
                "finished_at": datetime.now().astimezone().isoformat(),
                "report": str(REPORT.resolve()),
                "all_passed": all_passed,
            }
        )
        write_json(MANIFEST, manifest)
        inventory()
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except Exception as error:
        manifest.update(
            {
                "status": "incomplete_runtime_failure",
                "finished_at": datetime.now().astimezone().isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        write_json(MANIFEST, manifest)
        inventory()
        raise


if __name__ == "__main__":
    main()
