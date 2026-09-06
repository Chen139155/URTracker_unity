"""Run the approved small balanced transfer-learnability pilot."""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_deployment_dynamics_transfer_pilot as prior  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract, ImpedanceParameters  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = (
    ROOT
    / "docs"
    / "V10_K30_K60_NO_SAFETY_BALANCED_TRANSFER_LEARNABILITY_CONTRACT.md"
)
SOURCE_CHECKPOINT = prior.SOURCE_CHECKPOINT
EXPECTED_SOURCE_SHA256 = prior.EXPECTED_SOURCE_SHA256
OUTPUT = ROOT / "reports" / "E1_K30_K60_NO_SAFETY_BALANCED_TRANSFER_R3"
MANIFEST = OUTPUT / "manifest.json"
REPORT = OUTPUT / "report.json"
CHECKPOINT = OUTPUT / "diagnostic_candidate.checkpoint.pt"
INVENTORY = OUTPUT / "inventory.json"
CONFIGURATION_REVISION = "V10-R20260812-01"
PARAMETER_MAPPING = "simulation_piecewise_k6_k30_k60"
TRAIN_ROUNDS = 2
UPDATES_PER_EPISODE = 32
PER_CELL_BATCH = 8
TOLERANCE_M = 0.020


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


def config() -> Any:
    source = k30._temporary_k30_config()
    return replace(
        source,
        base_k_n_per_m=30.0,
        base_d_n_s_per_m=4.488365792853191,
        base_m_kg=0.16787856242045548,
        axis_force_limit_n=30.0,
        axis_force_rate_limit_nps=None,
        impedance_parameter_mapping=PARAMETER_MAPPING,
        simulation_safety_layer_enabled=False,
    )


def qualified_metrics(episode: dict[str, Any]) -> dict[str, Any]:
    qualified = [
        row
        for row in episode["decision_trace"]
        if row["block_median_tracking_error_m"] <= TOLERANCE_M
    ]
    recovery = [
        row
        for row in episode["decision_trace"]
        if row["block_median_tracking_error_m"] > TOLERANCE_M
    ]

    def flatten(rows: list[dict[str, Any]], field: str) -> np.ndarray:
        if not rows:
            return np.empty(0, dtype=np.float64)
        return mechanism.base._flatten_trace(rows, field, dtype=np.float64)

    patient = flatten(qualified, "patient_active_task_support_trace_n")
    robot = flatten(qualified, "robot_task_support_trace_n")
    patient_power = flatten(qualified, "patient_active_task_power_trace_w")
    robot_power = flatten(qualified, "robot_task_power_trace_w")
    qualified_residual = np.asarray(
        [row["executed_delta_k"] for row in qualified], dtype=np.float64
    )
    recovery_residual = np.asarray(
        [row["executed_delta_k"] for row in recovery], dtype=np.float64
    )
    return {
        "qualified_decision_count": len(qualified),
        "recovery_decision_count": len(recovery),
        "qualified_mean_residual": (
            float(np.mean(qualified_residual)) if len(qualified_residual) else None
        ),
        "qualified_exact_upper_fraction": (
            float(np.mean(np.isclose(qualified_residual, 1.2)))
            if len(qualified_residual)
            else None
        ),
        "recovery_mean_residual": (
            float(np.mean(recovery_residual)) if len(recovery_residual) else None
        ),
        "patient_support_mean_n": float(np.mean(patient)) if len(patient) else None,
        "robot_support_mean_n": float(np.mean(robot)) if len(robot) else None,
        "patient_positive_power_mean_w": (
            float(np.mean(patient_power)) if len(patient_power) else None
        ),
        "robot_positive_power_mean_w": (
            float(np.mean(robot_power)) if len(robot_power) else None
        ),
        "patient_support_share": (
            float(np.sum(patient) / (np.sum(patient) + np.sum(robot)))
            if len(patient) and np.sum(patient) + np.sum(robot) > 1e-12
            else None
        ),
    }


def run_validation(
    *, learner: Any, cfg: Any, root: Path, split: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenarios = prior._scenarios(prior.VALIDATION_SEED)
    root.mkdir(parents=True, exist_ok=False)
    recorder = mechanism.RunRecorder(root=root)
    episodes: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    try:
        for index, scenario in enumerate(scenarios):
            episode = prior._run_episode(
                config=cfg,
                learner=learner,
                scenario=scenario,
                recorder=recorder,
                replay=None,
                episode_index=index,
                split=split,
                seed=prior._seed(prior.VALIDATION_SEED, index),
                exploration_targets=None,
                deterministic=True,
                validation_gaze=True,
            )
            episodes.append(episode)
            row = prior._episode_row(episode, split=split, residual=None)
            row["qualified_metrics"] = qualified_metrics(episode)
            rows.append(row)
    finally:
        recorder.close()
    prior._write_csv(root.parent / f"{split}_summary.csv", rows)
    return episodes, rows


def run_training(*, learner: Any, cfg: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    scenarios = prior._scenarios(prior.TRAIN_SCENARIO_SEED)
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
    cells = tuple(prior._cell_key(s.ability, s.response_branch) for s in scenarios)
    replay = prior.PilotReplay(observation_dim, cells)
    training_root = OUTPUT / "training"
    training_root.mkdir(parents=True, exist_ok=False)
    recorder = mechanism.RunRecorder(root=training_root)
    rows: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    sampled: Counter = Counter()
    try:
        for round_index in range(TRAIN_ROUNDS):
            for cell_index, scenario in enumerate(scenarios):
                episode_index = round_index * len(scenarios) + cell_index
                exploration = (
                    prior._persistent_exploration(episode_index)
                    if round_index == 0
                    else None
                )
                episode = prior._run_episode(
                    config=cfg,
                    learner=learner,
                    scenario=scenario,
                    recorder=recorder,
                    replay=replay,
                    episode_index=episode_index,
                    split=(
                        "training_exploration"
                        if round_index == 0
                        else "training_policy"
                    ),
                    seed=prior._seed(
                        prior.TRAIN_SCHEDULER_SEED, round_index, cell_index
                    ),
                    exploration_targets=exploration,
                    deterministic=False,
                )
                row = prior._episode_row(
                    episode,
                    split=(
                        "training_exploration"
                        if round_index == 0
                        else "training_policy"
                    ),
                    residual=None,
                )
                rows.append(row)
                update_count = (
                    UPDATES_PER_EPISODE * len(scenarios)
                    if round_index == 0 and cell_index == len(scenarios) - 1
                    else UPDATES_PER_EPISODE
                    if round_index > 0
                    else 0
                )
                for _ in range(update_count):
                    batch = replay.sample_equal(PER_CELL_BATCH)
                    sampled.update(batch.cell_keys)
                    result = learner.update(batch)
                    update = {
                        "update_index": learner.update_count,
                        "after_episode_index": episode_index,
                        **asdict(result),
                    }
                    if not result.all_finite:
                        raise RuntimeError("balanced transfer update became non-finite")
                    updates.append(update)
                    recorder.training.append(update)
    finally:
        recorder.close()
    prior._write_csv(OUTPUT / "training_summary.csv", rows)
    return rows, updates, sampled


def equal_cell_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    fields = (
        "qualified_mean_residual",
        "qualified_exact_upper_fraction",
        "recovery_mean_residual",
        "patient_support_mean_n",
        "robot_support_mean_n",
        "patient_positive_power_mean_w",
        "robot_positive_power_mean_w",
        "patient_support_share",
    )
    result: dict[str, float] = {}
    for field in fields:
        values = [
            row["qualified_metrics"][field]
            for row in rows
            if row["qualified_metrics"][field] is not None
        ]
        result[field] = float(np.mean(values)) if values else float("nan")
    return result


def inventory() -> None:
    files = [
        path
        for path in OUTPUT.rglob("*")
        if path.is_file() and path != INVENTORY
    ]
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
    cfg = config()
    contract = ActionContract(
        cfg.action_profile, parameter_mapping=cfg.impedance_parameter_mapping
    )
    base = ImpedanceParameters(
        k=np.full(2, cfg.base_k_n_per_m),
        d=np.full(2, cfg.base_d_n_s_per_m),
        m=np.full(2, cfg.base_m_kg),
    )
    anchors = {
        str(residual): float(contract.map_to_parameters([residual], base).k[0])
        for residual in prior.RESIDUALS
    }
    scenarios = prior._scenarios(prior.TRAIN_SCENARIO_SEED)
    preflight = {
        "contract_exists": CONTRACT.is_file(),
        "source_checkpoint_hash_exact": SOURCE_CHECKPOINT.is_file()
        and sha256(SOURCE_CHECKPOINT) == EXPECTED_SOURCE_SHA256,
        "exact_nine_equal_patient_cells": len(scenarios) == 9
        and len({prior._cell_key(s.ability, s.response_branch) for s in scenarios})
        == 9,
        "simulation_mapping_exact": anchors
        == {"-0.8": 6.0, "0.0": 30.0, "1.2": 60.0},
        "simulation_safety_layer_disabled": not cfg.simulation_safety_layer_enabled,
        "ordinary_axis_force_limit_is_30n": np.isclose(
            cfg.axis_force_limit_n, 30.0
        ),
        "no_force_rate_limit_added": cfg.axis_force_rate_limit_nps is None,
        "episode_and_decision_intervals_exact": np.isclose(
            cfg.episode_seconds, 25.0
        )
        and np.isclose(25 * cfg.outer_dt, 0.5),
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError("balanced transfer preflight failed")

    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "source_checkpoint_sha256": sha256(SOURCE_CHECKPOINT),
        "source_role": "warm_start_only_not_compatible_continuation",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": cfg.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": cfg.action_profile,
        "parameter_mapping": PARAMETER_MAPPING,
        "mapping_anchors": anchors,
        "network_updates_planned": 18 * UPDATES_PER_EPISODE,
        "seeds": {
            "train": prior.TRAIN_SEED,
            "scenario": prior.TRAIN_SCENARIO_SEED,
            "scheduler": prior.TRAIN_SCHEDULER_SEED,
            "exploration": prior.EXPLORATION_SEED,
            "validation": prior.VALIDATION_SEED,
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "preflight": preflight,
    }
    write_json(MANIFEST, manifest)
    started = time.perf_counter()
    try:
        learner = prior._load_source_learner(cfg, scenarios[0])
        source_update_count = int(learner.update_count)
        source_state = copy.deepcopy(learner.state_dict())
        _, baseline_rows = run_validation(
            learner=learner,
            cfg=cfg,
            root=OUTPUT / "baseline_validation",
            split="baseline_validation",
        )
        baseline_state_unchanged = (
            learner.update_count == source_update_count
            and all(
                torch.equal(
                    learner.state_dict()[group][name], source_state[group][name]
                )
                for group in ("actor", "tracking_critics", "therapeutic_critics")
                for name in source_state[group]
            )
        )
        training_rows, updates, sampled = run_training(learner=learner, cfg=cfg)
        _, validation_rows = run_validation(
            learner=learner,
            cfg=cfg,
            root=OUTPUT / "post_validation",
            split="post_validation",
        )

        baseline_by_cell = {row["cell_key"]: row for row in baseline_rows}
        validation_by_cell = {row["cell_key"]: row for row in validation_rows}
        paired = []
        for cell in sorted(validation_by_cell):
            before = baseline_by_cell[cell]
            after = validation_by_cell[cell]
            before_q = before["qualified_metrics"]
            after_q = after["qualified_metrics"]
            paired.append(
                {
                    "cell_key": cell,
                    "ability": after["ability"],
                    "response_branch": after["response_branch"],
                    "baseline_recovered": before["recovered"],
                    "candidate_recovered": after["recovered"],
                    "delta_qualified_mean_residual": after_q[
                        "qualified_mean_residual"
                    ]
                    - before_q["qualified_mean_residual"],
                    "delta_qualified_exact_upper_fraction": after_q[
                        "qualified_exact_upper_fraction"
                    ]
                    - before_q["qualified_exact_upper_fraction"],
                    "delta_patient_support_mean_n": after_q[
                        "patient_support_mean_n"
                    ]
                    - before_q["patient_support_mean_n"],
                    "delta_robot_support_mean_n": after_q["robot_support_mean_n"]
                    - before_q["robot_support_mean_n"],
                    "delta_patient_positive_power_mean_w": after_q[
                        "patient_positive_power_mean_w"
                    ]
                    - before_q["patient_positive_power_mean_w"],
                    "delta_robot_positive_power_mean_w": after_q[
                        "robot_positive_power_mean_w"
                    ]
                    - before_q["robot_positive_power_mean_w"],
                }
            )

        before_mean = equal_cell_means(baseline_rows)
        after_mean = equal_cell_means(validation_rows)
        cell_counts = Counter(row["cell_key"] for row in training_rows)
        integrity = {
            "baseline_validation_did_not_update_source": baseline_state_unchanged,
            "exact_eighteen_equal_cell_training_episodes": len(training_rows) == 18
            and set(cell_counts.values()) == {2},
            "all_training_sessions_complete_finite": all(
                row["completed_by_time_limit"] and row["finite"]
                for row in training_rows
            ),
            "exact_equal_cell_replay_sampling": bool(sampled)
            and len(set(sampled.values())) == 1,
            "exact_576_finite_updates": len(updates) == 576
            and all(row["all_finite"] for row in updates),
            "paired_nine_complete_validations": len(baseline_rows) == 9
            and len(validation_rows) == 9
            and set(baseline_by_cell) == set(validation_by_cell)
            and all(
                row["completed_by_time_limit"] and row["finite"]
                for row in baseline_rows + validation_rows
            ),
            "all_validation_cells_have_qualified_samples": all(
                row["qualified_metrics"]["qualified_decision_count"] > 0
                for row in baseline_rows + validation_rows
            ),
            "no_force_limiting": all(
                row["robot_force_limit_count"] == 0
                for row in training_rows + baseline_rows + validation_rows
            ),
        }
        scientific = {
            "all_nine_candidate_cells_recover": all(
                row["recovered"] for row in validation_rows
            ),
            "candidate_recovery_action_exceeds_maintenance_action": after_mean[
                "recovery_mean_residual"
            ]
            > after_mean["qualified_mean_residual"],
            "qualified_mean_residual_reduced": after_mean[
                "qualified_mean_residual"
            ]
            < before_mean["qualified_mean_residual"],
            "qualified_exact_upper_fraction_reduced": after_mean[
                "qualified_exact_upper_fraction"
            ]
            < before_mean["qualified_exact_upper_fraction"],
            "qualified_robot_support_reduced": after_mean["robot_support_mean_n"]
            < before_mean["robot_support_mean_n"],
            "qualified_patient_support_not_reduced": after_mean[
                "patient_support_mean_n"
            ]
            >= before_mean["patient_support_mean_n"],
            "qualified_patient_positive_power_not_reduced": after_mean[
                "patient_positive_power_mean_w"
            ]
            >= before_mean["patient_positive_power_mean_w"],
            "no_cell_has_lower_patient_and_higher_robot_support": not any(
                row["delta_patient_support_mean_n"] < 0.0
                and row["delta_robot_support_mean_n"] > 0.0
                for row in paired
            ),
        }
        all_passed = all(integrity.values()) and all(scientific.values())
        status = (
            "small_transfer_direction_passed_not_retained"
            if all_passed
            else "stopped_small_transfer_scientific_failure"
        )
        torch.save(
            {
                "project": "V10",
                "status": status,
                "model_retained_for_deployment": False,
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": cfg.action_profile,
                "parameter_mapping": PARAMETER_MAPPING,
                "source_checkpoint_sha256": sha256(SOURCE_CHECKPOINT),
                "learner": learner.state_dict(),
            },
            CHECKPOINT,
        )
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "artifact_role": "small balanced transfer learnability diagnostic",
            "objective": "recover when needed, then preserve patient contribution while reducing robot substitution",
            "network_updates": len(updates),
            "source_update_count": source_update_count,
            "final_update_count": int(learner.update_count),
            "preflight": preflight,
            "baseline_equal_cell_means": before_mean,
            "candidate_equal_cell_means": after_mean,
            "paired_cell_differences": paired,
            "integrity_gates": integrity,
            "scientific_gates": scientific,
            "all_passed": all_passed,
            "model_retained_for_deployment": False,
            "runtime_seconds": time.perf_counter() - started,
        }
        write_json(REPORT, report)
        manifest.update(
            {
                "status": status,
                "finished_at": datetime.now().astimezone().isoformat(),
                "report": str(REPORT.resolve()),
                "checkpoint": str(CHECKPOINT.resolve()),
                "model_retained_for_deployment": False,
            }
        )
        write_json(MANIFEST, manifest)
        inventory()
        print(
            json.dumps(
                {
                    "status": status,
                    "all_passed": all_passed,
                    "runtime_seconds": report["runtime_seconds"],
                    "report": str(REPORT),
                },
                ensure_ascii=False,
            )
        )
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
