"""Run the approved V10 continuous ability-axis held-out generalization test."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_k30_phase_separated_aan_v10 as phase_analysis  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_nine_patient_shared_policy_pilot_v10 as previous  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    action_conditioned_training_scenarios,
)
from v10_candidates.continuous_task_first import (  # noqa: E402
    MeasuredTaskModeSupervisor,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousTaskFirstSAC,
    qualified_block_therapeutic_reward,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.controllers import RuleAANController  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_CONTINUOUS_ABILITY_AXIS_HELDOUT_GENERALIZATION_CONTRACT.md"
PREFIX = ROOT / "reports" / "E1_K30_CONTINUOUS_ABILITY_AXIS_HELDOUT_GENERALIZATION"
REPORT = PREFIX.with_suffix(".json")
CHECKPOINT = PREFIX.with_suffix(".checkpoint.pt")
MANIFEST = PREFIX.with_suffix(".manifest.json")
PHYSICAL_NPZ = PREFIX.with_suffix(".physical_trace.npz")
PHYSICAL_JSONL = PREFIX.with_suffix(".physical_trace.jsonl.gz")
DECISION_NPZ = PREFIX.with_suffix(".decision_trace.npz")
DECISION_JSONL = PREFIX.with_suffix(".decision_trace.jsonl.gz")
EVENTS_CSV = PREFIX.with_suffix(".events.csv")
EPISODES_CSV = PREFIX.with_suffix(".episodes.csv")
TRAINING_CSV = PREFIX.with_suffix(".training.csv")
INVENTORY = PREFIX.with_suffix(".inventory.json")

TRAIN_ABILITIES = (0.20, 0.80)
HELDOUT_ABILITY = 0.50
BRANCHES = tuple(branch.value for branch in previous.BRANCHES)
PHASES = tuple(float(value) for value in previous.PHASES)
TRAIN_GAZE = set(range(36))
VALIDATION_GAZE = set(range(36, 64))
TRAIN_SEED = 2026081021
TRAIN_SCHEDULER_SEED = 2026081022
TRAIN_SCENARIO_SEED = 2026081023
EXPLORATION_SEED = 2026081024
VALIDATION_SCHEDULER_SEED = 2026081025
VALIDATION_SCENARIO_SEED = 2026081026
PAIRING_SEED = 2026081027
HISTORY_STEPS = 8
TRAIN_EPISODES = 24
WARMUP_EPISODES = 6
UPDATES_PER_EPISODE = 32
EXPECTED_UPDATES = 608
PER_CELL_BATCH = 12
REPLAY_CAPACITY = 2048
VALIDATION_EPISODES = 12
TOLERANCE_M = 0.020

ARTIFACT_PATHS = (
    REPORT,
    CHECKPOINT,
    MANIFEST,
    PHYSICAL_NPZ,
    PHYSICAL_JSONL,
    DECISION_NPZ,
    DECISION_JSONL,
    EVENTS_CSV,
    EPISODES_CSV,
    TRAINING_CSV,
    INVENTORY,
)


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
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _configure_mechanism_module() -> None:
    """Point the approved mechanism implementation at this isolated contract."""
    mechanism.CONTRACT = CONTRACT
    mechanism.PREFIX = PREFIX
    mechanism.REPORT = REPORT
    mechanism.CHECKPOINT = CHECKPOINT
    mechanism.MANIFEST = MANIFEST
    mechanism.PHYSICAL_NPZ = PHYSICAL_NPZ
    mechanism.PHYSICAL_JSONL = PHYSICAL_JSONL
    mechanism.DECISION_NPZ = DECISION_NPZ
    mechanism.DECISION_JSONL = DECISION_JSONL
    mechanism.EVENTS_CSV = EVENTS_CSV
    mechanism.EPISODES_CSV = EPISODES_CSV
    mechanism.TRAINING_CSV = TRAINING_CSV
    mechanism.INVENTORY = INVENTORY
    mechanism.ARTIFACT_PATHS = ARTIFACT_PATHS
    mechanism.TRAIN_SEED = TRAIN_SEED
    mechanism.TRAIN_SCHEDULER_SEED = TRAIN_SCHEDULER_SEED
    mechanism.TRAIN_SCENARIO_SEED = TRAIN_SCENARIO_SEED
    mechanism.EXPLORATION_SEED = EXPLORATION_SEED
    mechanism.ABILITIES = TRAIN_ABILITIES
    mechanism.BRANCHES = BRANCHES
    mechanism.PHASES = PHASES
    mechanism.HISTORY_STEPS = HISTORY_STEPS
    mechanism.TRAIN_EPISODES = TRAIN_EPISODES
    mechanism.WARMUP_EPISODES = WARMUP_EPISODES
    mechanism.UPDATES_PER_EPISODE = UPDATES_PER_EPISODE
    mechanism.EXPECTED_UPDATES = EXPECTED_UPDATES
    mechanism.PER_CELL_BATCH = PER_CELL_BATCH
    mechanism.REPLAY_CAPACITY = REPLAY_CAPACITY
    mechanism.TOLERANCE_M = TOLERANCE_M


def _cell_key(ability: float, branch: str) -> str:
    return f"ability={ability:.2f}|branch={branch}"


def _validation_scenarios():
    return action_conditioned_training_scenarios(
        abilities=(HELDOUT_ABILITY,),
        response_branches=BRANCHES,
        phases_rad=PHASES,
        periods_seconds=(previous.PERIOD_SECONDS,),
        initial_tracking_error_m=previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=VALIDATION_SCENARIO_SEED,
    )


def _validation_env(config: Any, *, record: bool):
    wrapped = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=VALIDATION_SCHEDULER_SEED,
        scenarios=_validation_scenarios(),
        allowed_gaze_trials=VALIDATION_GAZE,
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision, repeat_steps
        ),
        record_paper_physical_trace=record,
    )


def _validation_source_map(config: Any) -> list[dict[str, Any]]:
    env = _validation_env(config, record=False)
    rows = []
    try:
        for index in range(VALIDATION_EPISODES):
            _, info = env.reset(
                seed=VALIDATION_SCHEDULER_SEED if index == 0 else None
            )
            rows.append(
                {
                    "episode_index": index,
                    "cell_key": _cell_key(
                        float(info["episode_initial_ability"]),
                        str(info["training_response_branch"]),
                    ),
                    "initial_phase_rad": float(info["initial_phase_rad"]),
                    "gaze_source_sequence_index": int(
                        info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        info["training_gaze_source_start_index"]
                    ),
                }
            )
    finally:
        env.close()
    return rows


def preflight() -> dict[str, Any]:
    _configure_mechanism_module()
    mechanism_result = mechanism.preflight()
    config = k30._temporary_k30_config()
    scenarios = _validation_scenarios()
    source_map_first = _validation_source_map(config)
    source_map_second = _validation_source_map(config)
    cells = Counter(row["cell_key"] for row in source_map_first)
    phases = defaultdict(set)
    for row in source_map_first:
        phases[row["cell_key"]].add(round(row["initial_phase_rad"], 12))
    gates = {
        "mechanism_interface_and_recording_preflight": mechanism_result["all_passed"],
        "six_training_cells_declared": len(mechanism._declared_cells()) == 6,
        "training_cycles_cover_six_cells": all(
            len(mechanism._training_cycle_scenarios(cycle)) == 6
            for cycle in range(len(PHASES))
        ),
        "twelve_heldout_scenarios_declared": len(scenarios) == VALIDATION_EPISODES,
        "heldout_ability_only": all(
            math.isclose(float(row.ability), HELDOUT_ABILITY)
            for row in scenarios
        ),
        "heldout_three_processes_four_phases_each": len(cells) == 3
        and set(cells.values()) == {4}
        and all(len(value) == 4 for value in phases.values()),
        "heldout_gaze_sources_in_declared_range": all(
            row["gaze_source_sequence_index"] in VALIDATION_GAZE
            for row in source_map_first
        ),
        "heldout_mapping_deterministic": source_map_first == source_map_second,
        "train_validation_gaze_sources_disjoint": TRAIN_GAZE.isdisjoint(
            VALIDATION_GAZE
        ),
    }
    return {
        "gates": gates,
        "all_passed": all(gates.values()),
        "mechanism_preflight": mechanism_result,
        "validation_source_map": source_map_first,
    }


def _compact_episode(episode: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in episode.items() if key != "decision_trace"}


def _evaluate_continuous(
    config: Any,
    learner: ContinuousTaskFirstSAC,
    recorder: mechanism.RunRecorder,
) -> list[dict[str, Any]]:
    env = _validation_env(config, record=True)
    episodes = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            episodes.append(
                mechanism._run_episode(
                    env=env,
                    config=config,
                    learner=learner,
                    replay=None,
                    recorder=recorder,
                    episode_index=episode_index,
                    split="validation_continuous",
                    exploration_targets=None,
                    deterministic=True,
                    reset_seed=(
                        VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
                    ),
                )
            )
    finally:
        env.close()
    return episodes


def _evaluate_reference(
    config: Any,
    *,
    name: str,
    recorder: mechanism.RunRecorder,
) -> list[dict[str, Any]]:
    if name not in {"fixed_k30", "rule_aan"}:
        raise ValueError("unknown reference controller")
    env = _validation_env(config, record=True)
    contract = ActionContract(config.action_profile)
    fixed_normalized = float(contract.residual_to_normalized([0.0])[0])
    rule = RuleAANController(contract) if name == "rule_aan" else None
    episodes = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            observation, reset_info = env.reset(
                seed=VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            initial_reset_info = dict(reset_info)
            info_for_controller = dict(reset_info)
            if rule is not None:
                rule.reset()
            supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
            previous_executed_residual = 0.0
            trace = []
            terminated = False
            truncated = False
            for decision_index in range(decisions_per_episode(config)):
                start_observation = np.asarray(observation, dtype=np.float64).copy()
                mode = supervisor.mode
                if rule is None:
                    requested_normalized = fixed_normalized
                    selection_mode = "fixed_k30"
                else:
                    requested_normalized = float(
                        np.asarray(
                            rule.predict(observation, info_for_controller)
                        ).reshape(-1)[0]
                    )
                    selection_mode = "existing_rule_aan_continuous"
                next_observation, _, terminated, truncated, info = env.step(
                    np.asarray([requested_normalized], dtype=np.float32)
                )
                block_median = float(
                    np.median(np.asarray(info["macro_tracking_errors_m"], dtype=float))
                )
                next_mode = supervisor.observe_completed_block(
                    block_median
                ).current_mode
                executed_residual = float(np.asarray(info["policy_action"])[0])
                reward, components = qualified_block_therapeutic_reward(
                    block_median_error_m=block_median,
                    patient_support_impulse_n_s=float(
                        info["macro_patient_active_task_support_impulse_n_s"]
                    ),
                    robot_support_impulse_n_s=float(
                        info["macro_robot_task_support_impulse_n_s"]
                    ),
                    executed_residual=executed_residual,
                    previous_executed_residual=previous_executed_residual,
                )
                row = mechanism._continuous_trace_row(
                    config=config,
                    decision_index=decision_index,
                    start_observation=start_observation,
                    next_observation=next_observation,
                    requested_normalized=requested_normalized,
                    therapeutic_reward=reward,
                    reward_components=components,
                    info=info,
                    mode=mode,
                    next_mode=next_mode,
                    selection_mode=selection_mode,
                    policy_decision=None,
                )
                cell = _cell_key(
                    float(reset_info["episode_initial_ability"]),
                    str(reset_info["training_response_branch"]),
                )
                trace.append(
                    recorder.append_decision(
                        row,
                        split=f"validation_{name}",
                        episode_index=episode_index,
                        cell_key=cell,
                    )
                )
                observation = next_observation
                info_for_controller = info
                previous_executed_residual = executed_residual
                if terminated or truncated:
                    break
            episode = mechanism._episode_summary(
                episode_index=episode_index,
                reset_info=initial_reset_info,
                trace=trace,
                terminated=terminated,
                truncated=truncated,
            )
            episode["cell_key"] = trace[0]["cell_key"]
            recorder.episodes.append(
                {"split": f"validation_{name}", **_compact_episode(episode)}
            )
            episodes.append(episode)
    finally:
        env.close()
    return episodes


def _episode_kinematics(episode: dict[str, Any]) -> dict[str, float]:
    trace = episode["decision_trace"]
    velocities = np.asarray(
        [value[:2] for row in trace for value in row["endpoint_velocity_trace_mps"]],
        dtype=np.float64,
    )
    speed = np.linalg.norm(velocities, axis=1)
    acceleration = np.linalg.norm(np.diff(velocities, axis=0) / 0.02, axis=1)
    peaks = int(
        np.sum((speed[1:-1] > speed[:-2]) & (speed[1:-1] >= speed[2:]))
    )
    result = {
        "speed_mean_mps": float(np.mean(speed)),
        "speed_p95_mps": float(np.quantile(speed, 0.95)),
        "speed_p99_mps": float(np.quantile(speed, 0.99)),
        "speed_max_mps": float(np.max(speed)),
        "acceleration_p95_mps2": float(np.quantile(acceleration, 0.95)),
        "speed_peak_count": peaks,
    }
    for threshold in (0.10, 0.15, 0.20):
        mask = speed > threshold
        longest = 0
        current = 0
        for value in mask:
            current = current + 1 if value else 0
            longest = max(longest, current)
        key = str(threshold).replace(".", "_")
        result[f"speed_above_{key}_duration_s"] = float(np.sum(mask) * 0.02)
        result[f"speed_above_{key}_longest_s"] = float(longest * 0.02)
    return result


def _episode_outcomes(episode: dict[str, Any]) -> dict[str, Any]:
    trace = episode["decision_trace"]
    qualified = [row for row in trace if row["block_median_tracking_error_m"] <= TOLERANCE_M]
    duration = 25.0
    phase = phase_analysis._episode_phase_metrics(episode)
    return {
        "episode_index": int(episode["episode_index"]),
        "cell_key": str(episode["cell_key"]),
        "response_branch": str(episode["response_branch"]),
        "initial_phase_rad": float(episode["initial_phase_rad"]),
        "episode_seed": int(episode["episode_seed"]),
        "gaze_source_sequence_index": int(episode["gaze_source_sequence_index"]),
        "gaze_source_start_index": int(episode["gaze_source_start_index"]),
        "effective_patient_task_support_n": float(
            sum(row["block_patient_active_task_support_impulse_n_s"] for row in qualified)
            / duration
        ),
        "effective_robot_task_support_n": float(
            sum(row["block_robot_task_support_impulse_n_s"] for row in qualified)
            / duration
        ),
        "effective_patient_positive_power_w": float(
            sum(row["block_patient_active_task_positive_work_j"] for row in qualified)
            / duration
        ),
        "effective_robot_positive_power_w": float(
            sum(row["block_robot_task_positive_work_j"] for row in qualified)
            / duration
        ),
        "qualified_fraction": float(phase["qualified_fraction"]),
        "recovered": bool(phase["recovered"]),
        "recovery_time_seconds": phase["recovery_time_seconds"],
        "normalized_excess_error_area_seconds": float(
            phase["normalized_excess_error_area_seconds"]
        ),
        **_episode_kinematics(episode),
    }


def _aggregate_outcomes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [_episode_outcomes(row) for row in episodes]
    numeric = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and key not in {"episode_index", "episode_seed", "gaze_source_sequence_index", "gaze_source_start_index"}
    ]
    aggregate = {
        f"equal_weight_mean_{key}": float(np.mean([row[key] for row in rows]))
        for key in numeric
        if all(row[key] is not None for row in rows)
    }
    by_branch = {}
    for branch in BRANCHES:
        selected = [row for row in rows if row["response_branch"] == branch]
        by_branch[branch] = {
            f"mean_{key}": float(np.mean([row[key] for row in selected]))
            for key in numeric
            if all(row[key] is not None for row in selected)
        }
    return {"episodes": rows, "aggregate": aggregate, "by_branch": by_branch}


def _provenance(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "cell_key": row["cell_key"],
            "initial_phase_rad": row["initial_phase_rad"],
            "episode_seed": row["episode_seed"],
            "gaze_source_sequence_index": row["gaze_source_sequence_index"],
            "gaze_source_start_index": row["gaze_source_start_index"],
        }
        for row in episodes
    ]


def _save_checkpoint(config: Any, learner: ContinuousTaskFirstSAC, status: str) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "continuous ability-axis held-out generalization checkpoint",
            "status": status,
            "model_retained_for_deployment": False,
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "history_steps": HISTORY_STEPS,
            "train_abilities": TRAIN_ABILITIES,
            "heldout_ability": HELDOUT_ABILITY,
            "seeds": {
                "training": TRAIN_SEED,
                "scheduler": TRAIN_SCHEDULER_SEED,
                "scenario": TRAIN_SCENARIO_SEED,
                "exploration": EXPLORATION_SEED,
                "validation_scheduler": VALIDATION_SCHEDULER_SEED,
                "validation_scenario": VALIDATION_SCENARIO_SEED,
                "pairing": PAIRING_SEED,
            },
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )


def _inventory(paths: Iterable[Path], counts: dict[str, int]) -> None:
    _write_json(
        INVENTORY,
        {
            "counts": counts,
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for path in paths
                if path.exists()
            ],
        },
    )


def run() -> dict[str, Any]:
    _configure_mechanism_module()
    existing = [str(path) for path in ARTIFACT_PATHS if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite artifacts: " + ", ".join(existing))
    preflight_result = preflight()
    if not preflight_result["all_passed"]:
        raise RuntimeError("preflight failed before formal collection")
    torch.set_num_threads(1)
    started = time.perf_counter()
    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "seeds": {
            "training": TRAIN_SEED,
            "scheduler": TRAIN_SCHEDULER_SEED,
            "scenario": TRAIN_SCENARIO_SEED,
            "exploration": EXPLORATION_SEED,
            "validation_scheduler": VALIDATION_SCHEDULER_SEED,
            "validation_scenario": VALIDATION_SCENARIO_SEED,
            "pairing": PAIRING_SEED,
        },
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "preflight": preflight_result,
    }
    _write_json(MANIFEST, manifest)
    recorder = mechanism.RunRecorder()
    config = k30._temporary_k30_config()
    learner: ContinuousTaskFirstSAC | None = None
    try:
        learner, training = mechanism._train(config, recorder)
        training_passed = all(training["integrity_gates"].values())
        _save_checkpoint(
            config,
            learner,
            "training_structure_passed" if training_passed else "training_structure_failed",
        )
        if not training_passed:
            report = {
                "project": "V10",
                "status": "stopped_training_integrity_failure",
                "all_gates_passed": False,
                "preflight": preflight_result,
                "training": training,
            }
        else:
            continuous = _evaluate_continuous(config, learner, recorder)
            fixed = _evaluate_reference(config, name="fixed_k30", recorder=recorder)
            rule = _evaluate_reference(config, name="rule_aan", recorder=recorder)
            outcomes = {
                "continuous": _aggregate_outcomes(continuous),
                "fixed_k30": _aggregate_outcomes(fixed),
                "rule_aan": _aggregate_outcomes(rule),
            }
            provenance = {
                "continuous": _provenance(continuous),
                "fixed_k30": _provenance(fixed),
                "rule_aan": _provenance(rule),
            }
            paired = (
                provenance["continuous"]
                == provenance["fixed_k30"]
                == provenance["rule_aan"]
            )
            training_gaze = set(training["gaze_sources"])
            validation_gaze = {
                row["gaze_source_sequence_index"]
                for row in outcomes["continuous"]["episodes"]
            }
            integrity = {
                "training_integrity_complete": training_passed,
                "exact_twelve_sessions_per_controller": all(
                    len(rows) == VALIDATION_EPISODES
                    for rows in (continuous, fixed, rule)
                ),
                "all_validation_sessions_complete_finite": all(
                    row["completed_by_time_limit"]
                    and row["finite"]
                    and not row["numerical_failure"]
                    for rows in (continuous, fixed, rule)
                    for row in rows
                ),
                "no_validation_robot_force_limit": all(
                    row["robot_force_limit_count"] == 0
                    for rows in (continuous, fixed, rule)
                    for row in rows
                ),
                "controllers_exactly_paired": paired,
                "heldout_ability_absent_from_training": all(
                    not math.isclose(float(key.split("|")[0].split("=")[1]), HELDOUT_ABILITY)
                    for key in training["cell_episode_counts"]
                ),
                "training_validation_gaze_sources_disjoint": training_gaze.isdisjoint(
                    validation_gaze
                ),
                "validation_gaze_sources_in_declared_range": validation_gaze.issubset(
                    VALIDATION_GAZE
                ),
                "all_ordered_traces_complete": recorder.decision_count
                == TRAIN_EPISODES * 50 + 3 * VALIDATION_EPISODES * 50
                and recorder.physical_count
                == TRAIN_EPISODES * 1250 + 3 * VALIDATION_EPISODES * 1250,
            }
            key = "equal_weight_mean_effective_patient_task_support_n"
            continuous_patient = outcomes["continuous"]["aggregate"][key]
            fixed_patient = outcomes["fixed_k30"]["aggregate"][key]
            rule_patient = outcomes["rule_aan"]["aggregate"][key]
            branch_gates = {
                branch: outcomes["continuous"]["by_branch"][branch][
                    "mean_effective_patient_task_support_n"
                ]
                >= min(
                    outcomes["fixed_k30"]["by_branch"][branch][
                        "mean_effective_patient_task_support_n"
                    ],
                    outcomes["rule_aan"]["by_branch"][branch][
                        "mean_effective_patient_task_support_n"
                    ],
                )
                for branch in BRANCHES
            }
            scientific = {
                "heldout_effective_patient_contribution_not_lower_than_stronger_reference": continuous_patient
                >= max(fixed_patient, rule_patient),
                "no_heldout_process_below_both_references": all(branch_gates.values()),
                "frozen_policy_executes_therapy_actor_in_every_session": all(
                    row["entered_therapy"] and row["executed_feasible_actor_proposal"]
                    for row in continuous
                ),
            }
            assert_patient_specific_primary_gates({**integrity, **scientific})
            passed = all(integrity.values()) and all(scientific.values())
            _save_checkpoint(
                config,
                learner,
                "ability_axis_generalization_passed"
                if passed
                else "ability_axis_scientific_gate_failed",
            )
            report = {
                "project": "V10",
                "created_at": datetime.now().astimezone().isoformat(),
                "status": "passed" if passed else "stopped_scientific_failure",
                "scope": "continuous ability-axis held-out generalization",
                "contract": str(CONTRACT.resolve()),
                "contract_sha256": _sha256(CONTRACT),
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "preflight": preflight_result,
                "training": training,
                "validation": outcomes,
                "provenance": provenance,
                "integrity_gates": integrity,
                "scientific_gates": scientific,
                "branch_scientific_gates": branch_gates,
                "all_training_gates_passed": training_passed,
                "all_validation_integrity_gates_passed": all(integrity.values()),
                "all_scientific_gates_passed": all(scientific.values()),
                "all_gates_passed": passed,
                "model_retained_for_deployment": False,
                "checkpoint_scope": "ability-axis held-out generalization evidence",
                "runtime_seconds": float(time.perf_counter() - started),
                "next_step_policy": (
                    "design participation-response-axis held-out test"
                    if passed
                    else "stop; no tuning or scientific rerun"
                ),
            }
        _write_json(REPORT, report)
        return report
    except Exception as error:
        manifest.update(
            {
                "status": "mechanical_failure",
                "ended_at": datetime.now().astimezone().isoformat(),
                "failure_type": type(error).__name__,
                "failure_message": str(error),
            }
        )
        _write_json(MANIFEST, manifest)
        raise
    finally:
        recorder.close()
        if REPORT.exists():
            final = json.loads(REPORT.read_text(encoding="utf-8"))
            manifest.update(
                {
                    "status": final["status"],
                    "ended_at": datetime.now().astimezone().isoformat(),
                    "runtime_seconds": float(time.perf_counter() - started),
                    "all_gates_passed": bool(final.get("all_gates_passed", False)),
                }
            )
            _write_json(MANIFEST, manifest)
        _inventory(
            [
                REPORT,
                CHECKPOINT,
                MANIFEST,
                PHYSICAL_NPZ,
                PHYSICAL_JSONL,
                DECISION_NPZ,
                DECISION_JSONL,
                EVENTS_CSV,
                EPISODES_CSV,
                TRAINING_CSV,
            ],
            {
                "physical_rows": recorder.physical_count,
                "decision_rows": recorder.decision_count,
                "episode_rows": len(recorder.episodes),
                "training_rows": len(recorder.training),
                "event_rows": len(recorder.events),
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight()
        print(json.dumps(result, indent=2, default=_json_default))
        return 0 if result["all_passed"] else 2
    report = run()
    summary = {
        "status": report["status"],
        "all_gates_passed": report.get("all_gates_passed", False),
        "failed_training_gates": [
            name
            for name, passed in report.get("training", {})
            .get("integrity_gates", {})
            .items()
            if not passed
        ],
        "failed_integrity_gates": [
            name
            for name, passed in report.get("integrity_gates", {}).items()
            if not passed
        ],
        "failed_scientific_gates": [
            name
            for name, passed in report.get("scientific_gates", {}).items()
            if not passed
        ],
        "report": str(REPORT),
        "checkpoint": str(CHECKPOINT),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report.get("all_gates_passed", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
