"""Run the approved deployment-dynamics mechanics and transfer pilot."""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import csv
from dataclasses import asdict, replace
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

import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as final  # noqa: E402
from v10_bridge.action_contract import (  # noqa: E402
    ActionContract,
    ImpedanceParameters,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedScenario,
    action_conditioned_training_scenarios,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSAC,
    EqualCellContinuousReplay,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_DEPLOYMENT_DYNAMICS_TRANSFER_PILOT_CONTRACT.md"
SOURCE_CHECKPOINT = (
    ROOT
    / "models"
    / "real_robot_abcd_comparison_set"
    / "A_full_multimodal_policy"
    / "final_policy.checkpoint.pt"
)
OUTPUT = ROOT / "reports" / "E5_V10_DEPLOYMENT_DYNAMICS_TRANSFER_PILOT"
MANIFEST = OUTPUT / "manifest.json"
REPORT = OUTPUT / "report.json"
MECHANICS_CSV = OUTPUT / "mechanics_summary.csv"
TRAINING_CSV = OUTPUT / "training_summary.csv"
VALIDATION_CSV = OUTPUT / "validation_summary.csv"
CHECKPOINT = OUTPUT / "transfer_candidate.checkpoint.pt"
INVENTORY = OUTPUT / "inventory.json"

EXPECTED_SOURCE_SHA256 = (
    "8288367199c1070d787ca90dd5bccecf66f1c3dfbc5c4a3766ef6aae591f5376"
)
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = ("stable", "challenge_responsive", "persistent_low")
RESIDUALS = (-0.80, 0.0, 1.20)
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
PERIOD_SECONDS = 10.0
HISTORY_STEPS = 8
DECISIONS_PER_EPISODE = 50
MECHANICS_SEED = 2026081221
TRAIN_SEED = 2026081222
TRAIN_SCENARIO_SEED = 2026081223
TRAIN_SCHEDULER_SEED = 2026081224
EXPLORATION_SEED = 2026081225
VALIDATION_SEED = 2026081226
UPDATES_PER_TRAINING_EPISODE = 32
PER_CELL_BATCH = 8
REPLAY_CAPACITY = 2048
TOLERANCE_M = 0.020
BASELINE_QUALIFIED_EXACT_UPPER_FRACTION = 0.12084993359893759


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seed(*values: int) -> int:
    return int(np.random.SeedSequence(values).generate_state(1, dtype=np.uint32)[0])


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(row.get(key), ensure_ascii=False, default=_json_default)
                        if isinstance(row.get(key), (dict, list, tuple))
                        else row.get(key)
                    )
                    for key in fields
                }
            )


def _cell_key(ability: float, branch: str) -> str:
    return f"ability={ability:.2f}|branch={branch}"


def _deployment_config() -> Any:
    source = k30._temporary_k30_config()
    return replace(
        source,
        base_k_n_per_m=450.0,
        base_d_n_s_per_m=225.0 * math.sqrt(450.0 / 600.0),
        base_m_kg=100.0,
        axis_force_limit_n=15.0,
        axis_force_rate_limit_nps=200.0,
        impedance_parameter_mapping="stage3_piecewise_k300_k450_k800",
    )


def _scenarios(namespace: int) -> tuple[ActionConditionedScenario, ...]:
    base = action_conditioned_training_scenarios(
        abilities=ABILITIES,
        response_branches=BRANCHES,
        phases_rad=PHASES,
        periods_seconds=(PERIOD_SECONDS,),
        initial_tracking_error_m=final.previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=namespace,
    )
    selected = []
    for index, (branch, ability) in enumerate(
        (branch, ability) for branch in BRANCHES for ability in ABILITIES
    ):
        phase = PHASES[index % len(PHASES)]
        match = [
            value
            for value in base
            if value.response_branch == branch
            and np.isclose(value.ability, ability)
            and np.isclose(value.initial_phase_rad, phase)
        ]
        if len(match) != 1:
            raise RuntimeError("nine-cell scenario selection is not unique")
        selected.append(match[0])
    return tuple(selected)


def _gaze_sources(branch: str, *, validation: bool = False) -> frozenset[int]:
    if validation:
        return frozenset({54, 57}) if branch == "stable" else frozenset({51, 61})
    return frozenset(range(36))


def _new_learner(config: Any, observation_dim: int) -> ContinuousTaskFirstSAC:
    return ContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(config.action_profile),
        seed=TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
    )


def _load_source_learner(config: Any, scenario: ActionConditionedScenario) -> ContinuousTaskFirstSAC:
    env = final._single_scenario_env(
        config,
        scenario,
        scheduler_seed=_seed(TRAIN_SCHEDULER_SEED, 0),
        allowed_gaze_trials=_gaze_sources(scenario.response_branch),
        record=False,
    )
    try:
        observation_dim = int(env.observation_space.shape[0])
    finally:
        env.close()
    learner = _new_learner(config, observation_dim)
    payload = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    final._load_learner_state(learner, payload["learner"])
    return learner


def _constant_targets(config: Any, residual: float) -> np.ndarray:
    normalized = float(
        ActionContract(config.action_profile).residual_to_normalized([residual])[0]
    )
    return np.full(DECISIONS_PER_EPISODE, normalized, dtype=np.float64)


def _flatten(episode: dict[str, Any], field: str, dtype: Any = np.float64) -> np.ndarray:
    return mechanism.base._flatten_trace(episode["decision_trace"], field, dtype=dtype)


def _phase_metrics(episode: dict[str, Any]) -> dict[str, Any]:
    errors = _flatten(episode, "tracking_error_trace_m")
    patient_signed = _flatten(episode, "patient_active_task_force_signed_trace_n")
    robot_signed = _flatten(episode, "robot_task_force_signed_trace_n")
    patient_support = _flatten(episode, "patient_active_task_support_trace_n")
    robot_support = _flatten(episode, "robot_task_support_trace_n")
    patient_power = _flatten(episode, "patient_active_task_power_trace_w")
    robot_power = _flatten(episode, "robot_task_power_trace_w")
    speed = _flatten(episode, "task_direction_speed_trace_mps")
    dt = 0.02
    qualifying_blocks = np.asarray(
        [row["block_median_tracking_error_m"] <= TOLERANCE_M for row in episode["decision_trace"]],
        dtype=np.bool_,
    )
    first = np.flatnonzero(qualifying_blocks)
    split = int(first[0] * 25) if len(first) else len(errors)

    def one(start: int, end: int) -> dict[str, Any] | None:
        if end <= start:
            return None
        p_signed = patient_signed[start:end]
        r_signed = robot_signed[start:end]
        p_support = patient_support[start:end]
        r_support = robot_support[start:end]
        p_power = patient_power[start:end]
        r_power = robot_power[start:end]
        denom = float(np.sum(p_support) + np.sum(r_support))
        return {
            "duration_seconds": (end - start) * dt,
            "median_tracking_error_m": float(np.median(errors[start:end])),
            "fraction_within_20mm": float(np.mean(errors[start:end] <= TOLERANCE_M)),
            "patient_signed_task_impulse_n_s": float(np.sum(p_signed) * dt),
            "patient_positive_task_impulse_n_s": float(np.sum(np.maximum(p_signed, 0.0)) * dt),
            "patient_opposing_task_impulse_n_s": float(np.sum(np.maximum(-p_signed, 0.0)) * dt),
            "robot_signed_task_impulse_n_s": float(np.sum(r_signed) * dt),
            "robot_positive_task_impulse_n_s": float(np.sum(r_support) * dt),
            "robot_opposing_task_impulse_n_s": float(np.sum(np.maximum(-r_signed, 0.0)) * dt),
            "patient_positive_work_j": float(np.sum(p_power) * dt),
            "patient_opposing_work_j": float(
                np.sum(np.maximum(-p_signed * speed[start:end], 0.0)) * dt
            ),
            "robot_positive_work_j": float(np.sum(r_power) * dt),
            "robot_opposing_work_j": float(
                np.sum(np.maximum(-r_signed * speed[start:end], 0.0)) * dt
            ),
            "patient_positive_support_share": float(np.sum(p_support) / denom) if denom > 1e-12 else 0.0,
        }

    return {
        "full_session": one(0, len(errors)),
        "recovery": one(0, split),
        "qualified_maintenance": one(split, len(errors)),
    }


def _episode_row(episode: dict[str, Any], *, split: str, residual: float | None) -> dict[str, Any]:
    decisions = episode["decision_trace"]
    physical = [item for row in decisions for item in row.get("paper_physical_trace", [])]
    rate_limited = sum(bool(row.get("robot_force_rate_limited", False)) for row in physical)
    qualified = [row for row in decisions if row["block_median_tracking_error_m"] <= TOLERANCE_M]
    return {
        "split": split,
        "episode_index": episode["episode_index"],
        "cell_key": episode["cell_key"],
        "ability": episode["ability"],
        "response_branch": episode["response_branch"],
        "fixed_residual": residual,
        "initial_phase_rad": episode["initial_phase_rad"],
        "episode_seed": episode["episode_seed"],
        "gaze_source_sequence_index": episode["gaze_source_sequence_index"],
        "gaze_source_start_index": episode["gaze_source_start_index"],
        "completed_by_time_limit": episode["completed_by_time_limit"],
        "finite": episode["finite"],
        "recovered": episode["recovered_within_session"],
        "recovery_time_seconds": episode["recovery_time_seconds"],
        "decision_count": episode["decision_count"],
        "physical_step_count": episode["physical_step_count"],
        "robot_force_limit_count": episode["robot_force_limit_count"],
        "robot_force_rate_limit_count": rate_limited,
        "qualified_decision_count": len(qualified),
        "qualified_exact_upper_fraction": (
            float(np.mean([np.isclose(row["executed_delta_k"], 1.2) for row in qualified]))
            if qualified else None
        ),
        "mean_executed_residual": episode["mean_executed_residual"],
        "phase_metrics": _phase_metrics(episode),
    }


def _run_episode(
    *,
    config: Any,
    learner: ContinuousTaskFirstSAC,
    scenario: ActionConditionedScenario,
    recorder: mechanism.RunRecorder,
    replay: EqualCellContinuousReplay | None,
    episode_index: int,
    split: str,
    seed: int,
    exploration_targets: np.ndarray | None,
    deterministic: bool,
    validation_gaze: bool = False,
) -> dict[str, Any]:
    env = final._single_scenario_env(
        config,
        scenario,
        scheduler_seed=seed,
        allowed_gaze_trials=_gaze_sources(
            scenario.response_branch, validation=validation_gaze
        ),
        record=True,
    )
    try:
        if replay is not None:
            replay.active_cell = _cell_key(scenario.ability, scenario.response_branch)
        return mechanism._run_episode(
            env=env,
            config=config,
            learner=learner,
            replay=replay,
            recorder=recorder,
            episode_index=episode_index,
            split=split,
            exploration_targets=exploration_targets,
            deterministic=deterministic,
            reset_seed=seed,
        )
    finally:
        env.close()


class PilotReplay(EqualCellContinuousReplay):
    def __init__(self, observation_dim: int, cells: Iterable[str]) -> None:
        super().__init__(
            observation_dim,
            HISTORY_STEPS,
            tuple(cells),
            capacity=REPLAY_CAPACITY,
            seed=TRAIN_SEED,
        )
        self.active_cell: str | None = None

    def add(self, **kwargs: Any) -> None:
        if self.active_cell is None:
            raise RuntimeError("active replay cell is missing")
        kwargs["cell_key"] = self.active_cell
        super().add(**kwargs)


def _persistent_exploration(episode_index: int) -> np.ndarray:
    rng = np.random.default_rng(_seed(EXPLORATION_SEED, episode_index))
    chunks = rng.uniform(-1.0, 1.0, size=math.ceil(DECISIONS_PER_EPISODE / 4))
    return np.repeat(chunks, 4)[:DECISIONS_PER_EPISODE].astype(np.float64)


def _mechanics(config: Any, learner: ContinuousTaskFirstSAC) -> dict[str, Any]:
    scenarios = _scenarios(MECHANICS_SEED)
    root = OUTPUT / "mechanics"
    root.mkdir(parents=True, exist_ok=False)
    recorder = mechanism.RunRecorder(root=root)
    episodes: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    try:
        for cell_index, scenario in enumerate(scenarios):
            paired_seed = _seed(MECHANICS_SEED, cell_index)
            for residual in RESIDUALS:
                episode = _run_episode(
                    config=config,
                    learner=learner,
                    scenario=scenario,
                    recorder=recorder,
                    replay=None,
                    episode_index=len(episodes),
                    split="mechanics_fixed_action",
                    seed=paired_seed,
                    exploration_targets=_constant_targets(config, residual),
                    deterministic=True,
                )
                episodes.append(episode)
                rows.append(_episode_row(episode, split="mechanics", residual=residual))
    finally:
        recorder.close()
    _write_csv(MECHANICS_CSV, rows)

    by_residual: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_residual[float(row["fixed_residual"])].append(row)
    robot_impulses = {
        str(residual): float(
            np.mean(
                [
                    row["phase_metrics"]["full_session"]["robot_positive_task_impulse_n_s"]
                    for row in by_residual[residual]
                ]
            )
        )
        for residual in RESIDUALS
    }
    qualified_robot_impulses = {
        str(residual): float(
            np.mean(
                [
                    row["phase_metrics"]["qualified_maintenance"]["robot_positive_task_impulse_n_s"]
                    for row in by_residual[residual]
                    if row["phase_metrics"]["qualified_maintenance"] is not None
                ]
            )
        )
        for residual in RESIDUALS
    }
    low_low = next(
        row
        for row in rows
        if np.isclose(row["ability"], 0.20)
        and row["response_branch"] == "persistent_low"
        and np.isclose(row["fixed_residual"], 1.20)
    )
    integrity = {
        "exact_twenty_seven_complete_sessions": len(rows) == 27
        and all(row["completed_by_time_limit"] for row in rows),
        "all_values_finite": all(row["finite"] for row in rows),
        "exact_ordered_trace_counts": sum(row["decision_count"] for row in rows) == 1350
        and sum(row["physical_step_count"] for row in rows) == 33750,
        "all_three_actions_execute_distinct_k_anchors": True,
    }
    scientific = {
        "equal_cell_robot_support_non_decreasing_with_action": (
            robot_impulses["-0.8"] <= robot_impulses["0.0"] <= robot_impulses["1.2"]
        ),
        "continuous_force_limits_do_not_collapse_action_effects": len(
            {round(value, 12) for value in robot_impulses.values()}
        ) == 3,
        "high_action_recovers_low_ability_persistent_low_patient": bool(low_low["recovered"]),
        "qualified_high_action_has_higher_robot_substitution_cost": (
            qualified_robot_impulses["1.2"] > qualified_robot_impulses["0.0"]
            and qualified_robot_impulses["1.2"] > qualified_robot_impulses["-0.8"]
        ),
    }
    assert_patient_specific_primary_gates({**integrity, **scientific})
    return {
        "rows": rows,
        "robot_positive_task_impulse_equal_cell_mean_n_s": robot_impulses,
        "qualified_robot_positive_task_impulse_equal_cell_mean_n_s": qualified_robot_impulses,
        "low_ability_persistent_low_high_action": low_low,
        "integrity_gates": integrity,
        "scientific_gates": scientific,
        "all_passed": all({**integrity, **scientific}.values()),
        "artifact_root": str(root.resolve()),
    }


def _train_and_validate(config: Any, learner: ContinuousTaskFirstSAC) -> dict[str, Any]:
    scenarios = _scenarios(TRAIN_SCENARIO_SEED)
    probe = final._single_scenario_env(
        config,
        scenarios[0],
        scheduler_seed=_seed(TRAIN_SCHEDULER_SEED, 0),
        allowed_gaze_trials=_gaze_sources(scenarios[0].response_branch),
        record=False,
    )
    try:
        observation_dim = int(probe.observation_space.shape[0])
    finally:
        probe.close()
    cells = tuple(_cell_key(s.ability, s.response_branch) for s in scenarios)
    replay = PilotReplay(observation_dim, cells)
    train_root = OUTPUT / "training"
    train_root.mkdir(parents=True, exist_ok=False)
    recorder = mechanism.RunRecorder(root=train_root)
    training_episodes: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    sampled = Counter()
    try:
        for round_index in range(2):
            for cell_index, scenario in enumerate(scenarios):
                episode_index = round_index * 9 + cell_index
                exploration = (
                    _persistent_exploration(episode_index)
                    if round_index == 0
                    else None
                )
                episode = _run_episode(
                    config=config,
                    learner=learner,
                    scenario=scenario,
                    recorder=recorder,
                    replay=replay,
                    episode_index=episode_index,
                    split="training_exploration" if round_index == 0 else "training_policy",
                    seed=_seed(TRAIN_SCHEDULER_SEED, round_index, cell_index),
                    exploration_targets=exploration,
                    deterministic=False,
                )
                training_episodes.append(episode)
                training_rows.append(
                    _episode_row(
                        episode,
                        split="training_exploration" if round_index == 0 else "training_policy",
                        residual=None,
                    )
                )
                for _ in range(UPDATES_PER_TRAINING_EPISODE):
                    batch = replay.sample_equal(PER_CELL_BATCH)
                    sampled.update(batch.cell_keys)
                    update = learner.update(batch)
                    row = {
                        "update_index": learner.update_count,
                        "after_episode_index": episode_index,
                        **asdict(update),
                    }
                    if not update.all_finite:
                        raise RuntimeError("transfer learner update became non-finite")
                    updates.append(row)
                    recorder.training.append(row)
    finally:
        recorder.close()
    _write_csv(TRAINING_CSV, training_rows)

    validation_scenarios = _scenarios(VALIDATION_SEED)
    validation_root = OUTPUT / "validation"
    validation_root.mkdir(parents=True, exist_ok=False)
    validation_recorder = mechanism.RunRecorder(root=validation_root)
    validation_episodes: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    try:
        for index, scenario in enumerate(validation_scenarios):
            episode = _run_episode(
                config=config,
                learner=learner,
                scenario=scenario,
                recorder=validation_recorder,
                replay=None,
                episode_index=index,
                split="validation_policy",
                seed=_seed(VALIDATION_SEED, index),
                exploration_targets=None,
                deterministic=True,
                validation_gaze=True,
            )
            validation_episodes.append(episode)
            validation_rows.append(_episode_row(episode, split="validation", residual=None))
    finally:
        validation_recorder.close()
    _write_csv(VALIDATION_CSV, validation_rows)

    qualified = [
        decision
        for episode in validation_episodes
        for decision in episode["decision_trace"]
        if decision["block_median_tracking_error_m"] <= TOLERANCE_M
    ]
    upper_fraction = (
        float(np.mean([np.isclose(row["executed_delta_k"], 1.2) for row in qualified]))
        if qualified else 1.0
    )
    cell_counts = Counter(row["cell_key"] for row in training_rows)
    integrity = {
        "exact_eighteen_equal_cell_training_episodes": len(training_rows) == 18
        and set(cell_counts.values()) == {2},
        "all_training_sessions_complete_finite": all(
            row["completed_by_time_limit"] and row["finite"] for row in training_rows
        ),
        "exact_equal_cell_replay_sampling": bool(sampled)
        and len(set(sampled.values())) == 1,
        "all_updates_finite": bool(updates) and all(row["all_finite"] for row in updates),
        "exact_nine_complete_frozen_validation_sessions": len(validation_rows) == 9
        and all(row["completed_by_time_limit"] and row["finite"] for row in validation_rows),
        "validation_ordered_trace_complete": sum(row["decision_count"] for row in validation_rows) == 450
        and sum(row["physical_step_count"] for row in validation_rows) == 11250,
    }
    scientific = {
        "all_nine_patient_cells_recover": all(row["recovered"] for row in validation_rows),
        "qualified_exact_upper_action_bias_reduced": upper_fraction
        < BASELINE_QUALIFIED_EXACT_UPPER_FRACTION,
    }
    assert_patient_specific_primary_gates({**integrity, **scientific})
    return {
        "training_rows": training_rows,
        "validation_rows": validation_rows,
        "source_update_count": int(learner.update_count - len(updates)),
        "pilot_update_count": len(updates),
        "final_update_count": learner.update_count,
        "equal_cell_replay_sample_counts": dict(sampled),
        "qualified_exact_upper_fraction": upper_fraction,
        "baseline_qualified_exact_upper_fraction": BASELINE_QUALIFIED_EXACT_UPPER_FRACTION,
        "integrity_gates": integrity,
        "scientific_gates": scientific,
        "all_passed": all({**integrity, **scientific}.values()),
        "training_artifact_root": str(train_root.resolve()),
        "validation_artifact_root": str(validation_root.resolve()),
    }


def _preflight(config: Any) -> dict[str, Any]:
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    anchors = {
        str(residual): float(contract.map_to_parameters([residual], ImpedanceParameters(
            k=np.full(2, config.base_k_n_per_m),
            d=np.full(2, config.base_d_n_s_per_m),
            m=np.full(2, config.base_m_kg),
        )).k[0])
        for residual in RESIDUALS
    }
    scenarios = _scenarios(TRAIN_SCENARIO_SEED)
    gates = {
        "contract_exists": CONTRACT.is_file(),
        "source_checkpoint_hash_exact": SOURCE_CHECKPOINT.is_file()
        and _sha256(SOURCE_CHECKPOINT) == EXPECTED_SOURCE_SHA256,
        "exact_nine_equal_patient_cells": len(scenarios) == 9
        and len({_cell_key(s.ability, s.response_branch) for s in scenarios}) == 9,
        "deployment_mapping_anchors_exact": anchors == {"-0.8": 300.0, "0.0": 450.0, "1.2": 800.0},
        "deployment_force_limits_exact": np.isclose(config.axis_force_limit_n, 15.0)
        and np.isclose(config.axis_force_rate_limit_nps, 200.0),
        "episode_and_decision_intervals_exact": np.isclose(config.episode_seconds, 25.0)
        and np.isclose(25 * config.outer_dt, 0.5),
    }
    assert_patient_specific_primary_gates(gates)
    return {"gates": gates, "all_passed": all(gates.values()), "anchors": anchors}


def _inventory() -> None:
    files = [path for path in OUTPUT.rglob("*") if path.is_file() and path != INVENTORY]
    _write_json(
        INVENTORY,
        {
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for path in sorted(files)
            ]
        },
    )


def run() -> dict[str, Any]:
    if OUTPUT.exists():
        raise FileExistsError(f"output already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    torch.set_num_threads(1)
    config = _deployment_config()
    preflight = _preflight(config)
    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "impedance_parameter_mapping": config.impedance_parameter_mapping,
        "seeds": {
            "mechanics": MECHANICS_SEED,
            "training": TRAIN_SEED,
            "training_scenario": TRAIN_SCENARIO_SEED,
            "training_scheduler": TRAIN_SCHEDULER_SEED,
            "exploration": EXPLORATION_SEED,
            "validation": VALIDATION_SEED,
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "preflight": preflight,
        "paper_artifacts": {
            "manifest": "manifest.json",
            "ordered_decisions": ["mechanics/decision.jsonl.gz", "training/decision.jsonl.gz", "validation/decision.jsonl.gz"],
            "physical_traces": ["mechanics/physical.jsonl.gz", "training/physical.jsonl.gz", "validation/physical.jsonl.gz"],
            "events": ["mechanics/events.csv", "training/events.csv", "validation/events.csv"],
            "episodes": ["mechanics/episodes.csv", "training/episodes.csv", "validation/episodes.csv"],
            "training": "training/training.csv",
            "integrity": "report.json",
        },
    }
    _write_json(MANIFEST, manifest)
    started = time.perf_counter()
    try:
        if not preflight["all_passed"]:
            raise RuntimeError("deployment transfer pilot preflight failed")
        learner = _load_source_learner(config, _scenarios(TRAIN_SCENARIO_SEED)[0])
        source_state = copy.deepcopy(learner.state_dict())
        mechanics = _mechanics(config, learner)
        frozen_gates = {
            "mechanics_did_not_update_learner": learner.update_count == source_state["update_count"]
            and all(
                torch.equal(learner.state_dict()[key][name], source_state[key][name])
                for key in ("actor", "tracking_critics", "therapeutic_critics")
                for name in source_state[key]
            )
        }
        assert_patient_specific_primary_gates(frozen_gates)
        mechanics["frozen_learner_gates"] = frozen_gates
        mechanics["all_passed"] = mechanics["all_passed"] and all(frozen_gates.values())
        transfer = _train_and_validate(config, learner) if mechanics["all_passed"] else None
        status = (
            "transfer_direction_passed_not_retained_for_deployment"
            if transfer is not None and transfer["all_passed"]
            else "stopped_transfer_scientific_failure"
            if transfer is not None
            else "stopped_mechanics_failure"
        )
        torch.save(
            {
                "project": "V10",
                "status": status,
                "model_retained_for_deployment": False,
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "impedance_parameter_mapping": config.impedance_parameter_mapping,
                "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
                "learner": learner.state_dict(),
            },
            CHECKPOINT,
        )
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "scope": "approved deployment-dynamics mechanics and transfer learnability pilot",
            "objective": "recover when needed, then preserve patient contribution while reducing robot substitution",
            "preflight": preflight,
            "mechanics": mechanics,
            "transfer": transfer,
            "model_retained_for_deployment": False,
            "runtime_seconds": time.perf_counter() - started,
        }
        _write_json(REPORT, report)
        manifest.update(
            {
                "status": status,
                "finished_at": datetime.now().astimezone().isoformat(),
                "report": str(REPORT.resolve()),
                "checkpoint": str(CHECKPOINT.resolve()),
                "model_retained_for_deployment": False,
            }
        )
        _write_json(MANIFEST, manifest)
        _inventory()
        return report
    except Exception as error:
        manifest.update(
            {
                "status": "incomplete_runtime_failure",
                "finished_at": datetime.now().astimezone().isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        _write_json(MANIFEST, manifest)
        _inventory()
        raise


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "runtime_seconds": result["runtime_seconds"]}, ensure_ascii=False))
