"""Validate the approved in-memory K0=30 mechanical candidate."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_task_first_discrete_closed_loop_pilot_v10 import (  # noqa: E402
    VALIDATION_SCHEDULER_SEED,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    PatientResponseBranch,
    action_conditioned_training_scenarios,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
CONTRACT = ROOT / "docs" / "V10_K30_MECHANICAL_TEST_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_K30_MECHANICAL_VALIDATION_R2.json"
K0 = 30.0
M0 = 0.16787856242045548
D0 = 2.0 * float(np.sqrt(K0 * M0))
MAX_RESIDUAL = 1.20
BASELINE_RESIDUAL = 0.0
BLOCK_SECONDS = 0.5
BLOCK_STEPS = 25
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050
SCHEDULER_SEED = 2026080881
SCENARIO_NAMESPACE = 2026080882
GAZE_TRIALS = set(range(48, 64))
MODES = ("MAX_RECOVERY", "MAX_THEN_BASELINE")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _config() -> V10EnvConfig:
    source = V10EnvConfig.from_yaml(CONFIG)
    if source.action_profile != "k_coupled_d_fixed_m_dk_m080_p120":
        raise RuntimeError("K30 test requires the current p120 action profile")
    return replace(source, base_k_n_per_m=K0, base_d_n_s_per_m=D0)


def _scenarios(config: V10EnvConfig) -> tuple[Any, ...]:
    return action_conditioned_training_scenarios(
        abilities=(0.20,),
        response_branches=(PatientResponseBranch.CHALLENGE_RESPONSIVE,),
        phases_rad=(0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
        periods_seconds=(8.0,),
        initial_tracking_error_m=config.trajectory.radius_m,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=SCENARIO_NAMESPACE,
    )


def _run_episode(
    config: V10EnvConfig,
    scenario: Any,
    mode: str,
) -> dict[str, Any]:
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=SCHEDULER_SEED,
        scenarios=(scenario,),
        allowed_gaze_trials=GAZE_TRIALS,
    )
    max_action = env.unwrapped.action_contract.residual_to_normalized(
        [MAX_RESIDUAL]
    ).astype(np.float32)
    baseline_action = env.unwrapped.action_contract.residual_to_normalized(
        [BASELINE_RESIDUAL]
    ).astype(np.float32)
    block_rows: list[dict[str, Any]] = []
    errors: list[float] = []
    forces: list[float] = []
    applied_k: list[float] = []
    applied_d: list[float] = []
    executed_residuals: list[float] = []
    all_finite = True
    force_limit_count = 0
    switched = False
    switch_block: int | None = None
    terminated = False
    truncated = False
    reset_info: dict[str, Any] = {}
    try:
        observation, reset_info = env.reset(seed=SCHEDULER_SEED)
        initial_tracking_error_m = float(
            reset_info["raw_observation"]["e_current_m"]
        )
        for block_index in range(round(config.episode_seconds / BLOCK_SECONDS)):
            residual = (
                BASELINE_RESIDUAL
                if mode == "MAX_THEN_BASELINE" and switched
                else MAX_RESIDUAL
            )
            action = baseline_action if residual == BASELINE_RESIDUAL else max_action
            block_errors: list[float] = []
            block_forces: list[float] = []
            block_k: list[float] = []
            block_d: list[float] = []
            block_executed_residuals: list[float] = []
            block_limits = 0
            for _ in range(BLOCK_STEPS):
                next_observation, reward, terminated, truncated, info = env.step(action)
                error = float(info["raw_observation"]["e_current_m"])
                force = float(np.linalg.norm(info["robot_command_force_n"]))
                k = float(np.mean(info["applied_k"]))
                d = float(np.mean(info["applied_d"]))
                executed_residual = float(np.asarray(info["policy_action"])[0])
                limit = int(bool(info["robot_force_limited"]))
                block_errors.append(error)
                block_forces.append(force)
                block_k.append(k)
                block_d.append(d)
                block_executed_residuals.append(executed_residual)
                block_limits += limit
                all_finite = all_finite and bool(
                    np.all(np.isfinite(observation))
                    and np.all(np.isfinite(next_observation))
                    and np.all(np.isfinite(action))
                    and np.isfinite(reward)
                    and np.isfinite(error)
                    and np.isfinite(force)
                    and np.isfinite(k)
                    and np.isfinite(d)
                    and np.isfinite(executed_residual)
                )
                observation = next_observation
                if terminated or truncated:
                    break
            if len(block_errors) != BLOCK_STEPS:
                break
            errors.extend(block_errors)
            forces.extend(block_forces)
            applied_k.extend(block_k)
            applied_d.extend(block_d)
            executed_residuals.extend(block_executed_residuals)
            median_error = float(np.median(block_errors))
            block_rows.append(
                {
                    "block_index": block_index,
                    "time_start_seconds": block_index * BLOCK_SECONDS,
                    "time_end_seconds": (block_index + 1) * BLOCK_SECONDS,
                    "requested_residual": residual,
                    "median_tracking_error_m": median_error,
                    "mean_tracking_error_m": float(np.mean(block_errors)),
                    "maximum_tracking_error_m": float(np.max(block_errors)),
                    "mean_robot_force_n": float(np.mean(block_forces)),
                    "mean_applied_k_n_per_m": float(np.mean(block_k)),
                    "mean_applied_d_n_s_per_m": float(np.mean(block_d)),
                    "mean_executed_residual": float(
                        np.mean(block_executed_residuals)
                    ),
                    "robot_force_limit_count": block_limits,
                    "physical_step_count": len(block_errors),
                }
            )
            force_limit_count += block_limits
            if mode == "MAX_THEN_BASELINE" and not switched and median_error <= TOLERANCE_M:
                switched = True
                switch_block = block_index + 1
            if terminated or truncated:
                break
    finally:
        env.close()

    values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(forces, dtype=np.float64)
    post = (
        [row for row in block_rows if row["block_index"] >= switch_block]
        if switch_block is not None
        else []
    )
    post_medians = [row["median_tracking_error_m"] for row in post]
    return {
        "mode": mode,
        "scenario_id": int(scenario.scenario_id),
        "ability": float(reset_info["episode_initial_ability"]),
        "response_branch": str(reset_info["training_response_branch"]),
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "trajectory_period_seconds": float(reset_info["trajectory_period_seconds"]),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(reset_info["training_gaze_source_sequence_index"]),
        "gaze_source_start_index": int(reset_info["training_gaze_source_start_index"]),
        "initial_tracking_error_m": initial_tracking_error_m,
        "physical_step_count": len(errors),
        "decision_block_count": len(block_rows),
        "mean_tracking_error_m": float(np.mean(values)) if len(values) else None,
        "median_tracking_error_m": float(np.median(values)) if len(values) else None,
        "maximum_tracking_error_m": float(np.max(values)) if len(values) else None,
        "time_above_20mm_seconds": float(np.sum(values > TOLERANCE_M) * config.outer_dt) if len(values) else None,
        "time_above_50mm_seconds": float(np.sum(values > RECOVERABLE_M) * config.outer_dt) if len(values) else None,
        "mean_robot_force_n": float(np.mean(force_values)) if len(force_values) else None,
        "maximum_robot_force_n": float(np.max(force_values)) if len(force_values) else None,
        "minimum_applied_k_n_per_m": float(np.min(applied_k)) if applied_k else None,
        "maximum_applied_k_n_per_m": float(np.max(applied_k)) if applied_k else None,
        "damping_ratio": float(config.base_d_n_s_per_m / (2.0 * np.sqrt(config.base_k_n_per_m * config.base_m_kg))),
        "switch_block": switch_block,
        "post_switch_block_count": len(post),
        "post_switch_median_of_block_medians_m": float(np.median(post_medians)) if post_medians else None,
        "post_switch_max_block_median_m": float(np.max(post_medians)) if post_medians else None,
        "recovered": bool(any(row["median_tracking_error_m"] <= TOLERANCE_M for row in block_rows)),
        "maintained_after_switch": bool(post and all(value <= TOLERANCE_M for value in post_medians)),
        "all_finite": all_finite,
        "robot_force_limit_count": force_limit_count,
        "ended_by_time_limit": bool(truncated and not terminated),
        "blocks": block_rows,
        "error_trace_m": errors,
        "robot_force_trace_n": forces,
        "applied_k_trace_n_per_m": applied_k,
        "applied_d_trace_n_s_per_m": applied_d,
        "executed_residual_trace": executed_residuals,
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    started = time.perf_counter()
    source = V10EnvConfig.from_yaml(CONFIG)
    config = _config()
    scenarios = _scenarios(config)
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        max_row = _run_episode(config, scenario, "MAX_RECOVERY")
        switch_row = _run_episode(config, scenario, "MAX_THEN_BASELINE")
        if (max_row["episode_seed"], max_row["gaze_source_sequence_index"], max_row["gaze_source_start_index"]) != (switch_row["episode_seed"], switch_row["gaze_source_sequence_index"], switch_row["gaze_source_start_index"]):
            raise RuntimeError("paired reset provenance mismatch")
        rows.extend([max_row, switch_row])
    max_rows = [row for row in rows if row["mode"] == "MAX_RECOVERY"]
    switch_rows = [row for row in rows if row["mode"] == "MAX_THEN_BASELINE"]
    gates = {
        "source_configuration_revision_current": CONFIGURATION_REVISION == "V10-R20260807-04",
        "source_observation_contract_current": OBSERVATION_CONTRACT_VERSION == "1.0-immediate-task-frame-observable",
        "source_action_contract_current": ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated",
        "temporary_baseline_k_is_30": np.isclose(config.base_k_n_per_m, 30.0, rtol=0, atol=1e-12),
        "temporary_damping_ratio_is_one": np.isclose(config.base_d_n_s_per_m / (2.0 * np.sqrt(config.base_k_n_per_m * config.base_m_kg)), 1.0, rtol=0, atol=1e-12),
        "temporary_max_k_is_66": all(np.isclose(row["maximum_applied_k_n_per_m"], 66.0, rtol=0, atol=1e-8) for row in rows),
        "initial_tracking_distance_is_80mm": all(np.isclose(row["initial_tracking_error_m"], config.trajectory.radius_m, rtol=0, atol=1e-9) for row in rows),
        "complete_25_second_sessions": all(row["physical_step_count"] == config.max_steps and row["decision_block_count"] == 50 and row["ended_by_time_limit"] for row in rows),
        "all_values_finite": all(row["all_finite"] for row in rows),
        "zero_robot_force_limits": all(row["robot_force_limit_count"] == 0 for row in rows),
        "paired_provenance_exact": all((max_rows[i]["episode_seed"], max_rows[i]["gaze_source_sequence_index"], max_rows[i]["gaze_source_start_index"]) == (switch_rows[i]["episode_seed"], switch_rows[i]["gaze_source_sequence_index"], switch_rows[i]["gaze_source_start_index"]) for i in range(len(scenarios))),
        "maximum_recovers_all_phases": all(row["recovered"] for row in max_rows),
        "switches_after_recovery_all_phases": all(row["switch_block"] is not None for row in switch_rows),
        "baseline_maintains_all_post_switch_blocks": all(row["maintained_after_switch"] for row in switch_rows),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "temporary K0=30 mechanical recovery and post-recovery baseline test",
        "network_updates": 0,
        "source_config": str(CONFIG.resolve()),
        "temporary_override": {"base_k_n_per_m": K0, "base_d_n_s_per_m": D0, "base_m_kg": config.base_m_kg, "maximum_residual": MAX_RESIDUAL, "maximum_k_n_per_m": 66.0, "baseline_residual": BASELINE_RESIDUAL},
        "test_contract": str(CONTRACT.resolve()),
        "gates": {key: bool(value) for key, value in gates.items()},
        "all_gates_passed": bool(all(gates.values())),
        "scenarios": [{"scenario_id": int(s.scenario_id), "phase_rad": float(s.initial_phase_rad), "ability": float(s.ability), "response_branch": str(s.response_branch), "trajectory_period_seconds": float(s.trajectory_period_seconds)} for s in scenarios],
        "conditions": {"MAX_RECOVERY": max_rows, "MAX_THEN_BASELINE": switch_rows},
        "source_hashes": {str(path.resolve()): _sha256(path) for path in (CONFIG, CONTRACT, Path(__file__), ROOT / "src" / "v10_env" / "config.py", ROOT / "src" / "v10_candidates" / "action_conditioned_training.py")},
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run()
    print(json.dumps({"all_gates_passed": report["all_gates_passed"], "gates": report["gates"], "summary": {mode: [{"scenario_id": row["scenario_id"], "switch_block": row["switch_block"], "recovered": row["recovered"], "maintained_after_switch": row["maintained_after_switch"], "median_mm": None if row["median_tracking_error_m"] is None else row["median_tracking_error_m"] * 1000.0, "post_switch_median_of_block_medians_mm": None if row["post_switch_median_of_block_medians_m"] is None else row["post_switch_median_of_block_medians_m"] * 1000.0, "mean_force_n": row["mean_robot_force_n"]} for row in report["conditions"][mode]] for mode in MODES}}, indent=2, ensure_ascii=True))
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
