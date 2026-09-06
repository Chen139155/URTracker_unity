"""Run the approved four-history K30--K60 simulation mechanics smoke."""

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

from validate_k30_mechanical_v10 import (  # noqa: E402
    BLOCK_STEPS,
    CONFIG,
    GAZE_TRIALS,
    MAX_RESIDUAL,
    SCHEDULER_SEED,
    TOLERANCE_M,
    _scenarios,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_env.config import V10EnvConfig  # noqa: E402


REPORT = ROOT / "reports" / "E0_K30_K60_NO_SAFETY_MECHANICS_SMOKE.json"
CONTRACT = ROOT / "docs" / "V10_K30_K60_NO_SAFETY_MECHANICS_SMOKE_CONTRACT.md"
HISTORICAL = ROOT / "reports" / "E1_K30_MECHANICAL_VALIDATION_R2.json"
CONFIGURATION_REVISION = "V10-R20260812-01"
PARAMETER_MAPPING = "simulation_piecewise_k6_k30_k60"
K0 = 30.0
K_MAX = 60.0
M0 = 0.16787856242045548
D0 = 4.488365792853191


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_config() -> V10EnvConfig:
    source = V10EnvConfig.from_yaml(CONFIG)
    return replace(
        source,
        base_k_n_per_m=K0,
        base_d_n_s_per_m=D0,
        base_m_kg=M0,
        impedance_parameter_mapping=PARAMETER_MAPPING,
        simulation_safety_layer_enabled=False,
    )


def run_episode(config: V10EnvConfig, scenario: Any) -> dict[str, Any]:
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=SCHEDULER_SEED,
        scenarios=(scenario,),
        allowed_gaze_trials=GAZE_TRIALS,
    )
    action = env.unwrapped.action_contract.residual_to_normalized(
        [MAX_RESIDUAL]
    ).astype(np.float32)
    block_rows: list[dict[str, Any]] = []
    all_errors: list[float] = []
    robot_forces: list[float] = []
    applied_k: list[float] = []
    safety_states: list[str] = []
    suppression_count = 0
    force_limit_count = 0
    finite = True
    reset_info: dict[str, Any] = {}
    terminated = False
    truncated = False
    try:
        observation, reset_info = env.reset(seed=SCHEDULER_SEED)
        initial_error = float(reset_info["raw_observation"]["e_current_m"])
        for block_index in range(round(config.episode_seconds / 0.5)):
            errors: list[float] = []
            k_values: list[float] = []
            for _ in range(BLOCK_STEPS):
                next_observation, reward, terminated, truncated, info = env.step(action)
                error = float(info["raw_observation"]["e_current_m"])
                k_value = float(np.mean(info["applied_k"]))
                robot_force = float(np.linalg.norm(info["robot_command_force_n"]))
                state = str(info["safety_state"])
                errors.append(error)
                k_values.append(k_value)
                all_errors.append(error)
                robot_forces.append(robot_force)
                applied_k.append(k_value)
                safety_states.append(state)
                force_limit_count += int(bool(info["robot_force_limited"]))
                suppression_count += int(bool(info["policy_command_suppressed"]))
                finite = finite and bool(
                    np.all(np.isfinite(observation))
                    and np.all(np.isfinite(next_observation))
                    and np.isfinite(reward)
                    and np.isfinite(error)
                    and np.isfinite(k_value)
                    and np.isfinite(robot_force)
                )
                observation = next_observation
                if terminated or truncated:
                    break
            if len(errors) != BLOCK_STEPS:
                break
            block_rows.append(
                {
                    "block_index": block_index,
                    "median_tracking_error_m": float(np.median(errors)),
                    "mean_tracking_error_m": float(np.mean(errors)),
                    "mean_applied_k_n_per_m": float(np.mean(k_values)),
                }
            )
            if terminated or truncated:
                break
    finally:
        env.close()

    return {
        "scenario_id": int(scenario.scenario_id),
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "initial_tracking_error_m": initial_error,
        "physical_step_count": len(all_errors),
        "decision_block_count": len(block_rows),
        "recovered": bool(
            any(row["median_tracking_error_m"] <= TOLERANCE_M for row in block_rows)
        ),
        "first_recovery_block": next(
            (
                row["block_index"]
                for row in block_rows
                if row["median_tracking_error_m"] <= TOLERANCE_M
            ),
            None,
        ),
        "mean_tracking_error_m": float(np.mean(all_errors)),
        "median_tracking_error_m": float(np.median(all_errors)),
        "maximum_tracking_error_m": float(np.max(all_errors)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "maximum_robot_force_n": float(np.max(robot_forces)),
        "minimum_applied_k_n_per_m": float(np.min(applied_k)),
        "maximum_applied_k_n_per_m": float(np.max(applied_k)),
        "force_limit_count": force_limit_count,
        "policy_suppression_count": suppression_count,
        "safety_states": sorted(set(safety_states)),
        "all_finite": finite,
        "ended_by_time_limit": bool(truncated and not terminated),
        "blocks": block_rows,
    }


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    started = time.perf_counter()
    config = candidate_config()
    scenarios = _scenarios(config)
    rows = [run_episode(config, scenario) for scenario in scenarios]
    historical = json.loads(HISTORICAL.read_text(encoding="utf-8"))
    historical_rows = {
        int(row["scenario_id"]): row
        for row in historical["conditions"]["MAX_RECOVERY"]
    }
    comparisons = []
    for row in rows:
        previous = historical_rows[row["scenario_id"]]
        comparisons.append(
            {
                "scenario_id": row["scenario_id"],
                "phase_rad": row["initial_phase_rad"],
                "k60_recovered": row["recovered"],
                "k66_recovered": bool(previous["recovered"]),
                "k60_first_recovery_block": row["first_recovery_block"],
                "k66_first_recovery_block": next(
                    (
                        block["block_index"]
                        for block in previous["blocks"]
                        if block["median_tracking_error_m"] <= TOLERANCE_M
                    ),
                    None,
                ),
                "k60_mean_robot_force_n": row["mean_robot_force_n"],
                "k66_mean_robot_force_n": previous["mean_robot_force_n"],
            }
        )

    gates = {
        "exact_four_historical_scenarios": len(rows) == 4,
        "all_start_at_80mm": all(
            np.isclose(row["initial_tracking_error_m"], 0.080) for row in rows
        ),
        "all_complete_25_seconds": all(
            row["physical_step_count"] == 1250
            and row["decision_block_count"] == 50
            and row["ended_by_time_limit"]
            for row in rows
        ),
        "all_finite": all(row["all_finite"] for row in rows),
        "all_recover": all(row["recovered"] for row in rows),
        "zero_force_limits": all(row["force_limit_count"] == 0 for row in rows),
        "no_policy_suppression": all(
            row["policy_suppression_count"] == 0 for row in rows
        ),
        "no_protective_states": all(
            set(row["safety_states"]).issubset({"normal", "clipped"})
            for row in rows
        ),
        "applied_k_within_k6_k60": all(
            row["minimum_applied_k_n_per_m"] >= 6.0 - 1e-12
            and row["maximum_applied_k_n_per_m"] <= 60.0 + 1e-12
            for row in rows
        ),
    }
    passed = all(gates.values())
    payload = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "artifact_role": "simulation mechanics falsification check",
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": time.perf_counter() - started,
        "network_updates": 0,
        "robot_run": False,
        "parameter_mapping": PARAMETER_MAPPING,
        "mapping_anchors_n_per_m": {"-0.8": 6.0, "0.0": 30.0, "+1.2": 60.0},
        "simulation_safety_layer_enabled": False,
        "ordinary_axis_force_limit_n": config.axis_force_limit_n,
        "force_observation_conversion_changed": False,
        "gates": gates,
        "all_gates_passed": passed,
        "scenarios": rows,
        "comparison_to_immutable_k66": comparisons,
        "source_hashes": {
            str(CONTRACT): sha256(CONTRACT),
            str(CONFIG): sha256(CONFIG),
            str(HISTORICAL): sha256(HISTORICAL),
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
            str(ROOT / "src" / "v10_bridge" / "action_contract.py"): sha256(
                ROOT / "src" / "v10_bridge" / "action_contract.py"
            ),
            str(ROOT / "src" / "v10_env" / "env.py"): sha256(
                ROOT / "src" / "v10_env" / "env.py"
            ),
        },
        "next_step": (
            "freeze K6/K30/K60 no-safety simulation mechanics before a separate training contract"
            if passed
            else "stop before training and select the smallest feasible endpoint between K60 and K66"
        ),
    }
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "passed": passed, "gates": gates}))


if __name__ == "__main__":
    main()
