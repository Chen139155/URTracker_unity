"""Validate K=60 with the approved delta-K upper bound of +1.20."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
import validate_k40_fixed_standard_v10 as shared  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
REQUESTED_RESIDUAL = 1.20
OUTPUTS = {
    "low": ROOT / "reports" / "E1_K60_DK120_LOW_ABILITY_FIXED_STANDARD_VALIDATION.json",
    "middle_high": ROOT / "reports" / "E1_K60_DK120_MIDDLE_HIGH_FIXED_STANDARD_VALIDATION.json",
}


def _run_scenario(config: V10EnvConfig, scenario: Any) -> dict[str, Any]:
    environment = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=(scenario,),
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    action = environment.unwrapped.action_contract.residual_to_normalized(
        [REQUESTED_RESIDUAL]
    ).astype(np.float32)
    errors: list[float] = []
    robot_forces: list[float] = []
    applied_k: list[float] = []
    applied_d: list[float] = []
    all_finite = True
    terminated = False
    truncated = False
    try:
        observation, reset_info = environment.reset(
            seed=pilot.TRAIN_SCHEDULER_SEED
        )
        while not (terminated or truncated):
            next_observation, reward, terminated, truncated, info = (
                environment.step(action)
            )
            error = float(info["raw_observation"]["e_current_m"])
            force = float(np.linalg.norm(info["robot_command_force_n"]))
            errors.append(error)
            robot_forces.append(force)
            applied_k.append(float(np.mean(info["applied_k"])))
            applied_d.append(float(np.mean(info["applied_d"])))
            all_finite = all_finite and bool(
                np.all(np.isfinite(observation))
                and np.all(np.isfinite(action))
                and np.isfinite(reward)
                and np.all(np.isfinite(next_observation))
                and np.isfinite(error)
                and np.isfinite(force)
            )
            observation = next_observation
    finally:
        environment.close()

    values = np.asarray(errors, dtype=np.float64)
    mean_error = float(np.mean(values))
    time_above_50 = float(
        np.sum(values > shared.RECOVERABLE_M) * config.outer_dt
    )
    return {
        "scenario_id": int(scenario.scenario_id),
        "ability": float(reset_info["episode_initial_ability"]),
        "response_branch": str(reset_info["training_response_branch"]),
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "trajectory_period_seconds": float(
            reset_info["trajectory_period_seconds"]
        ),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "requested_residual": REQUESTED_RESIDUAL,
        "normalized_action": float(action[0]),
        "physical_step_count": len(errors),
        "mean_tracking_error_m": mean_error,
        "rms_tracking_error_m": float(np.sqrt(np.mean(values**2))),
        "maximum_tracking_error_m": float(np.max(values)),
        "time_above_20mm_seconds": float(
            np.sum(values > shared.TOLERANCE_M) * config.outer_dt
        ),
        "time_above_50mm_seconds": time_above_50,
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "maximum_robot_force_n": float(np.max(robot_forces)),
        "minimum_applied_k_n_per_m": float(np.min(applied_k)),
        "maximum_applied_k_n_per_m": float(np.max(applied_k)),
        "maximum_applied_d_n_s_per_m": float(np.max(applied_d)),
        "all_finite": all_finite,
        "ended_by_time_limit": bool(truncated and not terminated),
        "qualified": bool(
            mean_error <= shared.TOLERANCE_M + 1e-12
            and time_above_50 <= 1e-12
        ),
    }


def run(cohort: str) -> dict[str, Any]:
    output = OUTPUTS[cohort]
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    all_scenarios = {row.scenario_id: row for row in pilot._training_scenarios()}
    rows = [
        _run_scenario(config, all_scenarios[index])
        for index in shared.SCENARIO_IDS[cohort]
    ]
    gates = {
        "configuration_revision_is_dk120_revision": (
            CONFIGURATION_REVISION == "V10-R20260807-03"
        ),
        "action_contract_is_upper_range_calibrated": (
            ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated"
            and config.action_profile
            == "k_coupled_d_fixed_m_dk_m080_p120"
        ),
        "baseline_k_is_60_n_per_m": bool(
            np.isclose(config.base_k_n_per_m, 60.0, rtol=0.0, atol=1e-12)
        ),
        "baseline_damping_ratio_is_one": bool(
            np.isclose(
                config.base_d_n_s_per_m
                / (2.0 * np.sqrt(config.base_k_n_per_m * config.base_m_kg)),
                1.0,
                rtol=0.0,
                atol=1e-12,
            )
        ),
        "maximum_k_is_132_n_per_m": all(
            np.isclose(
                row["maximum_applied_k_n_per_m"],
                132.0,
                rtol=0.0,
                atol=1e-9,
            )
            for row in rows
        ),
        "exact_requested_scenarios": tuple(
            row["scenario_id"] for row in rows
        ) == shared.SCENARIO_IDS[cohort],
        "fixed_upper_action_requested": all(
            row["requested_residual"] == REQUESTED_RESIDUAL
            and np.isclose(row["normalized_action"], 1.0)
            for row in rows
        ),
        "complete_25_second_episodes": all(
            row["physical_step_count"] == config.max_steps
            and row["ended_by_time_limit"]
            for row in rows
        ),
        "all_values_finite": all(row["all_finite"] for row in rows),
        "every_mean_tracking_error_at_or_below_20mm": all(
            row["mean_tracking_error_m"] <= shared.TOLERANCE_M + 1e-12
            for row in rows
        ),
        "every_time_above_50mm_is_zero": all(
            row["time_above_50mm_seconds"] <= 1e-12 for row in rows
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": f"K=60 fixed +1.20 {cohort} fixed-standard validation",
        "cohort": cohort,
        "network_updates": 0,
        "qualification_rule": {
            "mean_tracking_error_at_or_below_m": shared.TOLERANCE_M,
            "time_above_recoverable_boundary_seconds": 0.0,
            "recoverable_boundary_m": shared.RECOVERABLE_M,
        },
        "calibration": {
            "base_k_n_per_m": config.base_k_n_per_m,
            "base_d_n_s_per_m": config.base_d_n_s_per_m,
            "base_m_kg": config.base_m_kg,
            "maximum_delta_k": REQUESTED_RESIDUAL,
            "maximum_k_n_per_m": 2.2 * config.base_k_n_per_m,
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "scenarios": rows,
        "source_hashes": {
            str(path.resolve()): shared._sha256(path)
            for path in (
                CONFIG,
                Path(__file__),
                ROOT / "src" / "v10_bridge" / "action_contract.py",
                ROOT / "src" / "v10_env" / "config.py",
            )
        },
    }
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cohort", choices=tuple(shared.SCENARIO_IDS), required=True
    )
    args = parser.parse_args()
    report = run(args.cohort)
    print(
        json.dumps(
            {
                "cohort": report["cohort"],
                "all_gates_passed": report["all_gates_passed"],
                "scenarios": [
                    {
                        "scenario_id": row["scenario_id"],
                        "mean_tracking_error_mm": 1_000.0
                        * row["mean_tracking_error_m"],
                        "maximum_tracking_error_mm": 1_000.0
                        * row["maximum_tracking_error_m"],
                        "time_above_50mm_seconds": row[
                            "time_above_50mm_seconds"
                        ],
                        "qualified": row["qualified"],
                    }
                    for row in report["scenarios"]
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
