"""Collect nine complete balanced-action sessions under the current contract."""

from __future__ import annotations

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

import collect_training_reference_cost_to_go_v10 as trace_tools  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
DATASET = ROOT / "reports" / "E1_DK120_NINE_CASE_CLOSED_LOOP_SMOKE.npz"
REPORT = ROOT / "reports" / "E1_DK120_NINE_CASE_CLOSED_LOOP_SMOKE.json"
SCHEDULE_SEED = 2026080731
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _balanced_schedule(
    grid: np.ndarray,
    *,
    episode_index: int,
    decision_count: int,
) -> np.ndarray:
    rng = np.random.default_rng(
        np.random.SeedSequence([SCHEDULE_SEED, episode_index])
    )
    full_blocks, remainder = divmod(decision_count, len(grid))
    blocks = [rng.permutation(grid) for _ in range(full_blocks)]
    extra_start = (episode_index * remainder) % len(grid)
    extras = np.asarray(
        [grid[(extra_start + offset) % len(grid)] for offset in range(remainder)],
        dtype=np.float64,
    )
    return np.concatenate([*blocks, extras])


def _macro_row(
    physical_rows: list[dict[str, Any]],
    *,
    macro_reward: float,
    components: np.ndarray,
    commanded_normalized: np.ndarray,
    commanded_residual: np.ndarray,
    end_info: dict[str, Any],
    dt_seconds: float,
) -> dict[str, Any]:
    errors = np.asarray(
        [row["tracking_error_m"] for row in physical_rows], dtype=np.float64
    )
    forces = np.asarray(
        [row["robot_force_n"] for row in physical_rows], dtype=np.float64
    )
    patient_support = np.asarray(
        [row["patient_active_task_support_n"] for row in physical_rows],
        dtype=np.float64,
    )
    return {
        "reward": float(macro_reward),
        "reward_components": components,
        "commanded_normalized": commanded_normalized,
        "commanded_residual": commanded_residual,
        "executed_residual": np.asarray(
            end_info["policy_action"], dtype=np.float64
        ),
        "tracking_cost_m_s": float(
            np.sum(np.maximum(errors - TOLERANCE_M, 0.0))
            * dt_seconds
        ),
        "time_above_20mm_seconds": float(
            np.sum(errors > TOLERANCE_M) * dt_seconds
        ),
        "time_above_50mm_seconds": float(
            np.sum(errors > RECOVERABLE_M) * dt_seconds
        ),
        "mean_tracking_error_m": float(np.mean(errors)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "robot_force_impulse_n_s": float(
            np.sum(forces) * dt_seconds
        ),
        "mean_robot_force_n": float(np.mean(forces)),
        "maximum_robot_force_n": float(np.max(forces)),
        "mean_patient_active_task_support_n": float(
            np.mean(patient_support)
        ),
        "gaze_event_onset": bool(
            any(row["gaze_deviation_event_onset"] for row in physical_rows)
        ),
        "gaze_event_recovery": bool(
            any(row["gaze_deviation_event_recovery"] for row in physical_rows)
        ),
        "robot_force_limit_count": int(
            sum(bool(row["robot_force_limited"]) for row in physical_rows)
        ),
    }


def _run_episode(
    config: V10EnvConfig,
    scenario: Any,
    *,
    episode_index: int,
    residual_grid: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    environment = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=(scenario,),
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    decision_count = decisions_per_episode(config)
    repeat_steps = decision_repeat_steps(config)
    schedule = _balanced_schedule(
        residual_grid,
        episode_index=episode_index,
        decision_count=decision_count,
    )
    physical_episode: list[dict[str, Any]] = []
    macro_rows: list[dict[str, Any]] = []
    observations: list[np.ndarray] = []
    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    try:
        observation, reset_info = environment.reset(
            seed=pilot.TRAIN_SCHEDULER_SEED
        )
        observations.append(np.asarray(observation, dtype=np.float64))
        terminated = False
        truncated = False
        for decision_index, residual in enumerate(schedule):
            residual_action = np.asarray([residual], dtype=np.float64)
            normalized_action = (
                environment.unwrapped.action_contract.residual_to_normalized(
                    residual_action
                ).astype(np.float32)
            )
            discount = 1.0
            macro_reward = 0.0
            components = np.zeros(3, dtype=np.float64)
            decision_physical: list[dict[str, Any]] = []
            for _ in range(repeat_steps):
                observation, reward, terminated, truncated, info = (
                    environment.step(normalized_action)
                )
                row = trace_tools._trace_row(
                    info,
                    normalized_action,
                    residual_action,
                    decision_index,
                    config.outer_dt,
                )
                physical_episode.append(row)
                decision_physical.append(row)
                macro_reward += discount * float(reward)
                components += discount * np.asarray(
                    [
                        info["r_tracking"],
                        info["r_robot_contribution"],
                        info["r_action_smoothness"],
                    ],
                    dtype=np.float64,
                )
                discount *= config.reward_discount_gamma
                if terminated or truncated:
                    break
            macro_rows.append(
                _macro_row(
                    decision_physical,
                    macro_reward=macro_reward,
                    components=components,
                    commanded_normalized=np.asarray(
                        normalized_action, dtype=np.float64
                    ),
                    commanded_residual=residual_action,
                    end_info=info,
                    dt_seconds=config.outer_dt,
                )
            )
            observations.append(np.asarray(observation, dtype=np.float64))
            terminated_values.append(bool(terminated))
            truncated_values.append(bool(truncated))
            if terminated or truncated:
                break
    finally:
        environment.close()

    arrays = {
        "observations": np.stack(observations),
        "commanded_normalized_actions": np.stack(
            [row["commanded_normalized"] for row in macro_rows]
        ),
        "commanded_residual_actions": np.stack(
            [row["commanded_residual"] for row in macro_rows]
        ),
        "executed_residual_actions": np.stack(
            [row["executed_residual"] for row in macro_rows]
        ),
        "rewards": np.asarray(
            [row["reward"] for row in macro_rows], dtype=np.float64
        ),
        "reward_components": np.stack(
            [row["reward_components"] for row in macro_rows]
        ),
        "tracking_costs_m_s": np.asarray(
            [row["tracking_cost_m_s"] for row in macro_rows],
            dtype=np.float64,
        ),
        "time_above_20mm_seconds": np.asarray(
            [row["time_above_20mm_seconds"] for row in macro_rows],
            dtype=np.float64,
        ),
        "time_above_50mm_seconds": np.asarray(
            [row["time_above_50mm_seconds"] for row in macro_rows],
            dtype=np.float64,
        ),
        "mean_tracking_error_m": np.asarray(
            [row["mean_tracking_error_m"] for row in macro_rows],
            dtype=np.float64,
        ),
        "maximum_tracking_error_m": np.asarray(
            [row["maximum_tracking_error_m"] for row in macro_rows],
            dtype=np.float64,
        ),
        "robot_force_impulse_n_s": np.asarray(
            [row["robot_force_impulse_n_s"] for row in macro_rows],
            dtype=np.float64,
        ),
        "mean_robot_force_n": np.asarray(
            [row["mean_robot_force_n"] for row in macro_rows],
            dtype=np.float64,
        ),
        "maximum_robot_force_n": np.asarray(
            [row["maximum_robot_force_n"] for row in macro_rows],
            dtype=np.float64,
        ),
        "mean_patient_active_task_support_n": np.asarray(
            [row["mean_patient_active_task_support_n"] for row in macro_rows],
            dtype=np.float64,
        ),
        "gaze_event_onset": np.asarray(
            [row["gaze_event_onset"] for row in macro_rows], dtype=bool
        ),
        "gaze_event_recovery": np.asarray(
            [row["gaze_event_recovery"] for row in macro_rows], dtype=bool
        ),
        "robot_force_limit_counts": np.asarray(
            [row["robot_force_limit_count"] for row in macro_rows],
            dtype=np.int64,
        ),
        "terminated": np.asarray(terminated_values, dtype=bool),
        "truncated": np.asarray(truncated_values, dtype=bool),
    }
    arrays.update(trace_tools._stack_trace([physical_episode]))
    arrays = {
        name: values[0] if name.startswith("physical_") else values
        for name, values in arrays.items()
    }
    errors = arrays["physical_tracking_error_m"]
    event_count = int(np.sum(arrays["physical_gaze_deviation_event_onset"]))
    summary = {
        "episode_index": episode_index,
        "scenario_id": int(reset_info["training_scenario_id"]),
        "scenario_group_id": int(
            reset_info["training_scenario_group_id"]
        ),
        "ability": float(reset_info["episode_initial_ability"]),
        "response_branch": str(reset_info["training_response_branch"]),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "decision_count": len(macro_rows),
        "physical_step_count": len(physical_episode),
        "mean_tracking_error_m": float(np.mean(errors)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "time_above_20mm_seconds": float(
            np.sum(arrays["time_above_20mm_seconds"])
        ),
        "time_above_50mm_seconds": float(
            np.sum(arrays["time_above_50mm_seconds"])
        ),
        "robot_force_impulse_n_s": float(
            np.sum(arrays["robot_force_impulse_n_s"])
        ),
        "gaze_event_count": event_count,
        "gaze_recovery_count": int(
            np.sum(arrays["physical_gaze_deviation_event_recovery"])
        ),
        "patient_response_triggered": bool(
            info.get("candidate_response_triggered", False)
        ),
        "robot_force_limit_count": int(
            np.sum(arrays["robot_force_limit_counts"])
        ),
        "all_finite": all(
            np.all(np.isfinite(value))
            for value in arrays.values()
            if value.dtype.kind not in "USOb"
        ),
        "ended_by_time_limit": bool(
            truncated_values[-1] and not any(terminated_values)
        ),
    }
    return arrays, summary


def _action_summary(
    residuals: np.ndarray,
    tracking_costs: np.ndarray,
    robot_impulses: np.ndarray,
    abilities: np.ndarray,
    grid: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for residual in grid:
        selected = np.isclose(residuals, residual, rtol=0.0, atol=1e-12)
        rows.append(
            {
                "residual": float(residual),
                "decision_count": int(np.sum(selected)),
                "mean_tracking_cost_m_s": float(
                    np.mean(tracking_costs[selected])
                ),
                "mean_robot_impulse_n_s": float(
                    np.mean(robot_impulses[selected])
                ),
                "tracking_cost_by_ability": {
                    f"{ability:.2f}": float(
                        np.mean(
                            tracking_costs[
                                selected
                                & np.isclose(
                                    abilities[:, None], ability
                                )
                            ]
                        )
                    )
                    for ability in (0.20, 0.50, 0.80)
                },
            }
        )
    return rows


def run() -> dict[str, Any]:
    for path in (DATASET, REPORT):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    scenarios = pilot._training_scenarios()[:9]
    config_grid = ActionContract(config.action_profile).calibration_residual_grid
    residual_grid = np.asarray(config_grid, dtype=np.float64)
    episode_arrays = []
    summaries = []
    for episode_index, scenario in enumerate(scenarios):
        arrays, summary = _run_episode(
            config,
            scenario,
            episode_index=episode_index,
            residual_grid=residual_grid,
        )
        episode_arrays.append(arrays)
        summaries.append(summary)

    payload = {
        name: np.stack([arrays[name] for arrays in episode_arrays])
        for name in episode_arrays[0]
    }
    payload.update(
        {
            "scenario_ids": np.asarray(
                [row["scenario_id"] for row in summaries], dtype=np.int64
            ),
            "scenario_group_ids": np.asarray(
                [row["scenario_group_id"] for row in summaries],
                dtype=np.int64,
            ),
            "abilities": np.asarray(
                [row["ability"] for row in summaries], dtype=np.float64
            ),
            "response_branches": np.asarray(
                [row["response_branch"] for row in summaries]
            ),
            "residual_grid": residual_grid,
        }
    )
    np.savez_compressed(DATASET, **payload)

    residuals = payload["commanded_residual_actions"][..., 0]
    tracking_costs = payload["tracking_costs_m_s"]
    robot_impulses = payload["robot_force_impulse_n_s"]
    counts = np.asarray(
        [
            np.sum(np.isclose(residuals, value, rtol=0.0, atol=1e-12))
            for value in residual_grid
        ],
        dtype=np.int64,
    )
    per_episode_counts = np.asarray(
        [
            [
                np.sum(
                    np.isclose(row, value, rtol=0.0, atol=1e-12)
                )
                for value in residual_grid
            ]
            for row in residuals
        ],
        dtype=np.int64,
    )
    all_numeric_finite = all(
        np.all(np.isfinite(value))
        for value in payload.values()
        if value.dtype.kind not in "USOb"
    )
    gates = {
        "current_configuration_and_contract_exact": (
            CONFIGURATION_REVISION == "V10-R20260807-03"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated"
            and config.action_profile
            == "k_coupled_d_fixed_m_dk_m080_p120"
        ),
        "exact_nine_patient_cases": (
            payload["scenario_ids"].tolist() == list(range(9))
            and set(payload["abilities"].tolist()) == {0.2, 0.5, 0.8}
            and len(set(payload["response_branches"].tolist())) == 3
        ),
        "all_sessions_complete": all(
            row["decision_count"] == decisions_per_episode(config)
            and row["physical_step_count"] == config.max_steps
            and row["ended_by_time_limit"]
            for row in summaries
        ),
        "all_values_finite": all_numeric_finite
        and all(row["all_finite"] for row in summaries),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in summaries
        ),
        "all_eight_actions_in_every_episode": bool(
            np.all(per_episode_counts >= 6)
        ),
        "aggregate_action_counts_balanced": int(np.max(counts) - np.min(counts))
        <= 1,
        "decision_end_actions_reach_commands": bool(
            np.allclose(
                payload["commanded_residual_actions"],
                payload["executed_residual_actions"],
                rtol=0.0,
                atol=5e-8,
            )
        ),
        "physical_gaze_trace_consistent": bool(
            trace_tools._gaze_trace_is_consistent(payload)
        ),
        "action_changes_applied_stiffness": bool(
            np.ptp(payload["physical_applied_k"]) > 100.0
        ),
        "tracking_and_robot_outcomes_vary": bool(
            np.all(np.ptp(payload["mean_tracking_error_m"], axis=1) > 0.0)
            and np.all(np.ptp(robot_impulses, axis=1) > 0.0)
        ),
        "zero_network_updates": True,
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "nine complete current-contract balanced-action smoke sessions",
        "network_updates": 0,
        "dataset": str(DATASET.resolve()),
        "dataset_sha256": _sha256(DATASET),
        "residual_grid": list(config_grid),
        "action_counts": {
            str(float(value)): int(count)
            for value, count in zip(residual_grid, counts, strict=True)
        },
        "action_summary": _action_summary(
            residuals,
            tracking_costs,
            robot_impulses,
            payload["abilities"],
            residual_grid,
        ),
        "episodes": summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "formal_collection_authorized": bool(all(gates.values())),
        "interpretation_boundary": (
            "This smoke establishes current-contract complete-session schema, "
            "coverage, provenance and mechanical action consequences. Its "
            "within-episode action summaries are diagnostic and are not "
            "patient-specific optimal-action labels."
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONFIG,
                Path(__file__),
                ROOT / "src" / "v10_bridge" / "action_contract.py",
                ROOT
                / "src"
                / "v10_candidates"
                / "action_conditioned_training.py",
                ROOT / "scripts" / "collect_training_reference_cost_to_go_v10.py",
                ROOT / "assets" / "gaze_error_sequences_25hz.npz",
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "dataset": str(DATASET),
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name for name, value in report["gates"].items() if not value
                ],
                "action_counts": report["action_counts"],
                "episodes": [
                    {
                        "scenario_id": row["scenario_id"],
                        "mean_tracking_error_mm": 1_000.0
                        * row["mean_tracking_error_m"],
                        "time_above_50mm_seconds": row[
                            "time_above_50mm_seconds"
                        ],
                        "gaze_event_count": row["gaze_event_count"],
                    }
                    for row in report["episodes"]
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
