"""Diagnose held-out Actor tracking costs at the 20 ms physical clock."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_balanced_two_epoch_policy_history_v10 as corrected_audit  # noqa: E402
import diagnose_balanced_two_epoch_heldout_actor_v10 as actor_diagnostic  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONTRACT = ROOT / "docs" / "V10_HELDOUT_ACTOR_TRACKING_COST_DIAGNOSTIC_CONTRACT.md"
PRIOR_REPORT = (
    ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_HELDOUT_ACTOR_DIAGNOSTIC.json"
)
REPORT = ROOT / "reports" / "E1_HELDOUT_ACTOR_TRACKING_COST_DIAGNOSTIC.json"
CONFIG = ROOT / "configs" / "v10_default.yaml"
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050


SelectorFactory = Callable[[Any], Callable[[np.ndarray, dict[str, Any]], np.ndarray]]


def _prior_integrity(prior: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for raw_path, expected in prior["source_hashes"].items():
        path = Path(raw_path)
        actual = corrected_audit._sha256(path) if path.exists() else None
        rows.append(
            {
                "path": str(path),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "exact": actual == expected,
            }
        )
    return {
        "source_rows": rows,
        "all_source_hashes_exact": all(row["exact"] for row in rows),
        "prior_report_sha256": corrected_audit._sha256(PRIOR_REPORT),
        "prior_recovery_exact": bool(prior["recovery_exact"]),
    }


def _provenance(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        row[name]
        for name in (
            "scenario_id",
            "scenario_group_id",
            "schedule_epoch",
            "declared_scenario_seed",
            "episode_seed",
            "gaze_source_sequence_index",
            "gaze_source_start_index",
            "ability",
            "response_branch",
            "initial_phase_rad",
            "trajectory_period_seconds",
        )
    )


def _run_controller(
    config: V10EnvConfig,
    *,
    name: str,
    selector_factory: SelectorFactory,
) -> dict[str, Any]:
    scenarios = pilot._validation_scenarios()
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=pilot.EVALUATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.VALIDATION_GAZE_TRIALS,
    )
    selector = selector_factory(env)
    repeat_steps = decision_repeat_steps(config)
    rows = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=pilot.EVALUATION_SEED if episode_index == 0 else None
            )
            if hasattr(selector, "reset"):
                selector.reset()  # type: ignore[attr-defined]
            macro_rewards = []
            macro_endpoint_errors = []
            macro_endpoint_robot_forces = []
            macro_executed_residuals = []
            physical_errors = []
            physical_robot_forces = []
            physical_residuals = []
            commanded_actions = []
            numerical_failure_count = 0
            robot_force_limit_count = 0
            terminated = False
            truncated = False
            info = reset_info
            for _ in range(decisions_per_episode(config)):
                action = np.asarray(selector(observation, info), dtype=np.float32)
                commanded_actions.append(float(action[0]))
                macro_reward = 0.0
                micro_discount = 1.0
                for _ in range(repeat_steps):
                    observation, reward, terminated, truncated, info = env.step(action)
                    macro_reward += micro_discount * float(reward)
                    micro_discount *= config.reward_discount_gamma
                    error = float(info["raw_observation"]["e_current_m"])
                    robot_force = float(
                        np.linalg.norm(info["robot_command_force_n"])
                    )
                    residual = float(np.asarray(info["policy_action"])[0])
                    physical_errors.append(error)
                    physical_robot_forces.append(robot_force)
                    physical_residuals.append(residual)
                    numerical_failure_count += int(bool(terminated))
                    robot_force_limit_count += int(bool(info["robot_force_limited"]))
                    if terminated or truncated:
                        break
                macro_rewards.append(macro_reward)
                macro_endpoint_errors.append(physical_errors[-1])
                macro_endpoint_robot_forces.append(physical_robot_forces[-1])
                macro_executed_residuals.append(physical_residuals[-1])
                if terminated or truncated:
                    break

            errors = np.asarray(physical_errors, dtype=np.float64)
            robot_forces = np.asarray(physical_robot_forces, dtype=np.float64)
            residuals = np.asarray(physical_residuals, dtype=np.float64)
            commands = np.asarray(commanded_actions, dtype=np.float64)
            above_tolerance = errors > TOLERANCE_M
            above_recoverable = errors > RECOVERABLE_M
            row = {
                "controller": name,
                "episode_index": episode_index,
                "scenario_id": int(reset_info["training_scenario_id"]),
                "scenario_group_id": int(
                    reset_info["training_scenario_group_id"]
                ),
                "schedule_epoch": int(reset_info["training_schedule_epoch"]),
                "declared_scenario_seed": int(
                    reset_info["training_declared_scenario_seed"]
                ),
                "episode_seed": int(reset_info["training_episode_seed"]),
                "gaze_source_sequence_index": int(
                    reset_info["training_gaze_source_sequence_index"]
                ),
                "gaze_source_start_index": int(
                    reset_info["training_gaze_source_start_index"]
                ),
                "ability": float(reset_info["episode_initial_ability"]),
                "response_branch": str(reset_info["training_response_branch"]),
                "initial_phase_rad": float(reset_info["initial_phase_rad"]),
                "trajectory_period_seconds": float(
                    reset_info["trajectory_period_seconds"]
                ),
                "decision_count": len(commands),
                "physical_step_count": len(errors),
                "episode_return": float(np.sum(macro_rewards, dtype=np.float64)),
                "macro_endpoint_mean_tracking_error_m": float(
                    np.mean(macro_endpoint_errors)
                ),
                "macro_endpoint_mean_robot_force_n": float(
                    np.mean(macro_endpoint_robot_forces)
                ),
                "macro_endpoint_mean_executed_residual": float(
                    np.mean(macro_executed_residuals)
                ),
                "physical_mean_tracking_error_m": float(np.mean(errors)),
                "physical_rms_tracking_error_m": float(
                    np.sqrt(np.mean(errors**2))
                ),
                "physical_maximum_tracking_error_m": float(np.max(errors)),
                "time_above_20mm_seconds": float(
                    np.sum(above_tolerance) * config.outer_dt
                ),
                "time_above_50mm_seconds": float(
                    np.sum(above_recoverable) * config.outer_dt
                ),
                "integrated_excess_above_20mm_m_s": float(
                    np.sum(np.maximum(errors - TOLERANCE_M, 0.0))
                    * config.outer_dt
                ),
                "integrated_excess_above_50mm_m_s": float(
                    np.sum(np.maximum(errors - RECOVERABLE_M, 0.0))
                    * config.outer_dt
                ),
                "physical_mean_robot_force_n": float(np.mean(robot_forces)),
                "robot_force_impulse_n_s": float(
                    np.sum(robot_forces) * config.outer_dt
                ),
                "physical_mean_executed_residual": float(np.mean(residuals)),
                "commanded_action_total_variation": float(
                    np.sum(np.abs(np.diff(commands)))
                ),
                "numerical_failure_count": numerical_failure_count,
                "robot_force_limit_count": robot_force_limit_count,
                "completed_by_time_limit": bool(
                    truncated and not terminated and len(errors) == config.max_steps
                ),
                "all_finite": bool(
                    np.all(np.isfinite(errors))
                    and np.all(np.isfinite(robot_forces))
                    and np.all(np.isfinite(residuals))
                    and np.all(np.isfinite(macro_rewards))
                ),
                "response_triggered": bool(info["candidate_response_triggered"]),
                "response_time_seconds": info["candidate_response_time_seconds"],
            }
            rows.append(row)
    finally:
        env.close()
    return {"name": name, "episodes": rows}


def _fixed_factory(env: Any):
    action = env.unwrapped.action_contract.residual_to_normalized([1.0]).astype(
        np.float32
    )
    return lambda _observation, _info: action.copy()


def _macro_reproduction(
    actual: list[dict[str, Any]], expected: list[dict[str, Any]]
) -> dict[str, Any]:
    expected_by_scenario = {int(row["scenario_id"]): row for row in expected}
    fields = {
        "episode_return": "episode_return",
        "macro_endpoint_mean_tracking_error_m": "mean_tracking_error_m",
        "macro_endpoint_mean_robot_force_n": "mean_robot_force_n",
        "macro_endpoint_mean_executed_residual": "mean_executed_residual",
    }
    maximum_differences = {name: 0.0 for name in fields}
    exact = True
    for row in actual:
        reference = expected_by_scenario[int(row["scenario_id"])]
        for actual_name, expected_name in fields.items():
            difference = abs(float(row[actual_name]) - float(reference[expected_name]))
            maximum_differences[actual_name] = max(
                maximum_differences[actual_name], difference
            )
            exact &= float(row[actual_name]) == float(reference[expected_name])
    return {
        "episode_count": len(actual),
        "all_macro_fields_bitwise_exact": exact,
        "maximum_absolute_differences": maximum_differences,
    }


def _paired_rows(
    actor_rows: list[dict[str, Any]], fixed_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    fixed_by_scenario = {int(row["scenario_id"]): row for row in fixed_rows}
    difference_fields = (
        "episode_return",
        "physical_mean_tracking_error_m",
        "physical_rms_tracking_error_m",
        "physical_maximum_tracking_error_m",
        "time_above_20mm_seconds",
        "time_above_50mm_seconds",
        "integrated_excess_above_20mm_m_s",
        "integrated_excess_above_50mm_m_s",
        "physical_mean_robot_force_n",
        "robot_force_impulse_n_s",
        "physical_mean_executed_residual",
        "commanded_action_total_variation",
    )
    rows = []
    for actor in actor_rows:
        fixed = fixed_by_scenario[int(actor["scenario_id"])]
        row = {
            "scenario_id": int(actor["scenario_id"]),
            "ability": float(actor["ability"]),
            "response_branch": str(actor["response_branch"]),
            "provenance_exact": _provenance(actor) == _provenance(fixed),
            "actor": {name: actor[name] for name in difference_fields},
            "fixed_plus_one": {name: fixed[name] for name in difference_fields},
            "actor_minus_fixed": {
                name: float(actor[name]) - float(fixed[name])
                for name in difference_fields
            },
        }
        rows.append(row)
    return rows


def _summarize_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = tuple(rows[0]["actor_minus_fixed"])

    def aggregate(selected: list[dict[str, Any]]) -> dict[str, float]:
        return {
            name: float(
                np.mean([row["actor_minus_fixed"][name] for row in selected])
            )
            for name in fields
        }

    patient_rows = []
    for ability in pilot.ABILITIES:
        for branch in pilot.BRANCHES:
            selected = [
                row
                for row in rows
                if np.isclose(row["ability"], ability)
                and row["response_branch"] == branch
            ]
            patient_rows.append(
                {
                    "patient_type": f"ability_{ability:.2f}__{branch}",
                    "pair_count": len(selected),
                    "mean_actor_minus_fixed": aggregate(selected),
                }
            )
    return {
        "pair_count": len(rows),
        "all_provenance_exact": all(row["provenance_exact"] for row in rows),
        "overall_mean_actor_minus_fixed": aggregate(rows),
        "patient_type_rows": patient_rows,
        "actor_greater_tracking_cost_counts": {
            name: int(
                sum(row["actor_minus_fixed"][name] > 0.0 for row in rows)
            )
            for name in (
                "physical_mean_tracking_error_m",
                "physical_rms_tracking_error_m",
                "physical_maximum_tracking_error_m",
                "time_above_20mm_seconds",
                "time_above_50mm_seconds",
                "integrated_excess_above_20mm_m_s",
                "integrated_excess_above_50mm_m_s",
            )
        },
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"tracking-cost report already exists: {REPORT}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    prior = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
    prior_integrity = _prior_integrity(prior)
    if not (
        prior_integrity["all_source_hashes_exact"]
        and prior_integrity["prior_recovery_exact"]
    ):
        raise RuntimeError("prior Actor diagnostic integrity failed")

    historical = json.loads(
        corrected_audit.HISTORICAL_REPORT.read_text(encoding="utf-8")
    )
    epoch1_arrays = dict(np.load(corrected_audit.EPOCH1_DATASET, allow_pickle=False))
    learner, recovery = corrected_audit._recover(config, epoch1_arrays, historical)
    recovery_exact = bool(
        not recovery["recovery_stopped_after_phase0"]
        and recovery["epoch1_action_replay"]["all_actions_bitwise_exact"]
        and recovery["historical_reproduction"]["all_scalars_exact"]
        and recovery["historical_reproduction"]["all_sampling_exact"]
        and recovery["recovered_learner_state_sha256"]
        == prior["recovered_learner_state_sha256"]
    )
    if not recovery_exact:
        raise RuntimeError("learner recovery did not match prior Actor diagnosis")

    actor = _run_controller(
        config,
        name="recovered_two_epoch_actor",
        selector_factory=lambda _env: pilot._LearnedSelector(learner),
    )
    fixed = _run_controller(
        config,
        name="fixed_delta_k_+1.00",
        selector_factory=_fixed_factory,
    )
    expected_actor = prior["learned_evaluation"]["episodes"]
    expected_fixed_result = next(
        item
        for item in prior["reused_historical_fixed_residuals"]
        if item["name"] == "fixed_delta_k_+1.00"
    )
    actor_reproduction = _macro_reproduction(actor["episodes"], expected_actor)
    fixed_reproduction = _macro_reproduction(
        fixed["episodes"], expected_fixed_result["episodes"]
    )
    pairs = _paired_rows(actor["episodes"], fixed["episodes"])
    summary = _summarize_pairs(pairs)
    all_rows = [*actor["episodes"], *fixed["episodes"]]
    integrity_gates = {
        "exact_learner_recovery": recovery_exact,
        "actor_macro_reproduction_exact": actor_reproduction[
            "all_macro_fields_bitwise_exact"
        ],
        "fixed_macro_reproduction_exact": fixed_reproduction[
            "all_macro_fields_bitwise_exact"
        ],
        "paired_provenance_exact": summary["all_provenance_exact"],
        "all_36_episodes_complete": (
            len(all_rows) == 36
            and all(row["decision_count"] == 50 for row in all_rows)
            and all(row["physical_step_count"] == 1250 for row in all_rows)
            and all(row["completed_by_time_limit"] for row in all_rows)
        ),
        "all_episodes_finite": all(row["all_finite"] for row in all_rows),
        "zero_numerical_failures": all(
            row["numerical_failure_count"] == 0 for row in all_rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in all_rows
        ),
    }
    source_paths = (
        config_path,
        CONTRACT,
        PRIOR_REPORT,
        corrected_audit.HISTORICAL_REPORT,
        corrected_audit.EPOCH1_DATASET,
        corrected_audit.balanced_sac.PHASE0_REPORT,
        corrected_audit.balanced_sac.PHASE0_DATASET,
        corrected_audit.balanced_sac.PHASE0_STATE,
        Path(__file__),
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "held-out Actor versus fixed tracking-cost diagnosis",
        "contract": str(CONTRACT.resolve()),
        "heldout_data_used_for_budget": False,
        "prior_integrity": prior_integrity,
        "recovery_exact": recovery_exact,
        "actor_macro_reproduction": actor_reproduction,
        "fixed_macro_reproduction": fixed_reproduction,
        "actor": actor,
        "fixed_plus_one": fixed,
        "paired_rows": pairs,
        "paired_summary": summary,
        "integrity_gates": integrity_gates,
        "all_integrity_gates_passed": bool(all(integrity_gates.values())),
        "budget_defined": False,
        "model_retained": False,
        "next_stage_authorized": False,
        "source_hashes": {
            str(path.resolve()): corrected_audit._sha256(path)
            for path in source_paths
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def preflight(config_path: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    prior = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
    integrity = _prior_integrity(prior)
    return {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_profile": config.observation_profile,
        "prior_source_hashes_exact": integrity["all_source_hashes_exact"],
        "prior_recovery_exact": integrity["prior_recovery_exact"],
        "report_absent": not REPORT.exists(),
        "tolerance_m": TOLERANCE_M,
        "recoverable_m": RECOVERABLE_M,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    result = preflight(args.config) if args.preflight else run(args.config)
    if args.preflight:
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0 if (
            result["prior_source_hashes_exact"]
            and result["prior_recovery_exact"]
            and result["report_absent"]
        ) else 1
    differences = result["paired_summary"]["overall_mean_actor_minus_fixed"]
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_integrity_gates_passed": result[
                    "all_integrity_gates_passed"
                ],
                "mean_error_delta_m": differences[
                    "physical_mean_tracking_error_m"
                ],
                "maximum_error_delta_m": differences[
                    "physical_maximum_tracking_error_m"
                ],
                "time_above_20mm_delta_s": differences[
                    "time_above_20mm_seconds"
                ],
                "time_above_50mm_delta_s": differences[
                    "time_above_50mm_seconds"
                ],
                "robot_impulse_delta_n_s": differences[
                    "robot_force_impulse_n_s"
                ],
                "budget_defined": result["budget_defined"],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
