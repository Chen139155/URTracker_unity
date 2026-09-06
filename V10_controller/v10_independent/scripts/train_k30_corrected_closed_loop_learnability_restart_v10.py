"""Run the approved corrected-responsibility shared closed-loop restart."""

from __future__ import annotations

import copy
from datetime import datetime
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

import train_k30_nine_patient_shared_policy_pilot_v10 as previous  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_k30_therapeutic_return_response_coverage_pilot_v10 as therapeutic  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import (  # noqa: E402
    THERAPEUTIC_DECISION_SECONDS,
    compute_therapeutic_reward,
)
from v10_policy.complete_session import decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_CORRECTED_CLOSED_LOOP_LEARNABILITY_RESTART_DESIGN.md"
REPORT = ROOT / "reports" / "E1_K30_CORRECTED_CLOSED_LOOP_LEARNABILITY_RESTART.json"
CHECKPOINT = (
    ROOT / "reports" / "E1_K30_CORRECTED_CLOSED_LOOP_LEARNABILITY_RESTART.checkpoint.pt"
)
OLD_REPORT = ROOT / "reports" / "E1_K30_THERAPEUTIC_RETURN_RESPONSE_COVERAGE_PILOT.json"
BALANCED_REPORT = ROOT / "reports" / "E1_K30_BALANCED_HELDOUT_CRITIC_VALIDATION.json"

BRANCH_DECISION_INDICES = (8, 24)
BRANCH_TOTAL_DECISIONS = 16
BRANCH_DISCOUNT_GAMMA = therapeutic.DECISION_DISCOUNT_GAMMA


def _run_policy_continuation_branch(
    env_snapshot: Any,
    history_snapshot: OrderedHistory,
    learner: Any,
    normalized_grid: np.ndarray,
    first_action_index: int,
    previous_delta_k: float,
) -> dict[str, Any]:
    env = copy.deepcopy(env_snapshot)
    history = copy.deepcopy(history_snapshot)
    discount = 1.0
    discounted_therapeutic_return = 0.0
    patient_impulse = 0.0
    robot_impulse = 0.0
    all_errors: list[float] = []
    action_indices: list[int] = []
    executed_residuals: list[float] = []
    per_decision: list[dict[str, Any]] = []
    numerical_failure = False
    robot_force_limit_count = 0
    terminated_early = False
    first_block_median_error_m: float | None = None
    try:
        for branch_decision in range(BRANCH_TOTAL_DECISIONS):
            if branch_decision == 0:
                action_index = int(first_action_index)
                selection_mode = "forced_first_candidate"
            else:
                action_index = int(
                    learner.act(*history.snapshot(), deterministic=True)
                )
                selection_mode = "frozen_policy_continuation"
            observation, _, terminated, truncated, info = env.step(
                normalized_grid[action_index]
            )
            errors = np.asarray(
                info["macro_tracking_errors_m"], dtype=np.float64
            )
            executed_delta_k = float(np.asarray(info["policy_action"])[0])
            current_patient_impulse = float(
                info["macro_patient_active_task_support_impulse_n_s"]
            )
            current_robot_impulse = float(
                info["macro_robot_task_support_impulse_n_s"]
            )
            reward = compute_therapeutic_reward(
                patient_task_support_impulse_n_s=current_patient_impulse,
                robot_task_support_impulse_n_s=current_robot_impulse,
                executed_delta_k=executed_delta_k,
                previous_executed_delta_k=previous_delta_k,
            )
            if branch_decision == 0:
                first_block_median_error_m = float(np.median(errors))
            discounted_therapeutic_return += discount * reward
            discount *= BRANCH_DISCOUNT_GAMMA
            patient_impulse += current_patient_impulse
            robot_impulse += current_robot_impulse
            all_errors.extend(errors.tolist())
            action_indices.append(action_index)
            executed_residuals.append(executed_delta_k)
            robot_force_limit_count += int(info["macro_robot_force_limit_count"])
            numerical_failure |= bool(terminated)
            per_decision.append(
                {
                    "branch_decision_index": branch_decision,
                    "selection_mode": selection_mode,
                    "action_index": action_index,
                    "executed_delta_k": executed_delta_k,
                    "block_median_tracking_error_m": float(np.median(errors)),
                    "block_fraction_above_20mm": float(
                        np.mean(errors > base.TOLERANCE_M)
                    ),
                    "patient_task_support_impulse_n_s": current_patient_impulse,
                    "robot_task_support_impulse_n_s": current_robot_impulse,
                    "therapeutic_reward": reward,
                }
            )
            history.append(observation, action_index)
            previous_delta_k = executed_delta_k
            if terminated or truncated:
                terminated_early = branch_decision + 1 < BRANCH_TOTAL_DECISIONS
                break
    finally:
        env.close()

    error_values = np.asarray(all_errors, dtype=np.float64)
    finite = bool(
        len(error_values)
        and np.all(np.isfinite(error_values))
        and np.isfinite(discounted_therapeutic_return)
        and np.isfinite(patient_impulse)
        and np.isfinite(robot_impulse)
    )
    first_margin = (
        float(first_block_median_error_m / base.TOLERANCE_M - 1.0)
        if first_block_median_error_m is not None
        else None
    )
    return {
        "first_action_index": int(first_action_index),
        "first_delta_k": float(base.RESIDUAL_GRID[first_action_index]),
        "decision_count": len(per_decision),
        "complete": len(per_decision) == BRANCH_TOTAL_DECISIONS
        and not terminated_early,
        "finite": finite,
        "numerical_failure": numerical_failure,
        "robot_force_limit_count": robot_force_limit_count,
        "first_block_median_tracking_error_m": first_block_median_error_m,
        "first_block_signed_tracking_margin": first_margin,
        "first_block_qualified": bool(
            finite
            and first_block_median_error_m is not None
            and first_block_median_error_m <= base.TOLERANCE_M
        ),
        "discounted_therapeutic_return": float(
            discounted_therapeutic_return
        ),
        "patient_task_support_impulse_n_s": float(patient_impulse),
        "robot_task_support_impulse_n_s": float(robot_impulse),
        "whole_branch_median_tracking_error_m": float(np.median(error_values)),
        "whole_branch_fraction_above_20mm": float(
            np.mean(error_values > base.TOLERANCE_M)
        ),
        "continuation_action_indices": action_indices,
        "continuation_executed_delta_k": executed_residuals,
        "per_decision": per_decision,
    }


def _measured_best_index(candidates: list[dict[str, Any]]) -> tuple[int, str]:
    qualified = [row for row in candidates if row["first_block_qualified"]]
    if qualified:
        best = max(
            qualified,
            key=lambda row: (
                row["discounted_therapeutic_return"],
                -row["robot_task_support_impulse_n_s"],
            ),
        )
        return int(best["first_action_index"]), "qualified_therapeutic_return"
    best = min(
        candidates,
        key=lambda row: (
            row["first_block_signed_tracking_margin"],
            -row["discounted_therapeutic_return"],
        ),
    )
    return int(best["first_action_index"]), "recovery_tracking_margin"


def _same_history_branch_diagnostic(
    config: Any,
    normalized_grid: np.ndarray,
    learner: Any,
) -> dict[str, Any]:
    env = previous._env(
        config, training=False, record_paper_physical_trace=False
    )
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(previous.VALIDATION_EPISODES):
            observation, reset_info = env.reset(
                seed=(
                    previous.VALIDATION_SCHEDULER_SEED
                    if episode_index == 0
                    else None
                )
            )
            history = OrderedHistory(
                int(env.observation_space.shape[0]),
                len(base.RESIDUAL_GRID),
                previous.HISTORY_STEPS,
            )
            history.append(observation, None)
            previous_delta_k = 0.0
            cell_key = previous._cell_key(
                float(reset_info["episode_initial_ability"]),
                str(reset_info["training_response_branch"]),
            )
            for decision_index in range(decisions_per_episode(config)):
                selected_index = int(
                    learner.act(*history.snapshot(), deterministic=True)
                )
                if decision_index in BRANCH_DECISION_INDICES:
                    policy_decision = base._policy_decision_diagnostic(
                        learner, history, selected_index
                    )
                    candidates = [
                        _run_policy_continuation_branch(
                            env,
                            history,
                            learner,
                            normalized_grid,
                            action_index,
                            previous_delta_k,
                        )
                        for action_index in range(len(base.RESIDUAL_GRID))
                    ]
                    best_index, best_mode = _measured_best_index(candidates)
                    selected = candidates[selected_index]
                    best = candidates[best_index]
                    qualified_exists = any(
                        row["first_block_qualified"] for row in candidates
                    )
                    rows.append(
                        {
                            "episode_index": episode_index,
                            "cell_key": cell_key,
                            "ability": float(
                                reset_info["episode_initial_ability"]
                            ),
                            "response_branch": str(
                                reset_info["training_response_branch"]
                            ),
                            "decision_index": decision_index,
                            "time_seconds": float(
                                decision_index * THERAPEUTIC_DECISION_SECONDS
                            ),
                            "selected_action_index": selected_index,
                            "selected_delta_k": float(
                                base.RESIDUAL_GRID[selected_index]
                            ),
                            "measured_best_action_index": best_index,
                            "measured_best_delta_k": float(
                                base.RESIDUAL_GRID[best_index]
                            ),
                            "measured_best_mode": best_mode,
                            "exact_measured_best": selected_index == best_index,
                            "first_block_qualified_action_exists": qualified_exists,
                            "selected_first_block_qualified": selected[
                                "first_block_qualified"
                            ],
                            "feasibility_regret": int(
                                qualified_exists
                                and not selected["first_block_qualified"]
                            ),
                            "therapeutic_return_regret": (
                                float(
                                    best["discounted_therapeutic_return"]
                                    - selected[
                                        "discounted_therapeutic_return"
                                    ]
                                )
                                if qualified_exists
                                and selected["first_block_qualified"]
                                else None
                            ),
                            "recovery_margin_regret": (
                                float(
                                    selected[
                                        "first_block_signed_tracking_margin"
                                    ]
                                    - best[
                                        "first_block_signed_tracking_margin"
                                    ]
                                )
                                if not qualified_exists
                                else None
                            ),
                            "policy_decision": policy_decision,
                            "candidates": candidates,
                        }
                    )
                observation, _, terminated, truncated, info = env.step(
                    normalized_grid[selected_index]
                )
                history.append(observation, selected_index)
                previous_delta_k = float(np.asarray(info["policy_action"])[0])
                if terminated or truncated:
                    break
    finally:
        env.close()

    therapy_regrets = [
        row["therapeutic_return_regret"]
        for row in rows
        if row["therapeutic_return_regret"] is not None
    ]
    recovery_regrets = [
        row["recovery_margin_regret"]
        for row in rows
        if row["recovery_margin_regret"] is not None
    ]
    integrity = {
        "exact_18_identical_history_groups": len(rows) == 18,
        "exact_eight_actions_per_history": all(
            len(row["candidates"]) == len(base.RESIDUAL_GRID) for row in rows
        ),
        "all_144_branches_complete_finite": all(
            candidate["complete"]
            and candidate["finite"]
            and not candidate["numerical_failure"]
            for row in rows
            for candidate in row["candidates"]
        ),
        "no_branch_robot_force_limit": all(
            candidate["robot_force_limit_count"] == 0
            for row in rows
            for candidate in row["candidates"]
        ),
        "patient_specific_per_history_regret_reported": all(
            row["therapeutic_return_regret"] is not None
            or row["recovery_margin_regret"] is not None
            or row["feasibility_regret"] == 1
            for row in rows
        ),
    }
    assert_patient_specific_primary_gates(integrity)
    return {
        "history_group_count": len(rows),
        "branch_count": int(
            sum(len(row["candidates"]) for row in rows)
        ),
        "branch_horizon_decisions": BRANCH_TOTAL_DECISIONS,
        "branch_horizon_seconds": float(
            BRANCH_TOTAL_DECISIONS * THERAPEUTIC_DECISION_SECONDS
        ),
        "checkpoint_decision_indices": list(BRANCH_DECISION_INDICES),
        "exact_measured_best_selection_accuracy": float(
            np.mean([row["exact_measured_best"] for row in rows])
        ),
        "feasibility_regret_fraction": float(
            np.mean([row["feasibility_regret"] for row in rows])
        ),
        "mean_therapeutic_return_regret_when_selected_qualified": (
            float(np.mean(therapy_regrets)) if therapy_regrets else None
        ),
        "mean_recovery_margin_regret_when_none_qualified": (
            float(np.mean(recovery_regrets)) if recovery_regrets else None
        ),
        "selected_delta_k_counts": {
            str(float(value)): int(
                sum(np.isclose(row["selected_delta_k"], value) for row in rows)
            )
            for value in base.RESIDUAL_GRID
        },
        "measured_best_delta_k_counts": {
            str(float(value)): int(
                sum(
                    np.isclose(row["measured_best_delta_k"], value)
                    for row in rows
                )
            )
            for value in base.RESIDUAL_GRID
        },
        "integrity_gates": integrity,
        "per_history": rows,
    }


def _save_checkpoint(config: Any, learner: Any) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "diagnostic corrected-responsibility shared closed-loop checkpoint",
            "model_retained_for_deployment": False,
            "random_seeds": {
                "learner": previous.TRAIN_SEED,
                "training_scheduler": previous.TRAIN_SCHEDULER_SEED,
                "training_scenario_namespace": previous.TRAIN_SCENARIO_NAMESPACE,
                "validation_scheduler": previous.VALIDATION_SCHEDULER_SEED,
                "validation_scenario_namespace": previous.VALIDATION_SCENARIO_NAMESPACE,
            },
            "source_hashes": {
                "config_sha256": base._sha256(k30.CONFIG),
                "contract_sha256": base._sha256(CONTRACT),
                "runner_sha256": base._sha256(Path(__file__)),
            },
            "residual_grid": base.RESIDUAL_GRID,
            "history_steps": previous.HISTORY_STEPS,
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )


def run() -> dict[str, Any]:
    if REPORT.exists() or CHECKPOINT.exists():
        raise FileExistsError(
            "refusing to overwrite corrected closed-loop restart artifacts"
        )
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = k30._temporary_k30_config()
    normalized_grid = base._normalized_grid(config)
    if (
        len(previous._scenarios(training=True)) != previous.TRAIN_EPISODES
        or len(previous._scenarios(training=False))
        != previous.VALIDATION_EPISODES
    ):
        raise RuntimeError("scenario count differs from the approved contract")

    learner, training = therapeutic._train(config, normalized_grid)
    if not all(training["integrity_gates"].values()):
        raise RuntimeError(
            "training integrity gate failed: "
            + ", ".join(
                name
                for name, passed in training["integrity_gates"].items()
                if not passed
            )
        )
    _save_checkpoint(config, learner)

    learned = previous._evaluate_controller(
        config, normalized_grid, name="learned", learner=learner
    )
    fixed = previous._evaluate_controller(
        config, normalized_grid, name="fixed_k30"
    )
    rule = previous._evaluate_controller(
        config, normalized_grid, name="rule_aan"
    )
    for result in (learned, fixed, rule):
        therapeutic._add_action_total_variation(result)
        result["response_coverage"] = therapeutic._response_coverage(
            result["episodes"]
        )

    provenance_equal = (
        previous._provenance(learned)
        == previous._provenance(fixed)
        == previous._provenance(rule)
    )
    paired = previous._paired_cells(learned, fixed, rule)
    learned_by_cell = {
        row["cell_key"]: row for row in learned["episodes"]
    }
    fixed_by_cell = {row["cell_key"]: row for row in fixed["episodes"]}
    for row in paired:
        cell = row["cell_key"]
        row[
            "learned_simultaneously_lower_patient_and_higher_robot_than_k30"
        ] = bool(
            learned_by_cell[cell]["patient_task_support_impulse_n_s"]
            < fixed_by_cell[cell]["patient_task_support_impulse_n_s"]
            and learned_by_cell[cell]["robot_task_support_impulse_n_s"]
            > fixed_by_cell[cell]["robot_task_support_impulse_n_s"]
        )

    branch_diagnostic = _same_history_branch_diagnostic(
        config, normalized_grid, learner
    )
    used_actions = sum(
        value > 0 for value in learned["executed_delta_k_counts"].values()
    )
    primary_gates = {
        "all_nine_learned_sessions_recovered": learned["recovery_rate"] == 1.0,
        "learned_policy_used_at_least_two_actions": used_actions >= 2,
        "equal_weight_robot_task_impulse_lower_than_reference": learned[
            "equal_weight_mean_robot_task_support_impulse_n_s"
        ]
        < fixed["equal_weight_mean_robot_task_support_impulse_n_s"],
        "equal_weight_patient_task_impulse_not_lower_than_reference": learned[
            "equal_weight_mean_patient_task_support_impulse_n_s"
        ]
        >= fixed["equal_weight_mean_patient_task_support_impulse_n_s"],
        "no_patient_cell_has_lower_patient_and_higher_robot_support": not any(
            row[
                "learned_simultaneously_lower_patient_and_higher_robot_than_k30"
            ]
            for row in paired
        ),
        "policy_redecided_after_recovery": learned[
            "sessions_with_post_recovery_action_change"
        ]
        > 0,
    }
    assert_patient_specific_primary_gates(primary_gates)
    integrity_gates = {
        **training["integrity_gates"],
        "training_challenge_response_coverage_complete": training[
            "response_coverage"
        ]["each_challenge_ability_triggered_with_continuous_splice"],
        "training_stable_persistent_no_false_response": training[
            "response_coverage"
        ]["stable_and_persistent_have_no_false_trigger"],
        "validation_exact_27_sessions": sum(
            result["episode_count"] for result in (learned, fixed, rule)
        )
        == 27,
        "validation_provenance_exactly_paired": provenance_equal,
        "all_validation_sessions_complete_finite": all(
            result["all_complete_finite"]
            for result in (learned, fixed, rule)
        ),
        "all_validation_ordered_traces_complete": all(
            base._ordered_trace_complete(result["episodes"])
            for result in (learned, fixed, rule)
        ),
        **{
            f"branch_{name}": passed
            for name, passed in branch_diagnostic["integrity_gates"].items()
        },
    }

    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "approved corrected-responsibility shared closed-loop learnability restart; diagnostic only",
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": base._sha256(CONTRACT),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "source_hashes": {
            "config_sha256": base._sha256(k30.CONFIG),
            "runner_sha256": base._sha256(Path(__file__)),
            "task_first_learner_sha256": base._sha256(
                ROOT / "src" / "v10_candidates" / "task_first_discrete_sac.py"
            ),
            "old_therapeutic_report_sha256": base._sha256(OLD_REPORT),
            "balanced_critic_report_sha256": base._sha256(BALANCED_REPORT),
        },
        "configuration": {
            "base_k_n_per_m": config.base_k_n_per_m,
            "base_d_n_s_per_m": config.base_d_n_s_per_m,
            "base_m_kg": config.base_m_kg,
            "action_grid_delta_k": base.RESIDUAL_GRID.tolist(),
            "observation_dimension": int(learner.observation_dim),
            "history_steps": previous.HISTORY_STEPS,
            "history_seconds": 4.0,
            "decision_seconds": THERAPEUTIC_DECISION_SECONDS,
            "episode_seconds": 25.0,
            "initial_tracking_error_m": previous.INITIAL_ERROR_M,
            "trajectory_period_seconds": previous.PERIOD_SECONDS,
            "abilities": list(previous.ABILITIES),
            "response_branches": [
                branch.value for branch in previous.BRANCHES
            ],
            "training_gaze_sources": sorted(previous.TRAIN_GAZE),
            "mechanism_validation_gaze_sources": sorted(
                previous.VALIDATION_GAZE
            ),
            "joint_update_budget": previous.EXPECTED_UPDATES,
            "decision_discount_gamma": therapeutic.DECISION_DISCOUNT_GAMMA,
            "actor_temperature_update_scope": "tracking_qualified_states_only",
            "recovery_action_source": "tracking_critics_direct_no_actor_supervision",
        },
        "training": training,
        "validation": {
            "learned": learned,
            "fixed_k30": fixed,
            "rule_aan": rule,
            "paired_cells": paired,
            "provenance_equal": provenance_equal,
            "patient_specific_same_history_branches": branch_diagnostic,
        },
        "integrity_gates": integrity_gates,
        "primary_gates": primary_gates,
        "all_integrity_gates_passed": all(integrity_gates.values()),
        "all_primary_gates_passed": all(primary_gates.values()),
        "all_gates_passed": all(integrity_gates.values())
        and all(primary_gates.values()),
        "model_retained_for_deployment": False,
        "checkpoint": str(CHECKPOINT.resolve()),
        "runtime_seconds": float(time.perf_counter() - started),
        "next_step_policy": "stop on scientific failure; use same-history branches to identify Critic, Actor, or repeated-closure failure; no automatic tuning",
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run()
    learned = report["validation"]["learned"]
    fixed = report["validation"]["fixed_k30"]
    branch = report["validation"][
        "patient_specific_same_history_branches"
    ]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_integrity_gates": [
                    name
                    for name, value in report["integrity_gates"].items()
                    if not value
                ],
                "failed_primary_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "learned_recovery_rate": learned["recovery_rate"],
                "learned_robot_task_impulse": learned[
                    "equal_weight_mean_robot_task_support_impulse_n_s"
                ],
                "fixed_k30_robot_task_impulse": fixed[
                    "equal_weight_mean_robot_task_support_impulse_n_s"
                ],
                "learned_patient_task_impulse": learned[
                    "equal_weight_mean_patient_task_support_impulse_n_s"
                ],
                "fixed_k30_patient_task_impulse": fixed[
                    "equal_weight_mean_patient_task_support_impulse_n_s"
                ],
                "same_history_exact_selection_accuracy": branch[
                    "exact_measured_best_selection_accuracy"
                ],
                "same_history_feasibility_regret_fraction": branch[
                    "feasibility_regret_fraction"
                ],
                "report": str(REPORT),
                "checkpoint": str(CHECKPOINT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
