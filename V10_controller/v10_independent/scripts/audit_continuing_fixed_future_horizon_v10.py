"""Horizon-aligned frozen-policy branch audit for the current V10 model."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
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

import audit_continuing_fixed_history_branches_v10 as finite_tail  # noqa: E402
import audit_frozen_policy_one_step_closed_loop_v10 as branch_audit  # noqa: E402
import train_single_low_ability_continuing_segment_sac_v10 as current_run  # noqa: E402
import train_single_low_ability_finite_episode_sac_v10 as finite  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
MODEL = finite_tail.MODEL
REPORT = ROOT / "reports" / "E1_DK120_CONTINUING_FIXED_FUTURE_HORIZON_AUDIT.json"
CHECKPOINTS = (30, 70)
RESIDUAL_GRID = branch_audit.RESIDUAL_GRID.copy()
FUTURE_DECISIONS = 100
PREFIX_DECISIONS = (10, 30, 60, 100)


def _run_fixed_horizon_branch(
    learner: Any,
    checkpoint_env: Any,
    actor_hidden: torch.Tensor | None,
    first_action: np.ndarray,
    *,
    config: V10EnvConfig,
) -> dict[str, Any]:
    branch = copy.deepcopy(checkpoint_env)
    hidden = None if actor_hidden is None else actor_hidden.detach().clone()
    repeat_steps = branch_audit.decision_repeat_steps(config)
    branch.env.total_outer_steps = branch.env.outer_steps + FUTURE_DECISIONS * repeat_steps
    action = np.asarray(first_action, dtype=np.float32).copy()
    previous_action = action.copy()
    cumulative_return = 0.0
    decision_discount = 1.0
    decision_count = 0
    physical_step_count = 0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    errors: list[float] = []
    robot_forces: list[float] = []
    prefix_returns: dict[str, float] = {}
    terminated = False
    truncated = False
    observation: np.ndarray | None = None
    try:
        while decision_count < FUTURE_DECISIONS and not (terminated or truncated):
            micro_discount = 1.0
            macro_reward = 0.0
            for _ in range(repeat_steps):
                observation, reward, terminated, truncated, info = branch.env.step(action)
                macro_reward += micro_discount * float(reward)
                micro_discount *= branch.micro_discount_gamma
                errors.append(float(info["raw_observation"]["e_current_m"]))
                robot_forces.append(
                    float(
                        np.linalg.norm(
                            np.asarray(info["robot_command_force_n"], dtype=np.float64)
                        )
                    )
                )
                physical_step_count += 1
                numerical_failure_count += int(bool(terminated))
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                if terminated or truncated:
                    break
            cumulative_return += decision_discount * macro_reward
            decision_discount *= learner.macro_gamma
            decision_count += 1
            if decision_count in PREFIX_DECISIONS:
                prefix_returns[str(decision_count)] = float(cumulative_return)
            if terminated or truncated:
                break
            assert observation is not None
            action, hidden = learner.deterministic_action(
                observation, previous_action, hidden
            )
            previous_action = action.copy()
    finally:
        branch.close()

    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(robot_forces, dtype=np.float64)
    return {
        "prefix_discounted_returns": prefix_returns,
        "decision_count": int(decision_count),
        "physical_step_count": int(physical_step_count),
        "mean_tracking_error_m": float(np.mean(error_values)),
        "maximum_tracking_error_m": float(np.max(error_values)),
        "mean_robot_force_n": float(np.mean(force_values)),
        "complete": bool(
            truncated
            and not terminated
            and decision_count == FUTURE_DECISIONS
            and physical_step_count == FUTURE_DECISIONS * repeat_steps
            and set(prefix_returns) == {str(value) for value in PREFIX_DECISIONS}
        ),
        "all_finite": bool(
            np.all(np.isfinite(error_values))
            and np.all(np.isfinite(force_values))
            and all(np.isfinite(value) for value in prefix_returns.values())
        ),
        "numerical_failure_count": int(numerical_failure_count),
        "robot_force_limit_count": int(robot_force_limit_count),
    }


def _curve_summary(predicted: np.ndarray, measured: np.ndarray) -> dict[str, Any]:
    centered_predicted = predicted - np.mean(predicted)
    centered_measured = measured - np.mean(measured)
    correlation = None
    if np.std(predicted) > 0.0 and np.std(measured) > 0.0:
        correlation = float(np.corrcoef(predicted, measured)[0, 1])
    return {
        "measured_best_residual": float(RESIDUAL_GRID[int(np.argmax(measured))]),
        "critic_best_residual": float(RESIDUAL_GRID[int(np.argmax(predicted))]),
        "critic_selects_measured_best": bool(np.argmax(predicted) == np.argmax(measured)),
        "action_curve_correlation": correlation,
        "measured_action_span": float(np.ptp(measured)),
        "critic_action_span": float(np.ptp(predicted)),
        "centered_curve_rmse": float(
            np.sqrt(np.mean((centered_predicted - centered_measured) ** 2))
        ),
    }


def run() -> dict[str, Any]:
    required = (CONFIG, MODEL)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if REPORT.exists():
        raise FileExistsError("fixed-future-horizon report already exists")

    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    scenarios = finite.prior._validation_scenarios()
    session = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=current_run.VALIDATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=current_run.VALIDATION_GAZE_SOURCES,
    )
    session.env = current_run.MaskArtificialTimeLimit(
        session.env,
        total_outer_steps=current_run.STREAM_DECISIONS
        * config.max_steps
        // current_run.CHUNK_DECISIONS,
    )
    learner, payload = finite_tail._load_learner(
        config,
        int(session.observation_space.shape[0]),
        int(session.action_space.shape[0]),
    )
    before_hash = finite_tail._tensor_state_sha256(payload["learner"])
    grid = np.stack(
        [
            session.action_contract.residual_to_normalized([value]).astype(np.float32)
            for value in RESIDUAL_GRID
        ]
    )
    rows: list[dict[str, Any]] = []
    main_decisions = 0
    try:
        for episode_index, scenario in enumerate(scenarios):
            observation, reset_info = session.reset(
                seed=current_run.VALIDATION_SEED if episode_index == 0 else None
            )
            observations = [np.asarray(observation, dtype=np.float32)]
            previous_actions = [np.zeros(learner.action_dim, dtype=np.float32)]
            previous_action = np.zeros(learner.action_dim, dtype=np.float32)
            hidden = None
            for decision in range(current_run.STREAM_DECISIONS):
                history_observations = np.stack(observations)
                history_previous = np.stack(previous_actions)
                action, next_hidden = learner.deterministic_action(
                    observation, previous_action, hidden
                )
                if decision in CHECKPOINTS:
                    critic_values = learner.critic_action_values(
                        history_observations, history_previous, grid
                    )
                    branches = [
                        _run_fixed_horizon_branch(
                            learner,
                            session,
                            next_hidden,
                            candidate,
                            config=config,
                        )
                        for candidate in grid
                    ]
                    actor_branch = _run_fixed_horizon_branch(
                        learner,
                        session,
                        next_hidden,
                        action,
                        config=config,
                    )
                    prefixes: dict[str, Any] = {}
                    for prefix in PREFIX_DECISIONS:
                        measured = np.asarray(
                            [
                                branch["prefix_discounted_returns"][str(prefix)]
                                for branch in branches
                            ],
                            dtype=np.float64,
                        )
                        prefixes[str(prefix)] = {
                            "future_seconds": float(prefix * 0.5),
                            "measured_returns": measured.tolist(),
                            "actor_return": float(
                                actor_branch["prefix_discounted_returns"][str(prefix)]
                            ),
                            "actor_regret": float(
                                np.max(measured)
                                - actor_branch["prefix_discounted_returns"][str(prefix)]
                            ),
                            **_curve_summary(critic_values, measured),
                        }
                    rows.append(
                        {
                            "episode_index": int(episode_index),
                            "scenario_id": int(scenario.scenario_id),
                            "decision_index": int(decision),
                            "checkpoint_time_seconds": float(decision * 0.5),
                            "tracking_error_m": float(
                                reset_info["raw_observation"]["e_current_m"]
                                if decision == 0
                                else info["raw_observation"]["e_current_m"]
                            ),
                            "actor_residual": float(
                                session.action_contract.normalized_to_residual(action)[0]
                            ),
                            "critic_values": critic_values.tolist(),
                            "prefixes": prefixes,
                            "branches_complete_and_finite": bool(
                                all(
                                    branch["complete"] and branch["all_finite"]
                                    for branch in branches
                                )
                                and actor_branch["complete"]
                                and actor_branch["all_finite"]
                            ),
                            "numerical_failure_count": int(
                                sum(branch["numerical_failure_count"] for branch in branches)
                                + actor_branch["numerical_failure_count"]
                            ),
                            "robot_force_limit_count": int(
                                sum(branch["robot_force_limit_count"] for branch in branches)
                                + actor_branch["robot_force_limit_count"]
                            ),
                        }
                    )
                next_observation, _, terminated, truncated, info = session.step(action)
                main_decisions += 1
                observations.append(np.asarray(next_observation, dtype=np.float32))
                previous_actions.append(action.copy())
                previous_action = action.copy()
                observation = next_observation
                hidden = next_hidden
                if terminated or truncated:
                    break
    finally:
        session.close()

    after_hash = finite_tail._tensor_state_sha256(learner.state_dict())
    gates = {
        "exactly_four_histories": len(rows) == 4,
        "exactly_eight_candidates_per_history": all(
            all(len(row["prefixes"][str(prefix)]["measured_returns"]) == 8 for prefix in PREFIX_DECISIONS)
            for row in rows
        ),
        "all_branches_complete_and_finite": all(
            row["branches_complete_and_finite"] for row in rows
        ),
        "zero_numerical_failures": all(
            row["numerical_failure_count"] == 0 for row in rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in rows
        ),
        "zero_network_updates": before_hash == after_hash
        and learner.update_count == int(payload["learner"]["update_count"]),
    }
    summary: dict[str, Any] = {}
    for prefix in PREFIX_DECISIONS:
        values = [row["prefixes"][str(prefix)] for row in rows]
        correlations = [
            value["action_curve_correlation"]
            for value in values
            if value["action_curve_correlation"] is not None
        ]
        summary[str(prefix)] = {
            "future_seconds": float(prefix * 0.5),
            "mean_action_curve_correlation": float(np.mean(correlations)),
            "critic_selection_accuracy": float(
                np.mean([value["critic_selects_measured_best"] for value in values])
            ),
            "mean_measured_action_span": float(
                np.mean([value["measured_action_span"] for value in values])
            ),
            "mean_centered_curve_rmse": float(
                np.mean([value["centered_curve_rmse"] for value in values])
            ),
            "mean_actor_regret": float(
                np.mean([value["actor_regret"] for value in values])
            ),
            "measured_best_residuals": [
                value["measured_best_residual"] for value in values
            ],
        }
    report = {
        "project": "V10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "read-only four-history fixed-50-second-future horizon audit",
        "checkpoint_decisions": list(CHECKPOINTS),
        "future_decisions": FUTURE_DECISIONS,
        "prefix_decisions": list(PREFIX_DECISIONS),
        "history_count": len(rows),
        "candidate_branch_count": len(rows) * len(RESIDUAL_GRID),
        "actor_branch_count": len(rows),
        "main_stream_decision_count": int(main_decisions),
        "network_updates": 0,
        "integrity_gates": gates,
        "summary_by_horizon": summary,
        "rows": rows,
        "source_hashes": {str(path): finite_tail._sha256(path) for path in required},
        "source_model_hash_before": before_hash,
        "source_model_hash_after": after_hash,
        "interpretation": {
            "horizons_aligned_across_checkpoints": True,
            "exact_infinite_horizon_value": False,
            "purpose": (
                "Test whether action ordering stabilizes as a common frozen-policy "
                "future horizon grows; no prefix is relabeled as an exact infinite-horizon Q target."
            ),
        },
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "runtime_seconds": report["runtime_seconds"],
                "integrity_gates": gates,
                "summary_by_horizon": summary,
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    run()
