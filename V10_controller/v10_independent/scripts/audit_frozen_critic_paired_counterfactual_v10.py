"""Measure frozen Critic actions with same-state validation branches."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from stable_baselines3 import SAC
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.frozen_replay import load_frozen_behavior_replay
from v10_policy.replay_testbench import (
    JOINT_STATE_NAMES,
    ReplayScenario,
    enumerate_replay_scenarios,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    result = np.asarray(weights, dtype=np.float64)
    return result / np.sum(result)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(normalize_weights(weights) * np.asarray(values)))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = normalize_weights(weights)
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, 0.5, side="left")]])


def q_values(model: SAC, observation: np.ndarray, actions: np.ndarray) -> np.ndarray:
    observations = np.repeat(observation[None, :], len(actions), axis=0)
    with torch.no_grad():
        state_tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=model.device
        )
        action_tensor = torch.as_tensor(
            actions, dtype=torch.float32, device=model.device
        )
        first, second = model.critic(state_tensor, action_tensor)
        minimum = torch.minimum(first, second)
    return minimum.detach().cpu().numpy().reshape(-1).astype(np.float64)


def episode_options(scenario: ReplayScenario) -> dict[str, Any]:
    return {
        "ability": scenario.ability,
        "behavior_profile": scenario.behavior_profile,
        "low_participation_recruitment_fraction": (
            scenario.low_recruitment_fraction
        ),
        "initial_phase_rad": scenario.initial_phase_rad,
        "trajectory_period_seconds": scenario.trajectory_period_seconds,
    }


def reconstruct_checkpoint(
    *,
    config: V10EnvConfig,
    arrays: dict[str, np.ndarray],
    scenarios: dict[int, ReplayScenario],
    episode_id: int,
    checkpoint_step: int,
) -> tuple[V10AssistEnv, np.ndarray, dict[str, Any], np.ndarray, np.ndarray]:
    transition_indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
    if checkpoint_step >= len(transition_indices):
        raise ValueError("checkpoint exceeds recorded episode")
    seed = int(arrays["episode_seeds"][episode_id])
    env = V10AssistEnv(config, seed=seed)
    observation, info = env.reset(
        seed=seed,
        options=episode_options(
            scenarios[int(arrays["episode_scenario_ids"][episode_id])]
        ),
    )
    commands = arrays["commanded_actions"][transition_indices]
    for local_step in range(checkpoint_step):
        observation, _, terminated, truncated, info = env.step(commands[local_step])
        if terminated or truncated:
            env.close()
            raise RuntimeError("recorded episode ended before checkpoint")
    return env, observation, info, transition_indices, commands


def checkpoint_precheck(
    *,
    config: V10EnvConfig,
    arrays: dict[str, np.ndarray],
    scenarios: dict[int, ReplayScenario],
    checkpoints: np.ndarray,
) -> dict[str, Any]:
    maximum_observation_error = 0.0
    gaze_source_mismatches = 0
    gaze_start_mismatches = 0
    for episode_id, checkpoint_step in enumerate(checkpoints):
        env, observation, _, indices, _ = reconstruct_checkpoint(
            config=config,
            arrays=arrays,
            scenarios=scenarios,
            episode_id=episode_id,
            checkpoint_step=int(checkpoint_step),
        )
        expected = arrays["observations"][indices[int(checkpoint_step)]]
        maximum_observation_error = max(
            maximum_observation_error,
            float(np.max(np.abs(observation - expected))),
        )
        gaze_source_mismatches += int(
            env.gaze.source_sequence_index
            != int(arrays["episode_gaze_source_sequence_indices"][episode_id])
        )
        gaze_start_mismatches += int(
            env.gaze.source_start_index
            != int(arrays["episode_gaze_source_start_indices"][episode_id])
        )
        env.close()
    return {
        "maximum_compact_observation_absolute_error": maximum_observation_error,
        "gaze_source_mismatch_count": gaze_source_mismatches,
        "gaze_start_mismatch_count": gaze_start_mismatches,
    }


def run_branches(
    *,
    config: V10EnvConfig,
    arrays: dict[str, np.ndarray],
    scenarios: dict[int, ReplayScenario],
    checkpoints: np.ndarray,
    models: dict[int, SAC],
    normalized_grid: np.ndarray,
    residual_grid: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    maximum_paired_observation_error = 0.0
    numerical_failure_count = 0
    robot_force_limit_count = 0
    early_end_count = 0
    for episode_id, checkpoint_step_value in enumerate(checkpoints):
        checkpoint_step = int(checkpoint_step_value)
        env, observation, info, indices, commands = reconstruct_checkpoint(
            config=config,
            arrays=arrays,
            scenarios=scenarios,
            episode_id=episode_id,
            checkpoint_step=checkpoint_step,
        )
        empirical_returns = []
        branch_initials = []
        for candidate in normalized_grid:
            branch = copy.deepcopy(env)
            branch_observation = observation.copy()
            branch_initials.append(branch_observation.copy())
            discounted_return = 0.0
            discount = 1.0
            for local_step in range(checkpoint_step, len(indices)):
                command = candidate if local_step == checkpoint_step else commands[local_step]
                (
                    branch_observation,
                    reward,
                    terminated,
                    truncated,
                    branch_info,
                ) = branch.step(command)
                discounted_return += discount * float(reward)
                discount *= config.reward_discount_gamma
                numerical_failure_count += int(bool(terminated))
                robot_force_limit_count += int(
                    bool(branch_info["robot_force_limited"])
                )
                if terminated or truncated:
                    if local_step != len(indices) - 1:
                        early_end_count += 1
                    break
            empirical_returns.append(discounted_return)
            branch.close()
        env.close()
        for candidate in branch_initials[1:]:
            maximum_paired_observation_error = max(
                maximum_paired_observation_error,
                float(np.max(np.abs(branch_initials[0] - candidate))),
            )

        empirical = np.asarray(empirical_returns, dtype=np.float64)
        critic_q = {
            seed: q_values(model, observation, normalized_grid)
            for seed, model in models.items()
        }
        selected_indices = {
            seed: int(np.argmax(values)) for seed, values in critic_q.items()
        }
        transition_index = int(indices[checkpoint_step])
        rows.append(
            {
                "episode_id": episode_id,
                "scenario_id": int(arrays["scenario_ids"][transition_index]),
                "checkpoint_step": checkpoint_step,
                "checkpoint_time_seconds": checkpoint_step * config.outer_dt,
                "joint_state": JOINT_STATE_NAMES[
                    int(arrays["joint_state_codes"][transition_index])
                ],
                "sampling_weight": float(
                    arrays["sampling_weights"][transition_index]
                ),
                "empirical_returns": {
                    f"{residual:+.2f}": float(value)
                    for residual, value in zip(
                        residual_grid, empirical, strict=True
                    )
                },
                "empirical_best_index": int(np.argmax(empirical)),
                "empirical_best_delta_k": float(
                    residual_grid[int(np.argmax(empirical))]
                ),
                "critic_selected_index": selected_indices,
                "critic_selected_delta_k": {
                    seed: float(residual_grid[index])
                    for seed, index in selected_indices.items()
                },
                "critic_q_values": {
                    seed: values.tolist() for seed, values in critic_q.items()
                },
            }
        )
    return rows, {
        "maximum_paired_initial_observation_absolute_error": (
            maximum_paired_observation_error
        ),
        "numerical_failure_count": numerical_failure_count,
        "robot_force_limit_count": robot_force_limit_count,
        "early_end_count": early_end_count,
    }


def summarize(
    rows: list[dict[str, Any]],
    *,
    seeds: list[int],
    residual_grid: np.ndarray,
) -> dict[str, Any]:
    weights = np.asarray([row["sampling_weight"] for row in rows], dtype=np.float64)
    empirical = np.asarray(
        [list(row["empirical_returns"].values()) for row in rows], dtype=np.float64
    )
    oracle_indices = np.argmax(empirical, axis=1)
    oracle_returns = empirical[np.arange(len(rows)), oracle_indices]
    empirical_optimal = np.isclose(
        empirical,
        oracle_returns[:, None],
        rtol=0.0,
        atol=1e-12,
    )
    mean_by_action = np.asarray(
        [weighted_mean(empirical[:, index], weights) for index in range(len(residual_grid))]
    )
    shared_index = int(np.argmax(mean_by_action))
    shared_returns = empirical[:, shared_index]
    boundary_columns = np.zeros(len(residual_grid), dtype=bool)
    boundary_columns[[0, -1]] = True
    oracle_boundary = np.all(
        ~empirical_optimal | boundary_columns[None, :],
        axis=1,
    )
    seed_summaries = {}
    for seed in seeds:
        selected_indices = np.asarray(
            [int(row["critic_selected_index"][seed]) for row in rows],
            dtype=np.int64,
        )
        selected_returns = empirical[np.arange(len(rows)), selected_indices]
        gains = selected_returns - shared_returns
        regrets = oracle_returns - selected_returns
        selected_boundary = (selected_indices == 0) | (
            selected_indices == len(residual_grid) - 1
        )
        selected_is_empirical_optimal = empirical_optimal[
            np.arange(len(rows)), selected_indices
        ]
        same_boundary_as_oracle = selected_boundary & (
            selected_is_empirical_optimal
        )
        unsupported_boundary = selected_boundary & ~same_boundary_as_oracle
        per_state = {}
        for name in JOINT_STATE_NAMES:
            selected = np.asarray([row["joint_state"] == name for row in rows])
            per_state[name] = {
                "state_count": int(np.sum(selected)),
                "weighted_mean_gain_over_shared": weighted_mean(
                    gains[selected], weights[selected]
                ),
                "weighted_mean_oracle_regret": weighted_mean(
                    regrets[selected], weights[selected]
                ),
                "selected_boundary_fraction": weighted_mean(
                    selected_boundary[selected].astype(np.float64),
                    weights[selected],
                ),
            }
        seed_summaries[str(seed)] = {
            "weighted_mean_measured_return": weighted_mean(selected_returns, weights),
            "weighted_mean_gain_over_best_shared": weighted_mean(gains, weights),
            "weighted_median_gain_over_best_shared": weighted_median(gains, weights),
            "weighted_positive_gain_fraction": weighted_mean(
                (gains > 0.0).astype(np.float64), weights
            ),
            "weighted_mean_oracle_regret": weighted_mean(regrets, weights),
            "weighted_median_oracle_regret": weighted_median(regrets, weights),
            "exact_oracle_action_agreement_fraction": weighted_mean(
                selected_is_empirical_optimal.astype(np.float64), weights
            ),
            "selected_boundary_fraction": weighted_mean(
                selected_boundary.astype(np.float64), weights
            ),
            "unsupported_boundary_fraction": weighted_mean(
                unsupported_boundary.astype(np.float64), weights
            ),
            "supported_boundary_fraction": weighted_mean(
                same_boundary_as_oracle.astype(np.float64), weights
            ),
            "per_joint_state": per_state,
        }
    return {
        "state_count": len(rows),
        "weighted_mean_return_by_delta_k": {
            f"{residual:+.2f}": float(value)
            for residual, value in zip(residual_grid, mean_by_action, strict=True)
        },
        "best_shared_index": shared_index,
        "best_shared_delta_k": float(residual_grid[shared_index]),
        "weighted_mean_best_shared_return": weighted_mean(shared_returns, weights),
        "weighted_mean_oracle_return": weighted_mean(oracle_returns, weights),
        "empirical_oracle_boundary_fraction": weighted_mean(
            oracle_boundary.astype(np.float64), weights
        ),
        "critics": seed_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--critic-reports",
        type=Path,
        nargs=3,
        default=[
            ROOT / "reports" / f"E1_FROZEN_BEHAVIOR_CRITIC_EFFECT_SEED{seed}.json"
            for seed in (4701, 4702, 4703)
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_FROZEN_CRITIC_PAIRED_COUNTERFACTUAL_AUDIT.json"
        ),
    )
    args = parser.parse_args()

    config = V10EnvConfig.from_yaml(args.config)
    replay = load_frozen_behavior_replay(
        args.validation, split="validation", config=config
    )
    arrays = replay.dataset.arrays
    episode_count = len(arrays["episode_episode_ids"])
    scenarios = {
        scenario.scenario_id: scenario
        for scenario in enumerate_replay_scenarios(
            group_ids=tuple(
                int(value) for value in np.unique(arrays["episode_group_ids"])
            ),
            periods_seconds=tuple(
                float(value)
                for value in np.unique(
                    arrays["episode_trajectory_periods_seconds"]
                )
            ),
            seed_namespace=20260805,
        )
    }
    checkpoint_candidates = np.arange(
        int(round(4.0 / config.outer_dt)),
        int(round(20.5 / config.outer_dt)) + 1,
        int(round(0.5 / config.outer_dt)),
        dtype=np.int64,
    )
    checkpoints = np.random.default_rng(20260804).choice(
        checkpoint_candidates, size=episode_count, replace=True
    )
    precheck = checkpoint_precheck(
        config=config,
        arrays=arrays,
        scenarios=scenarios,
        checkpoints=checkpoints,
    )
    precheck_passed = (
        precheck["maximum_compact_observation_absolute_error"] <= 1e-6
        and precheck["gaze_source_mismatch_count"] == 0
        and precheck["gaze_start_mismatch_count"] == 0
    )
    if not precheck_passed:
        report = {
            "project": "V10",
            "scope": "frozen_critic_paired_counterfactual_precheck",
            "optimizer_steps": 0,
            "environment_steps": int(np.sum(checkpoints)),
            "precheck": precheck,
            "all_gates_passed": False,
            "decision": "stop before paired branches and Actor fitting",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2))
        raise SystemExit(2)

    critic_reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.critic_reports
    ]
    seeds = [int(report["seed"]) for report in critic_reports]
    model_paths = [Path(report["critic_model"]) for report in critic_reports]
    models = {
        seed: SAC.load(str(path), device="cpu")
        for seed, path in zip(seeds, model_paths, strict=True)
    }
    contract = ActionContract(config.action_profile)
    residual_grid = np.asarray(contract.calibration_residual_grid, dtype=np.float64)
    normalized_grid = np.asarray(
        [contract.residual_to_normalized([value]) for value in residual_grid],
        dtype=np.float32,
    )
    rows, branch_audit = run_branches(
        config=config,
        arrays=arrays,
        scenarios=scenarios,
        checkpoints=checkpoints,
        models=models,
        normalized_grid=normalized_grid,
        residual_grid=residual_grid,
    )
    outcome = summarize(rows, seeds=seeds, residual_grid=residual_grid)
    oracle_boundary = outcome["empirical_oracle_boundary_fraction"]
    critic_summaries = outcome["critics"]
    gates = {
        "all_checkpoints_reconstructed": precheck_passed,
        "paired_initial_observations_exact": (
            branch_audit["maximum_paired_initial_observation_absolute_error"]
            == 0.0
        ),
        "all_branch_returns_finite": all(
            np.isfinite(list(row["empirical_returns"].values())).all()
            for row in rows
        ),
        "no_branch_numerical_failure": (
            branch_audit["numerical_failure_count"] == 0
            and branch_audit["early_end_count"] == 0
        ),
        "no_branch_robot_force_limit": (
            branch_audit["robot_force_limit_count"] == 0
        ),
        "all_critics_mean_gain_over_shared_positive": all(
            summary["weighted_mean_gain_over_best_shared"] > 0.0
            for summary in critic_summaries.values()
        ),
        "all_critics_median_gain_over_shared_positive": all(
            summary["weighted_median_gain_over_best_shared"] > 0.0
            for summary in critic_summaries.values()
        ),
        "critics_do_not_add_boundary_selection": all(
            summary["selected_boundary_fraction"] <= oracle_boundary + 1e-12
            for summary in critic_summaries.values()
        ),
        "all_selected_boundaries_have_same_state_empirical_support": all(
            summary["unsupported_boundary_fraction"] == 0.0
            for summary in critic_summaries.values()
        ),
        "zero_optimizer_actor_critic_and_online_sac_updates": True,
    }
    environment_steps = int(
        np.sum(checkpoints)
        + np.sum(checkpoints)
        + len(residual_grid)
        * np.sum(config.max_steps - checkpoints)
    )
    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "frozen_critic_same_state_one_step_counterfactual_action_audit",
        "contract": str(
            (
                ROOT
                / "docs"
                / "V10_FROZEN_CRITIC_PAIRED_COUNTERFACTUAL_CONTRACT.md"
            ).resolve()
        ),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "checkpoint_seed": 20260804,
        "checkpoint_range_seconds": [4.0, 20.5],
        "checkpoint_spacing_seconds": 0.5,
        "candidate_action_duration_outer_steps": 1,
        "candidate_action_duration_seconds": config.outer_dt,
        "continuation": "recorded commanded-action sequence to episode boundary",
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "online_sac_steps": 0,
        "environment_steps": environment_steps,
        "precheck": precheck,
        "branch_audit": branch_audit,
        "outcome": outcome,
        "rows": rows,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "decision": (
            "authorize separate Actor effect protocol"
            if all(gates.values())
            else "stop before Actor fitting; Critic action argmax is not validated"
        ),
        "source_hashes": {
            str(args.config.resolve()): sha256(args.config),
            str(args.validation.resolve()): sha256(args.validation),
            **{str(path.resolve()): sha256(path) for path in args.critic_reports},
            **{str(path.resolve()): sha256(path) for path in model_paths},
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "environment_steps": environment_steps,
                "outcome": outcome,
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
