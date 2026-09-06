"""Replay existing paired branches under the simplified deadband reward."""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_policy.paired_critic_pretraining import (  # noqa: E402
    load_paired_response_dataset,
)
from v10_policy.scenarios import (  # noqa: E402
    ability_engagement_attention_factorial_scenarios,
)


CONFIG_REVISION = "V10-R20260802-04"
BOOTSTRAP_REPETITIONS = 5_000
RESPONSE_SECONDS = 1.5
DATASETS = {
    "train": ROOT
    / "reports"
    / "E1_TIME_ALIGNED_PAIRED_TRAIN_10GROUP_DATASET.npz",
    "validation": ROOT
    / "reports"
    / "E1_TIME_ALIGNED_PAIRED_VALIDATION_10GROUP_DATASET.npz",
}
MAX_WORKERS = min(8, os.cpu_count() or 1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _bootstrap_mean_interval(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def _replay_branch(
    env: V10AssistEnv,
    action: np.ndarray,
    *,
    repeat_steps: int,
) -> dict[str, Any]:
    branch = copy.deepcopy(env)
    discount = 1.0
    total = 0.0
    tracking = 0.0
    robot = 0.0
    smoothness = 0.0
    errors: list[float] = []
    robot_forces: list[float] = []
    force_limited = False
    numerical_failure = False
    executed_steps = 0
    for _ in range(repeat_steps):
        _, reward, terminated, truncated, info = branch.step(action)
        total += discount * float(reward)
        tracking += discount * float(info["r_tracking"])
        robot += discount * float(info["r_robot_contribution"])
        smoothness += discount * float(info["r_action_smoothness"])
        errors.append(float(info["raw_observation"]["e_current_m"]))
        robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
        force_limited = force_limited or bool(info["robot_force_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        discount *= branch.cfg.reward_discount_gamma
        executed_steps += 1
        if terminated or truncated:
            break
    branch.close()
    return {
        "macro_return": float(total),
        "discounted_tracking": float(tracking),
        "discounted_robot_contribution": float(robot),
        "discounted_action_smoothness": float(smoothness),
        "mean_error_m": float(np.mean(errors)),
        "maximum_error_m": float(np.max(errors)),
        "time_in_tolerance_fraction": float(
            np.mean(np.asarray(errors) <= 0.02)
        ),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "executed_steps": executed_steps,
        "robot_force_limited": force_limited,
        "numerical_failure": numerical_failure,
    }


def _replay_state(task: dict[str, Any]):
    config = replace(
        V10EnvConfig.from_yaml(task["config_path"]),
        reward_tracking_within_tolerance_weight=0.0,
    )
    scenarios = {
        scenario.name: scenario
        for scenario in ability_engagement_attention_factorial_scenarios()
    }
    repeat_steps = int(round(RESPONSE_SECONDS / config.outer_dt))
    scenario = scenarios[task["scenario"]]
    simulation_seed = int(task["simulation_seed"])
    checkpoint_seconds = float(task["checkpoint_seconds"])
    checkpoint_steps = int(round(checkpoint_seconds / config.outer_dt))
    env = V10AssistEnv(config, seed=simulation_seed)
    observation, info = env.reset(
        seed=simulation_seed,
        options=scenario.reset_options(),
    )
    zero_action = np.zeros(env.action_contract.dimension, dtype=np.float32)
    for _ in range(checkpoint_steps):
        observation, _, terminated, truncated, info = env.step(zero_action)
        if terminated or truncated:
            env.close()
            raise RuntimeError("replay warmup ended before checkpoint")
    difference = float(
        np.max(np.abs(observation - np.asarray(task["stored_observation"])))
    )
    rows: list[dict[str, Any]] = []
    for branch_data in task["branches"]:
        branch_result = _replay_branch(
            env,
            np.asarray(branch_data["action_vector"], dtype=np.float32),
            repeat_steps=repeat_steps,
        )
        row_branch_data = {
            key: value
            for key, value in branch_data.items()
            if key != "action_vector"
        }
        rows.append(
            {**task["shared_row"], **row_branch_data, **branch_result}
        )
    env.close()
    return rows, difference


def _replay_dataset(split: str, path: Path, config: V10EnvConfig):
    dataset = load_paired_response_dataset(path)
    tasks: list[dict[str, Any]] = []
    for episode_seed in np.unique(dataset.episode_seeds):
        indices = np.flatnonzero(dataset.episode_seeds == episode_seed)
        first = int(indices[0])
        scenario_name = dataset.scenario_names[first]
        simulation_seed = int(dataset.simulation_seeds[first])
        checkpoint_seconds = float(dataset.checkpoint_time_seconds[first])
        tasks.append(
            {
                "config_path": str((ROOT / "configs" / "v10_default.yaml")),
                "scenario": scenario_name,
                "simulation_seed": simulation_seed,
                "checkpoint_seconds": checkpoint_seconds,
                "stored_observation": dataset.observations[first].tolist(),
                "shared_row": {
                    "split": split,
                    "episode_seed": int(episode_seed),
                    "simulation_seed": simulation_seed,
                    "group_index": int(dataset.group_indices[first]),
                    "scenario": scenario_name,
                    "ability": float(dataset.abilities[first]),
                    "engagement": float(dataset.engagement_levels[first]),
                    "attention": float(dataset.attention_levels[first]),
                    "checkpoint_seconds": checkpoint_seconds,
                },
                "branches": [
                    {
                        "residual_action": float(dataset.residual_actions[index]),
                        "normalized_action": float(
                            dataset.normalized_actions[index, 0]
                        ),
                        "action_vector": dataset.normalized_actions[index].tolist(),
                        "historical_macro_return": float(
                            dataset.macro_returns[index]
                        ),
                    }
                    for index in indices
                ],
            }
        )
    rows: list[dict[str, Any]] = []
    differences: list[float] = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for state_rows, difference in executor.map(_replay_state, tasks):
            rows.extend(state_rows)
            differences.append(difference)
    maximum_observation_difference = max(differences, default=0.0)
    return rows, maximum_observation_difference


def _winner_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    winners: list[dict[str, Any]] = []
    keys = sorted({(row["split"], row["episode_seed"]) for row in rows})
    for split, episode_seed in keys:
        candidates = [
            row
            for row in rows
            if row["split"] == split and row["episode_seed"] == episode_seed
        ]
        winner = max(candidates, key=lambda row: row["macro_return"])
        winners.append(dict(winner))
    return winners


def _factor_effect(
    winners: list[dict[str, Any]],
    *,
    selector: Callable[[dict[str, Any]], bool],
    low_field: str,
    low_value: float,
    high_value: float,
    seed: int,
) -> dict[str, Any]:
    selected = [row for row in winners if selector(row)]
    pair_fields = ["split", "group_index"]
    if low_field != "ability":
        pair_fields.append("ability")
    if low_field != "engagement":
        pair_fields.append("engagement")
    if low_field != "attention":
        pair_fields.append("attention")
    groups: dict[tuple[Any, ...], dict[float, float]] = {}
    for row in selected:
        key = tuple(row[field] for field in pair_fields)
        level = round(float(row[low_field]), 6)
        groups.setdefault(key, {})[level] = float(
            row["residual_action"]
        )
    low_level = round(float(low_value), 6)
    high_level = round(float(high_value), 6)
    differences = np.asarray(
        [
            values[low_level] - values[high_level]
            for values in groups.values()
            if low_level in values and high_level in values
        ],
        dtype=np.float64,
    )
    if differences.size == 0:
        raise RuntimeError(f"no matched pairs for {low_field}")
    return {
        "matched_pair_count": int(differences.size),
        "mean_low_minus_high_residual": float(np.mean(differences)),
        "pair_bootstrap_95_interval": _bootstrap_mean_interval(
            differences,
            seed=seed,
        ),
        "negative_fraction": float(np.mean(differences < 0.0)),
        "positive_fraction": float(np.mean(differences > 0.0)),
        "group_differences": differences.tolist(),
    }


def main() -> None:
    config_path = ROOT / "configs" / "v10_default.yaml"
    config = replace(
        V10EnvConfig.from_yaml(config_path),
        reward_tracking_within_tolerance_weight=0.0,
    )
    all_rows: list[dict[str, Any]] = []
    observation_differences: dict[str, float] = {}
    for split, path in DATASETS.items():
        rows, difference = _replay_dataset(split, path, config)
        all_rows.extend(rows)
        observation_differences[split] = difference
    winners = _winner_rows(all_rows)
    low_ability = 0.20
    high_ability = 0.80
    low_engagement = 0.50
    high_engagement = 0.95
    low_attention = 0.20
    high_attention = 0.90
    effects = {
        "ability_low_minus_high": _factor_effect(
            winners,
            selector=lambda row: True,
            low_field="ability",
            low_value=low_ability,
            high_value=high_ability,
            seed=20260821,
        ),
        "capable_engagement_low_minus_high": _factor_effect(
            winners,
            selector=lambda row: (
                row["ability"] > low_ability
                and row["attention"] > low_attention
            ),
            low_field="engagement",
            low_value=low_engagement,
            high_value=high_engagement,
            seed=20260822,
        ),
        "capable_attention_low_minus_high": _factor_effect(
            winners,
            selector=lambda row: row["ability"] > low_ability,
            low_field="attention",
            low_value=low_attention,
            high_value=high_attention,
            seed=20260823,
        ),
    }
    gates = {
        "stored_checkpoints_replay_exactly": max(
            observation_differences.values()
        ) <= 1.0e-7,
        "every_branch_completes_registered_horizon": all(
            row["executed_steps"] == int(round(RESPONSE_SECONDS / config.outer_dt))
            for row in all_rows
        ),
        "no_force_limit_or_numerical_failure": all(
            not row["robot_force_limited"] and not row["numerical_failure"]
            for row in all_rows
        ),
        "low_ability_selects_more_assistance": (
            effects["ability_low_minus_high"]["pair_bootstrap_95_interval"][0]
            > 0.0
        ),
        "capable_low_engagement_selects_less_assistance": (
            effects["capable_engagement_low_minus_high"]
            ["pair_bootstrap_95_interval"][1]
            < 0.0
        ),
        "capable_low_attention_selects_less_assistance": (
            effects["capable_attention_low_minus_high"]
            ["pair_bootstrap_95_interval"][1]
            < 0.0
        ),
    }
    report = {
        "scope": "existing_time_aligned_seven_action_deadband_reward_replay",
        "training_started": False,
        "project": "V10",
        "configuration_revision": CONFIG_REVISION,
        "config_source": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "candidate_override": {
            "reward_tracking_within_tolerance_weight": 0.0,
        },
        "dataset_sources": {
            split: {
                "path": str(path.resolve()),
                "sha256": _sha256(path),
            }
            for split, path in DATASETS.items()
        },
        "reward_contract": {
            "tracking_tolerance_m": 0.02,
            "tracking_inside_tolerance_weight": (
                config.reward_tracking_within_tolerance_weight
            ),
            "tracking_excess_weight": config.reward_tracking_excess_weight,
            "robot_contribution_weight": (
                config.reward_robot_contribution_weight
            ),
            "robot_force_scale_n": config.reward_robot_force_scale_n,
            "action_smoothness_weight": (
                config.reward_action_smoothness_weight
            ),
        },
        "replay": {
            "response_seconds": RESPONSE_SECONDS,
            "micro_discount_gamma": config.reward_discount_gamma,
            "branch_count": len(all_rows),
            "state_count": len(winners),
            "parallel_worker_count": MAX_WORKERS,
            "maximum_checkpoint_observation_difference_by_split": (
                observation_differences
            ),
        },
        "factor_effects": effects,
        "winner_boundary_fraction": float(
            np.mean(np.abs([row["normalized_action"] for row in winners]) > 0.99)
        ),
        "winner_residual_distribution": {
            str(value): int(
                np.sum(
                    np.isclose(
                        [row["residual_action"] for row in winners],
                        value,
                    )
                )
            )
            for value in sorted({row["residual_action"] for row in all_rows})
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "winner_rows": winners,
        "rows": all_rows,
        "next_step": (
            "eligible for critic/actor training registration"
            if all(gates.values())
            else "stop before critic fitting, actor fitting, or online SAC"
        ),
    }
    output = ROOT / "reports" / "E1_DEADBAND_REWARD_PAIRED_REPLAY_AUDIT.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps(effects, indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
