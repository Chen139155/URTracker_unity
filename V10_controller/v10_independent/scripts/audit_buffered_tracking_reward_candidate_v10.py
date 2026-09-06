"""Audit an unnumbered buffered tracking-reward candidate without training.

The plant and patient dynamics are replayed from the current V10 configuration.
Only the reward is rescored.  A 0.5 s rolling RMS tracking error is left
unpenalized in the central safe region, penalized quadratically near the
20 mm tolerance, and penalized more strongly beyond the tolerance.
"""

from __future__ import annotations

import argparse
import copy
from collections import deque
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


CANDIDATE_ID = "unnumbered_buffered_tracking_reward"
BOOTSTRAP_REPETITIONS = 5_000
RESPONSE_SECONDS = 1.5
BUFFER_WINDOW_SECONDS = 0.5
MAX_BUFFER_WEIGHT = 0.70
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


def _rolling_rms(values: list[float], *, window_steps: int) -> np.ndarray:
    window: deque[float] = deque(maxlen=window_steps)
    result = np.empty(len(values), dtype=np.float64)
    squared_sum = 0.0
    for index, value in enumerate(values):
        squared = float(value) ** 2
        if len(window) == window.maxlen:
            squared_sum -= window[0]
        window.append(squared)
        squared_sum += squared
        result[index] = np.sqrt(squared_sum / len(window))
    return result


def _rolling_deviation(values: list[float], *, window_steps: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size < window_steps:
        return np.empty(0, dtype=np.float64)
    deviations: list[float] = []
    for index in range(window_steps - 1, array.size):
        window = array[index - window_steps + 1 : index + 1]
        deviations.append(abs(float(array[index] - np.mean(window))))
    return np.asarray(deviations, dtype=np.float64)


def _replay_branch(
    env: V10AssistEnv,
    action: np.ndarray,
    *,
    repeat_steps: int,
) -> dict[str, Any]:
    branch = copy.deepcopy(env)
    discount = 1.0
    deadband_return = 0.0
    errors: list[float] = []
    robot_forces: list[float] = []
    force_limited = False
    numerical_failure = False
    executed_steps = 0
    for _ in range(repeat_steps):
        _, reward, terminated, truncated, info = branch.step(action)
        deadband_return += discount * float(reward)
        errors.append(float(info["raw_observation"]["e_current_m"]))
        robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
        force_limited = force_limited or bool(info["robot_force_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        discount *= branch.cfg.reward_discount_gamma
        executed_steps += 1
        if terminated or truncated:
            break
    branch.close()
    error_array = np.asarray(errors, dtype=np.float64)
    return {
        "deadband_macro_return": float(deadband_return),
        "error_series_m": errors,
        "mean_error_m": float(np.mean(error_array)),
        "maximum_error_m": float(np.max(error_array)),
        "time_in_tolerance_fraction": float(np.mean(error_array <= 0.02)),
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
    checkpoint_steps = int(round(task["checkpoint_seconds"] / config.outer_dt))
    env = V10AssistEnv(config, seed=simulation_seed)
    observation, _ = env.reset(
        seed=simulation_seed,
        options=scenario.reset_options(),
    )
    zero_action = np.zeros(env.action_contract.dimension, dtype=np.float32)
    for _ in range(checkpoint_steps):
        observation, _, terminated, truncated, _ = env.step(zero_action)
        if terminated or truncated:
            env.close()
            raise RuntimeError("replay warmup ended before checkpoint")
    observation_difference = float(
        np.max(np.abs(observation - np.asarray(task["stored_observation"])))
    )
    rows: list[dict[str, Any]] = []
    for branch_data in task["branches"]:
        result = _replay_branch(
            env,
            np.asarray(branch_data["action_vector"], dtype=np.float32),
            repeat_steps=repeat_steps,
        )
        rows.append(
            {
                **task["shared_row"],
                "residual_action": branch_data["residual_action"],
                "normalized_action": branch_data["normalized_action"],
                **result,
            }
        )
    env.close()
    return rows, observation_difference


def _replay_dataset(split: str, path: Path):
    dataset = load_paired_response_dataset(path)
    tasks: list[dict[str, Any]] = []
    for episode_seed in np.unique(dataset.episode_seeds):
        indices = np.flatnonzero(dataset.episode_seeds == episode_seed)
        first = int(indices[0])
        tasks.append(
            {
                "config_path": str(ROOT / "configs" / "v10_default.yaml"),
                "scenario": dataset.scenario_names[first],
                "simulation_seed": int(dataset.simulation_seeds[first]),
                "checkpoint_seconds": float(dataset.checkpoint_time_seconds[first]),
                "stored_observation": dataset.observations[first].tolist(),
                "shared_row": {
                    "split": split,
                    "episode_seed": int(episode_seed),
                    "simulation_seed": int(dataset.simulation_seeds[first]),
                    "group_index": int(dataset.group_indices[first]),
                    "scenario": dataset.scenario_names[first],
                    "ability": float(dataset.abilities[first]),
                    "engagement": float(dataset.engagement_levels[first]),
                    "attention": float(dataset.attention_levels[first]),
                    "checkpoint_seconds": float(
                        dataset.checkpoint_time_seconds[first]
                    ),
                },
                "branches": [
                    {
                        "residual_action": float(dataset.residual_actions[index]),
                        "normalized_action": float(
                            dataset.normalized_actions[index, 0]
                        ),
                        "action_vector": dataset.normalized_actions[index].tolist(),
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
    return rows, max(differences, default=0.0)


def _calibrate_safe_error(rows: list[dict[str, Any]], *, window_steps: int):
    calibration_rows = [
        row
        for row in rows
        if row["split"] == "train"
        and np.isclose(row["ability"], 0.80)
        and np.isclose(row["engagement"], 0.95)
        and np.isclose(row["attention"], 0.90)
        and np.isclose(row["residual_action"], 0.0)
    ]
    deviations = np.concatenate(
        [
            _rolling_deviation(
                row["error_series_m"],
                window_steps=window_steps,
            )
            for row in calibration_rows
        ]
    )
    if deviations.size == 0:
        raise RuntimeError("no high-capability calibration samples were found")
    natural_margin = float(np.quantile(deviations, 0.95))
    tolerance = 0.02
    safe_error = tolerance - natural_margin
    if not 0.0 < safe_error < tolerance:
        raise RuntimeError("calibrated safe error is outside the valid interval")
    return safe_error, natural_margin, len(calibration_rows), int(deviations.size)


def _prepare_rows(
    rows: list[dict[str, Any]],
    *,
    safe_error_m: float,
    window_steps: int,
    discount_gamma: float,
) -> list[dict[str, Any]]:
    denominator = 0.02 - safe_error_m
    scored: list[dict[str, Any]] = []
    for row in rows:
        rolling_error = _rolling_rms(
            row["error_series_m"],
            window_steps=window_steps,
        )
        hinge = np.maximum(rolling_error - safe_error_m, 0.0) / denominator
        discounts = discount_gamma ** np.arange(rolling_error.size)
        linear_coefficient = float(np.sum(discounts * hinge))
        quadratic_coefficient = float(np.sum(discounts * hinge**2))
        scored.append(
            {
                **{key: value for key, value in row.items() if key != "error_series_m"},
                "buffer_linear_penalty_coefficient": linear_coefficient,
                "buffer_quadratic_penalty_coefficient": quadratic_coefficient,
            }
        )
    return scored


def _score_prepared_rows(
    rows: list[dict[str, Any]],
    *,
    buffer_weight: float,
    coefficient_field: str,
) -> list[dict[str, Any]]:
    return [
        {
            **row,
            "macro_return": float(
                row["deadband_macro_return"]
                - buffer_weight * row[coefficient_field]
            ),
        }
        for row in rows
    ]


def _winner_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    winners: list[dict[str, Any]] = []
    keys = sorted({(row["split"], row["episode_seed"]) for row in rows})
    for split, episode_seed in keys:
        candidates = [
            row
            for row in rows
            if row["split"] == split and row["episode_seed"] == episode_seed
        ]
        winners.append(dict(max(candidates, key=lambda row: row["macro_return"])))
    return winners


def _paired_differences(
    winners: list[dict[str, Any]],
    *,
    selector: Callable[[dict[str, Any]], bool],
    field: str,
    low_value: float,
    high_value: float,
) -> np.ndarray:
    selected = [row for row in winners if selector(row)]
    pair_fields = ["split", "group_index"]
    for candidate in ("ability", "engagement", "attention"):
        if candidate != field:
            pair_fields.append(candidate)
    groups: dict[tuple[Any, ...], dict[float, float]] = {}
    for row in selected:
        key = tuple(row[item] for item in pair_fields)
        groups.setdefault(key, {})[round(float(row[field]), 6)] = float(
            row["residual_action"]
        )
    low = round(low_value, 6)
    high = round(high_value, 6)
    return np.asarray(
        [
            values[low] - values[high]
            for values in groups.values()
            if low in values and high in values
        ],
        dtype=np.float64,
    )


def _effects(winners: list[dict[str, Any]], *, with_intervals: bool):
    specifications = {
        "ability_low_minus_high": (
            lambda row: True,
            "ability",
            0.20,
            0.80,
            20260831,
        ),
        "capable_engagement_low_minus_high": (
            lambda row: row["ability"] > 0.20 and row["attention"] > 0.20,
            "engagement",
            0.50,
            0.95,
            20260832,
        ),
        "capable_attention_low_minus_high": (
            lambda row: row["ability"] > 0.20,
            "attention",
            0.20,
            0.90,
            20260833,
        ),
    }
    output: dict[str, Any] = {}
    for name, (selector, field, low, high, seed) in specifications.items():
        differences = _paired_differences(
            winners,
            selector=selector,
            field=field,
            low_value=low,
            high_value=high,
        )
        item = {
            "matched_pair_count": int(differences.size),
            "mean_low_minus_high_residual": float(np.mean(differences)),
            "negative_fraction": float(np.mean(differences < 0.0)),
            "positive_fraction": float(np.mean(differences > 0.0)),
        }
        if with_intervals:
            item["pair_bootstrap_95_interval"] = _bootstrap_mean_interval(
                differences,
                seed=seed,
            )
            item["group_differences"] = differences.tolist()
        output[name] = item
    return output


def _candidate_weights(
    rows: list[dict[str, Any]],
    *,
    coefficient_field: str,
) -> list[float]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["split"], row["episode_seed"]), []).append(row)
    crossings = {0.0, MAX_BUFFER_WEIGHT}
    for branches in grouped.values():
        for left_index, left in enumerate(branches):
            for right in branches[left_index + 1 :]:
                denominator = (
                    left[coefficient_field]
                    - right[coefficient_field]
                )
                if abs(denominator) <= 1.0e-12:
                    continue
                crossing = (
                    left["deadband_macro_return"]
                    - right["deadband_macro_return"]
                ) / denominator
                if 0.0 < crossing < MAX_BUFFER_WEIGHT:
                    crossings.add(float(crossing))
    ordered = sorted(crossings)
    midpoints = [
        0.5 * (left + right)
        for left, right in zip(ordered[:-1], ordered[1:])
        if right - left > 1.0e-10
    ]
    return sorted(set(ordered + midpoints))


def _select_weight(
    rows: list[dict[str, Any]],
    *,
    coefficient_field: str,
):
    summaries: list[dict[str, Any]] = []
    for weight in _candidate_weights(
        rows,
        coefficient_field=coefficient_field,
    ):
        scored = _score_prepared_rows(
            rows,
            buffer_weight=weight,
            coefficient_field=coefficient_field,
        )
        winners = _winner_rows(scored)
        effects = _effects(winners, with_intervals=False)
        directions = {
            "ability": effects["ability_low_minus_high"]
            ["mean_low_minus_high_residual"]
            > 0.0,
            "engagement": effects["capable_engagement_low_minus_high"]
            ["mean_low_minus_high_residual"]
            < 0.0,
            "attention": effects["capable_attention_low_minus_high"]
            ["mean_low_minus_high_residual"]
            < 0.0,
        }
        summaries.append(
            {
                "weight": float(weight),
                "effects": effects,
                "directions": directions,
                "all_directions_correct": bool(all(directions.values())),
                "winner_boundary_fraction": float(
                    np.mean(
                        np.abs(
                            [row["normalized_action"] for row in winners]
                        )
                        > 0.99
                    )
                ),
            }
        )
    feasible = [item for item in summaries if item["all_directions_correct"]]
    eligible = feasible or [
        item
        for item in summaries
        if item["directions"]["ability"] and item["directions"]["engagement"]
    ]
    if not eligible:
        eligible = summaries
    selected = min(
        eligible,
        key=lambda item: (
            0 if item["all_directions_correct"] else 1,
            item["winner_boundary_fraction"],
            item["weight"],
        ),
    )
    return selected, summaries, bool(feasible)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shape",
        choices=("quadratic", "linear"),
        default="quadratic",
    )
    parser.add_argument("--safe-error-m", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config_path = ROOT / "configs" / "v10_default.yaml"
    config = replace(
        V10EnvConfig.from_yaml(config_path),
        reward_tracking_within_tolerance_weight=0.0,
    )
    window_steps = int(round(BUFFER_WINDOW_SECONDS / config.outer_dt))
    all_rows: list[dict[str, Any]] = []
    observation_differences: dict[str, float] = {}
    for split, path in DATASETS.items():
        rows, difference = _replay_dataset(split, path)
        all_rows.extend(rows)
        observation_differences[split] = difference

    calibrated_safe_error, calibrated_margin, calibration_rows, calibration_samples = (
        _calibrate_safe_error(all_rows, window_steps=window_steps)
    )
    safe_error = (
        calibrated_safe_error
        if args.safe_error_m is None
        else float(args.safe_error_m)
    )
    if not 0.0 < safe_error < 0.02:
        raise ValueError("safe-error-m must lie strictly between 0 and 0.02")
    natural_margin = 0.02 - safe_error
    coefficient_field = (
        "buffer_linear_penalty_coefficient"
        if args.shape == "linear"
        else "buffer_quadratic_penalty_coefficient"
    )
    prepared_rows = _prepare_rows(
        all_rows,
        safe_error_m=safe_error,
        window_steps=window_steps,
        discount_gamma=config.reward_discount_gamma,
    )
    train_rows = [row for row in prepared_rows if row["split"] == "train"]
    selected, selection_summaries, feasible_interval_exists = _select_weight(
        train_rows,
        coefficient_field=coefficient_field,
    )
    selected_weight = float(selected["weight"])
    scored_rows = _score_prepared_rows(
        prepared_rows,
        buffer_weight=selected_weight,
        coefficient_field=coefficient_field,
    )
    winners = _winner_rows(scored_rows)
    validation_winners = [row for row in winners if row["split"] == "validation"]
    validation_effects = _effects(validation_winners, with_intervals=True)
    deadband_rows = _score_prepared_rows(
        prepared_rows,
        buffer_weight=0.0,
        coefficient_field=coefficient_field,
    )
    deadband_winners = _winner_rows(deadband_rows)
    candidate_boundary_fraction = float(
        np.mean(
            np.abs([row["normalized_action"] for row in validation_winners])
            > 0.99
        )
    )
    deadband_boundary_fraction = float(
        np.mean(
            np.abs(
                [
                    row["normalized_action"]
                    for row in deadband_winners
                    if row["split"] == "validation"
                ]
            )
            > 0.99
        )
    )
    gates = {
        "candidate_weight_exists_on_training_split": feasible_interval_exists,
        "every_branch_completes_registered_horizon": all(
            row["executed_steps"]
            == int(round(RESPONSE_SECONDS / config.outer_dt))
            for row in all_rows
        ),
        "no_force_limit_or_numerical_failure": all(
            not row["robot_force_limited"] and not row["numerical_failure"]
            for row in all_rows
        ),
        "validation_low_ability_selects_more_assistance": (
            validation_effects["ability_low_minus_high"]
            ["pair_bootstrap_95_interval"][0]
            > 0.0
        ),
        "validation_capable_low_engagement_selects_less_assistance": (
            validation_effects["capable_engagement_low_minus_high"]
            ["pair_bootstrap_95_interval"][1]
            < 0.0
        ),
        "validation_capable_low_attention_selects_less_assistance": (
            validation_effects["capable_attention_low_minus_high"]
            ["pair_bootstrap_95_interval"][1]
            < 0.0
        ),
        "validation_boundary_fraction_improves_over_deadband": (
            candidate_boundary_fraction < deadband_boundary_fraction
        ),
    }
    report = {
        "scope": "current_mechanics_paired_fixed_action_buffered_reward_audit",
        "training_started": False,
        "project": "V10",
        "candidate_id": f"{CANDIDATE_ID}_{args.shape}_onset",
        "candidate_status": "unnumbered_not_promoted",
        "config_source": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "dataset_sources": {
            split: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for split, path in DATASETS.items()
        },
        "calibration": {
            "split": "train",
            "state": "ability_high__engagement_high__attention_high",
            "fixed_residual_action": 0.0,
            "window_seconds": BUFFER_WINDOW_SECONDS,
            "window_steps": window_steps,
            "natural_fluctuation_definition": (
                "absolute current error minus its rolling-window mean"
            ),
            "natural_fluctuation_95_quantile_m": natural_margin,
            "safe_error_m": safe_error,
            "safe_error_source": (
                "calibrated in this run"
                if args.safe_error_m is None
                else "fixed command-line input from the preceding candidate audit"
            ),
            "independently_recalibrated_safe_error_m": calibrated_safe_error,
            "independently_recalibrated_natural_margin_m": calibrated_margin,
            "trajectory_tolerance_m": 0.02,
            "calibration_branch_count": calibration_rows,
            "calibration_sample_count": calibration_samples,
        },
        "candidate_reward": {
            "tracking_buffer": (
                "-w_buffer * (max(rolling_rms_error-safe_error,0) / "
                f"(tolerance-safe_error))^{1 if args.shape == 'linear' else 2}"
            ),
            "onset_shape": args.shape,
            "coefficient_field": coefficient_field,
            "tracking_excess": "unchanged current quadratic excess penalty",
            "robot_contribution": "unchanged executed-force quadratic penalty",
            "action_smoothness": "unchanged L1 action-change penalty",
            "selected_buffer_weight": selected_weight,
            "maximum_admissible_buffer_weight": MAX_BUFFER_WEIGHT,
            "selection_method": (
                "exact action-return crossing intervals on the train split; "
                "no SAC and no uniform weight grid"
            ),
        },
        "selection": {
            "feasible_all_direction_interval_exists": feasible_interval_exists,
            "selected_training_summary": selected,
            "candidate_interval_count": len(selection_summaries),
            "summaries": selection_summaries,
        },
        "replay": {
            "response_seconds": RESPONSE_SECONDS,
            "branch_count": len(scored_rows),
            "state_count": len(winners),
            "parallel_worker_count": MAX_WORKERS,
            "maximum_checkpoint_observation_difference_by_split": (
                observation_differences
            ),
        },
        "validation_factor_effects": validation_effects,
        "validation_boundary": {
            "candidate_fraction": candidate_boundary_fraction,
            "deadband_fraction": deadband_boundary_fraction,
        },
        "winner_residual_distribution": {
            str(value): int(
                np.sum(
                    np.isclose(
                        [row["residual_action"] for row in validation_winners],
                        value,
                    )
                )
            )
            for value in sorted(
                {row["residual_action"] for row in validation_winners}
            )
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "validation_winner_rows": validation_winners,
        "next_step": (
            "eligible for registered SAC training"
            if all(gates.values())
            else "stop before SAC; diagnose the failed reward or gaze-mechanics gate"
        ),
    }
    output = args.output or (
        ROOT
        / "reports"
        / "E1_BUFFERED_TRACKING_REWARD_CANDIDATE_AUDIT.json"
    )
    if not output.is_absolute():
        output = ROOT / output
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps(report["calibration"], indent=2))
    print(json.dumps(report["candidate_reward"], indent=2))
    print(json.dumps(validation_effects, indent=2))
    print(json.dumps(report["validation_boundary"], indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
