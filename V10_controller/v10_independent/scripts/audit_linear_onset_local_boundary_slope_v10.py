"""Resolve coarse-grid boundary winners with local residual-action slopes.

This diagnostic replays only validation states whose winner in the linear-onset
candidate audit was at the lower or upper action boundary.  It does not train a
policy and does not alter the default reward configuration.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_buffered_tracking_reward_candidate_v10 import (  # noqa: E402
    BUFFER_WINDOW_SECONDS,
    RESPONSE_SECONDS,
    _prepare_rows,
    _replay_state,
    _score_prepared_rows,
)
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.paired_critic_pretraining import (  # noqa: E402
    load_paired_response_dataset,
)


SOURCE_REPORT = (
    ROOT / "reports" / "E1_LINEAR_ONSET_TRACKING_REWARD_CANDIDATE_AUDIT.json"
)
VALIDATION_DATASET = (
    ROOT / "reports" / "E1_TIME_ALIGNED_PAIRED_VALIDATION_10GROUP_DATASET.npz"
)
OUTPUT_REPORT = (
    ROOT / "reports" / "E1_LINEAR_ONSET_LOCAL_BOUNDARY_SLOPE_AUDIT.json"
)
LOWER_GRID = (-0.80, -0.75, -0.70, -0.65, -0.60)
UPPER_GRID = (0.50, 0.625, 0.75, 0.875, 1.00)
MAX_WORKERS = min(8, os.cpu_count() or 1)


def _dataset_checkpoint_map() -> dict[int, dict[str, Any]]:
    dataset = load_paired_response_dataset(VALIDATION_DATASET)
    checkpoints: dict[int, dict[str, Any]] = {}
    for episode_seed in np.unique(dataset.episode_seeds):
        indices = np.flatnonzero(dataset.episode_seeds == episode_seed)
        first = int(indices[0])
        checkpoints[int(episode_seed)] = {
            "stored_observation": dataset.observations[first].tolist(),
            "scenario": dataset.scenario_names[first],
            "simulation_seed": int(dataset.simulation_seeds[first]),
            "checkpoint_seconds": float(dataset.checkpoint_time_seconds[first]),
            "group_index": int(dataset.group_indices[first]),
            "ability": float(dataset.abilities[first]),
            "engagement": float(dataset.engagement_levels[first]),
            "attention": float(dataset.attention_levels[first]),
        }
    return checkpoints


def _tasks(source: dict[str, Any], config: V10EnvConfig) -> list[dict[str, Any]]:
    checkpoints = _dataset_checkpoint_map()
    contract = ActionContract(config.action_profile)
    tasks: list[dict[str, Any]] = []
    for winner in source["validation_winner_rows"]:
        residual = float(winner["residual_action"])
        if np.isclose(residual, -0.80):
            side = "lower"
            grid = LOWER_GRID
        elif np.isclose(residual, 1.00):
            side = "upper"
            grid = UPPER_GRID
        else:
            continue
        episode_seed = int(winner["episode_seed"])
        checkpoint = checkpoints[episode_seed]
        tasks.append(
            {
                "config_path": str(ROOT / "configs" / "v10_default.yaml"),
                "scenario": checkpoint["scenario"],
                "simulation_seed": checkpoint["simulation_seed"],
                "checkpoint_seconds": checkpoint["checkpoint_seconds"],
                "stored_observation": checkpoint["stored_observation"],
                "shared_row": {
                    "split": "validation",
                    "episode_seed": episode_seed,
                    "simulation_seed": checkpoint["simulation_seed"],
                    "group_index": checkpoint["group_index"],
                    "scenario": checkpoint["scenario"],
                    "ability": checkpoint["ability"],
                    "engagement": checkpoint["engagement"],
                    "attention": checkpoint["attention"],
                    "checkpoint_seconds": checkpoint["checkpoint_seconds"],
                    "coarse_boundary_side": side,
                },
                "branches": [
                    {
                        "residual_action": value,
                        "normalized_action": float(
                            contract.residual_to_normalized([value])[0]
                        ),
                        "action_vector": contract.residual_to_normalized(
                            [value]
                        ).tolist(),
                    }
                    for value in grid
                ],
            }
        )
    return tasks


def _replay_tasks(tasks: list[dict[str, Any]]):
    rows: list[dict[str, Any]] = []
    observation_differences: list[float] = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for state_rows, difference in executor.map(_replay_state, tasks):
            rows.extend(state_rows)
            observation_differences.append(difference)
    return rows, observation_differences


def _classify_state(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: row["residual_action"])
    returns = np.asarray([row["macro_return"] for row in ordered])
    residuals = np.asarray([row["residual_action"] for row in ordered])
    winner_index = int(np.argmax(returns))
    winner = ordered[winner_index]
    side = winner["coarse_boundary_side"]
    if side == "lower":
        boundary_index = 0
        adjacent_index = 1
        monotonic_pressure = bool(np.all(np.diff(returns) < 0.0))
    else:
        boundary_index = len(ordered) - 1
        adjacent_index = len(ordered) - 2
        monotonic_pressure = bool(np.all(np.diff(returns) > 0.0))
    boundary_wins = winner_index == boundary_index
    boundary_margin = float(returns[boundary_index] - returns[adjacent_index])
    curve_span = float(np.max(returns) - np.min(returns))
    normalized_boundary_margin = (
        boundary_margin / curve_span if curve_span > 0.0 else 0.0
    )
    return {
        "episode_seed": int(winner["episode_seed"]),
        "group_index": int(winner["group_index"]),
        "scenario": winner["scenario"],
        "ability": float(winner["ability"]),
        "engagement": float(winner["engagement"]),
        "attention": float(winner["attention"]),
        "coarse_boundary_side": side,
        "fine_winner_residual": float(winner["residual_action"]),
        "fine_winner_normalized_action": float(winner["normalized_action"]),
        "fine_boundary_wins": boundary_wins,
        "monotonic_boundary_pressure": monotonic_pressure,
        "boundary_minus_adjacent_return": boundary_margin,
        "local_curve_return_span": curve_span,
        "normalized_boundary_margin": normalized_boundary_margin,
        "curve": [
            {
                "residual_action": float(row["residual_action"]),
                "normalized_action": float(row["normalized_action"]),
                "macro_return": float(row["macro_return"]),
                "mean_error_m": float(row["mean_error_m"]),
                "time_in_tolerance_fraction": float(
                    row["time_in_tolerance_fraction"]
                ),
                "mean_robot_force_n": float(row["mean_robot_force_n"]),
            }
            for row in ordered
        ],
    }


def _summarize(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for value in sorted({record[field] for record in records}):
        selected = [record for record in records if record[field] == value]
        output[str(value)] = {
            "state_count": len(selected),
            "fine_boundary_winner_count": int(
                sum(record["fine_boundary_wins"] for record in selected)
            ),
            "monotonic_boundary_pressure_count": int(
                sum(record["monotonic_boundary_pressure"] for record in selected)
            ),
            "fine_boundary_winner_fraction": float(
                np.mean([record["fine_boundary_wins"] for record in selected])
            ),
            "monotonic_boundary_pressure_fraction": float(
                np.mean(
                    [record["monotonic_boundary_pressure"] for record in selected]
                )
            ),
        }
    return output


def main() -> None:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    config = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    tasks = _tasks(source, config)
    raw_rows, observation_differences = _replay_tasks(tasks)
    window_steps = int(round(BUFFER_WINDOW_SECONDS / config.outer_dt))
    prepared = _prepare_rows(
        raw_rows,
        safe_error_m=float(source["calibration"]["safe_error_m"]),
        window_steps=window_steps,
        discount_gamma=config.reward_discount_gamma,
    )
    scored = _score_prepared_rows(
        prepared,
        buffer_weight=float(
            source["candidate_reward"]["selected_buffer_weight"]
        ),
        coefficient_field="buffer_linear_penalty_coefficient",
    )
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in scored:
        grouped.setdefault(int(row["episode_seed"]), []).append(row)
    records = [_classify_state(rows) for rows in grouped.values()]
    lower = [record for record in records if record["coarse_boundary_side"] == "lower"]
    upper = [record for record in records if record["coarse_boundary_side"] == "upper"]
    fine_boundary_count = int(sum(record["fine_boundary_wins"] for record in records))
    monotonic_count = int(
        sum(record["monotonic_boundary_pressure"] for record in records)
    )
    validation_state_count = int(source["replay"]["state_count"] / 2)
    report = {
        "scope": "linear_onset_candidate_local_boundary_slope_diagnostic",
        "training_started": False,
        "project": "V10",
        "candidate_status": "unnumbered_not_promoted",
        "source_report": str(SOURCE_REPORT.resolve()),
        "source_candidate_id": source["candidate_id"],
        "reward_parameters": {
            "safe_error_m": source["calibration"]["safe_error_m"],
            "buffer_weight": source["candidate_reward"][
                "selected_buffer_weight"
            ],
            "onset_shape": "linear",
        },
        "local_action_grids": {
            "lower_residuals": list(LOWER_GRID),
            "upper_residuals": list(UPPER_GRID),
        },
        "replay": {
            "response_seconds": RESPONSE_SECONDS,
            "coarse_boundary_state_count": len(records),
            "lower_state_count": len(lower),
            "upper_state_count": len(upper),
            "branch_count": len(scored),
            "maximum_checkpoint_observation_difference": max(
                observation_differences,
                default=0.0,
            ),
            "no_force_limit_or_numerical_failure": all(
                not row["robot_force_limited"] and not row["numerical_failure"]
                for row in scored
            ),
        },
        "classification": {
            "coarse_boundary_fraction_over_all_validation_states": float(
                len(records) / validation_state_count
            ),
            "fine_exact_boundary_count": fine_boundary_count,
            "fine_exact_boundary_fraction_over_all_validation_states": float(
                fine_boundary_count / validation_state_count
            ),
            "monotonic_boundary_pressure_count": monotonic_count,
            "monotonic_boundary_pressure_fraction_over_all_validation_states": float(
                monotonic_count / validation_state_count
            ),
            "coarse_boundary_states_reclassified_to_interior_count": int(
                len(records) - fine_boundary_count
            ),
            "coarse_boundary_states_reclassified_to_interior_fraction": float(
                np.mean([not record["fine_boundary_wins"] for record in records])
            ),
            "lower": {
                "fine_boundary_count": int(
                    sum(record["fine_boundary_wins"] for record in lower)
                ),
                "monotonic_pressure_count": int(
                    sum(record["monotonic_boundary_pressure"] for record in lower)
                ),
            },
            "upper": {
                "fine_boundary_count": int(
                    sum(record["fine_boundary_wins"] for record in upper)
                ),
                "monotonic_pressure_count": int(
                    sum(record["monotonic_boundary_pressure"] for record in upper)
                ),
            },
            "boundary_margin_quantiles": {
                "q05_q50_q95": [
                    float(value)
                    for value in np.quantile(
                        [record["boundary_minus_adjacent_return"] for record in records],
                        [0.05, 0.50, 0.95],
                    )
                ],
                "normalized_q05_q50_q95": [
                    float(value)
                    for value in np.quantile(
                        [record["normalized_boundary_margin"] for record in records],
                        [0.05, 0.50, 0.95],
                    )
                ],
            },
        },
        "breakdown": {
            "by_side": _summarize(records, "coarse_boundary_side"),
            "by_ability": _summarize(records, "ability"),
            "by_engagement": _summarize(records, "engagement"),
            "by_attention": _summarize(records, "attention"),
        },
        "records": records,
        "next_step": (
            "separate justified minimum-assistance states from abnormal pressure, "
            "then continue with the gaze-motor causal mechanism; do not train SAC yet"
        ),
    }
    OUTPUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT_REPORT)
    print(json.dumps(report["classification"], indent=2))
    print(json.dumps(report["breakdown"], indent=2))


if __name__ == "__main__":
    main()
