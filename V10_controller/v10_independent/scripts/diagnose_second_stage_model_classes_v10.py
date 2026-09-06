"""Diagnose model class and feature-view limits on frozen second-stage data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.second_stage_dataset import (  # noqa: E402
    SecondStageResponseDataset,
    load_second_stage_response_dataset,
)


TRAIN = ROOT / "reports" / "E1_SECOND_STAGE_HELD_OUT_TRAIN_4GROUP_DATASET.npz"
VALIDATION = (
    ROOT / "reports" / "E1_SECOND_STAGE_HELD_OUT_VALIDATION_2GROUP_DATASET.npz"
)
OBSERVABILITY = ROOT / "reports" / "E1_SECOND_STAGE_OBSERVABILITY_AUDIT.json"
OUTPUT = ROOT / "reports" / "E1_SECOND_STAGE_FROZEN_MODEL_CLASS_DIAGNOSTIC.json"
GRID = np.asarray([-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.00])
COMPARISON_RANGE_M = 0.050


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rank_correlation(measured: np.ndarray, predicted: np.ndarray) -> float:
    measured_rank = np.argsort(np.argsort(measured)).astype(np.float64)
    predicted_rank = np.argsort(np.argsort(predicted)).astype(np.float64)
    return float(np.corrcoef(measured_rank, predicted_rank)[0, 1])


def _state_table(dataset: SecondStageResponseDataset) -> dict:
    rows = []
    for state_id in np.unique(dataset.state_ids):
        indices = np.flatnonzero(dataset.state_ids == state_id)
        indices = indices[np.argsort(dataset.residual_actions[indices])]
        if not np.allclose(dataset.residual_actions[indices], GRID):
            raise ValueError("state action grid differs from registered grid")
        first = int(indices[0])
        rows.append(
            {
                "state_id": int(state_id),
                "pair_id": int(dataset.pair_ids[first]),
                "observation": dataset.observations[first].astype(np.float64),
                "returns": dataset.discounted_returns[indices].astype(np.float64),
                "maximum_errors_m": dataset.maximum_tracking_errors_m[indices].astype(
                    np.float64
                ),
                "robot_force_limited": dataset.robot_force_limited[indices],
                "numerical_failure": dataset.numerical_failure[indices],
                "profile": str(dataset.profile_names[first]),
                "ability": float(dataset.abilities[first]),
                "low_recruitment_fraction": float(
                    dataset.low_recruitment_fractions[first]
                ),
                "initial_phase_rad": float(dataset.initial_phases_rad[first]),
                "group_index": int(dataset.group_indices[first]),
            }
        )
    return {
        "rows": rows,
        "observations": np.stack([row["observation"] for row in rows]),
        "returns": np.stack([row["returns"] for row in rows]),
    }


def _one_nearest_neighbour_curves(
    train: dict,
    validation: dict,
    feature_indices: np.ndarray,
) -> np.ndarray:
    train_x = train["observations"][:, feature_indices]
    validation_x = validation["observations"][:, feature_indices]
    mean = np.mean(train_x, axis=0)
    scale = np.std(train_x, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    train_z = (train_x - mean) / scale
    validation_z = (validation_x - mean) / scale
    predictions = []
    for row in validation_z:
        nearest = int(np.argmin(np.sum((train_z - row) ** 2, axis=1)))
        predictions.append(train["returns"][nearest])
    return np.stack(predictions)


def _affine_action_curves(
    train: dict,
    validation: dict,
    feature_indices: np.ndarray,
) -> np.ndarray:
    train_x = train["observations"][:, feature_indices]
    validation_x = validation["observations"][:, feature_indices]
    mean = np.mean(train_x, axis=0)
    scale = np.std(train_x, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    train_design = np.column_stack(
        [np.ones(len(train_x)), (train_x - mean) / scale]
    )
    validation_design = np.column_stack(
        [np.ones(len(validation_x)), (validation_x - mean) / scale]
    )
    coefficients, _, _, _ = np.linalg.lstsq(
        train_design,
        train["returns"],
        rcond=None,
    )
    return validation_design @ coefficients


def _evaluate(table: dict, predicted_curves: np.ndarray) -> dict:
    rows = table["rows"]
    measured = table["returns"]
    if predicted_curves.shape != measured.shape:
        raise ValueError("predicted curves must align with validation states")
    selected_actions = np.argmax(predicted_curves, axis=1)
    oracle_actions = np.argmax(measured, axis=1)
    correlations = np.asarray(
        [
            _rank_correlation(measured[index], predicted_curves[index])
            for index in range(len(rows))
        ]
    )
    pair_rows = []
    for pair_id in sorted(set(row["pair_id"] for row in rows)):
        state_indices = [
            index for index, row in enumerate(rows) if row["pair_id"] == pair_id
        ]
        if len(state_indices) != 2:
            raise ValueError("each response pair must contain two states")
        conditional_value = float(
            np.mean(
                [
                    measured[index, selected_actions[index]]
                    for index in state_indices
                ]
            )
        )
        shared_curve = np.mean(measured[state_indices], axis=0)
        shared_value = float(np.max(shared_curve))
        first = rows[state_indices[0]]
        pair_rows.append(
            {
                "pair_id": pair_id,
                "ability": first["ability"],
                "low_recruitment_fraction": first[
                    "low_recruitment_fraction"
                ],
                "initial_phase_rad": first["initial_phase_rad"],
                "group_index": first["group_index"],
                "measured_conditional_value": conditional_value,
                "best_measured_shared_value": shared_value,
                "measured_gain": conditional_value - shared_value,
                "selected_delta_k_by_profile": {
                    rows[index]["profile"]: float(GRID[selected_actions[index]])
                    for index in state_indices
                },
            }
        )
    gains = np.asarray([row["measured_gain"] for row in pair_rows])
    selected_residuals = GRID[selected_actions]
    oracle_residuals = GRID[oracle_actions]
    selected_boundary = np.isclose(selected_residuals, GRID[0]) | np.isclose(
        selected_residuals, GRID[-1]
    )
    oracle_boundary = np.isclose(oracle_residuals, GRID[0]) | np.isclose(
        oracle_residuals, GRID[-1]
    )
    selected_safe = np.asarray(
        [
            rows[index]["maximum_errors_m"][selected_actions[index]]
            <= COMPARISON_RANGE_M
            for index in range(len(rows))
        ]
    )
    selected_force_limited = np.asarray(
        [
            rows[index]["robot_force_limited"][selected_actions[index]]
            for index in range(len(rows))
        ]
    )
    selected_numerical_failure = np.asarray(
        [
            rows[index]["numerical_failure"][selected_actions[index]]
            for index in range(len(rows))
        ]
    )
    by_ability = {}
    for ability in sorted(set(row["ability"] for row in pair_rows)):
        subset = [row for row in pair_rows if np.isclose(row["ability"], ability)]
        values = np.asarray([row["measured_gain"] for row in subset])
        by_ability[str(ability)] = {
            "pair_count": len(subset),
            "mean_measured_gain": float(np.mean(values)),
            "median_measured_gain": float(np.median(values)),
            "positive_fraction": float(np.mean(values > 0.0)),
        }
    summary = {
        "within_state_rank_correlation": {
            "minimum": float(np.min(correlations)),
            "median": float(np.median(correlations)),
            "mean": float(np.mean(correlations)),
            "maximum": float(np.max(correlations)),
        },
        "measured_response_conditioned_gain": {
            "minimum": float(np.min(gains)),
            "median": float(np.median(gains)),
            "mean": float(np.mean(gains)),
            "maximum": float(np.max(gains)),
            "positive_fraction": float(np.mean(gains > 0.0)),
        },
        "selected_boundary_fraction": float(np.mean(selected_boundary)),
        "oracle_boundary_fraction": float(np.mean(oracle_boundary)),
        "all_selected_within_comparison_range": bool(np.all(selected_safe)),
        "unsafe_selected_state_count": int(np.sum(~selected_safe)),
        "any_selected_robot_force_limit": bool(np.any(selected_force_limited)),
        "any_selected_numerical_failure": bool(
            np.any(selected_numerical_failure)
        ),
        "by_ability": by_ability,
        "pair_rows": pair_rows,
    }
    gain = summary["measured_response_conditioned_gain"]
    rank = summary["within_state_rank_correlation"]
    summary["passes_original_critic_outcome_gates"] = bool(
        rank["mean"] > 0.0
        and gain["mean"] > 0.0
        and gain["median"] > 0.0
        and summary["selected_boundary_fraction"]
        <= summary["oracle_boundary_fraction"]
        and summary["selected_boundary_fraction"] < 1.0
        and summary["all_selected_within_comparison_range"]
        and not summary["any_selected_robot_force_limit"]
        and not summary["any_selected_numerical_failure"]
    )
    return summary


def main() -> None:
    sources = (TRAIN, VALIDATION, OBSERVABILITY)
    hashes_before = {path.name: _sha256(path) for path in sources}
    train_dataset = load_second_stage_response_dataset(TRAIN)
    validation_dataset = load_second_stage_response_dataset(VALIDATION)
    train_dataset.validate(GRID)
    validation_dataset.validate(GRID)
    train = _state_table(train_dataset)
    validation = _state_table(validation_dataset)
    observation_report = json.loads(OBSERVABILITY.read_text(encoding="utf-8"))
    order = observation_report["observation_order"]
    feature_names = {
        "full": order,
        "mechanical": observation_report["mechanical_features"],
        "gaze": observation_report["gaze_features"],
    }
    feature_indices = {
        name: np.asarray([order.index(feature) for feature in features], dtype=int)
        for name, features in feature_names.items()
    }
    predictors = {
        "one_nearest_neighbour_curve": _one_nearest_neighbour_curves,
        "per_action_affine_least_squares": _affine_action_curves,
    }
    results = {}
    for model_name, predictor in predictors.items():
        results[model_name] = {}
        for view_name, indices in feature_indices.items():
            predicted = predictor(train, validation, indices)
            results[model_name][view_name] = _evaluate(validation, predicted)

    full_minus_mechanical = {}
    for model_name in predictors:
        full_rows = results[model_name]["full"]["pair_rows"]
        mechanical_rows = results[model_name]["mechanical"]["pair_rows"]
        differences = np.asarray(
            [
                full["measured_conditional_value"]
                - mechanical["measured_conditional_value"]
                for full, mechanical in zip(full_rows, mechanical_rows, strict=True)
            ]
        )
        full_minus_mechanical[model_name] = {
            "mean_measured_value_difference": float(np.mean(differences)),
            "median_measured_value_difference": float(np.median(differences)),
            "positive_fraction": float(np.mean(differences > 0.0)),
            "negative_fraction": float(np.mean(differences < 0.0)),
        }
    hashes_after = {path.name: _sha256(path) for path in sources}
    any_simple_model_passes = any(
        result[view]["passes_original_critic_outcome_gates"]
        for result in results.values()
        for view in result
    )
    full_beats_mechanical = any(
        summary["mean_measured_value_difference"] > 0.0
        and summary["median_measured_value_difference"] > 0.0
        for summary in full_minus_mechanical.values()
    )
    report = {
        "scope": "second_stage_frozen_model_class_and_feature_diagnostic",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_SECOND_STAGE_FROZEN_MODEL_CLASS_DIAGNOSTIC.md",
        "simulator_called": False,
        "critic_retrained": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "source_hashes": hashes_before,
        "feature_names": feature_names,
        "results": results,
        "full_minus_mechanical": full_minus_mechanical,
        "sources_unchanged": hashes_before == hashes_after,
        "any_simple_model_passes_original_gates": any_simple_model_passes,
        "any_full_view_beats_mechanical_on_mean_and_median": full_beats_mechanical,
        "decision": (
            "simple model passes; diagnose neural critic objective before new data"
            if any_simple_model_passes
            else "simple models also fail; current observation-value interpolation is not robust on shifted phases"
        ),
        "gaze_decision": (
            "full view shows added measured action value over mechanical-only"
            if full_beats_mechanical
            else "no added gaze action-selection value demonstrated over mechanical-only"
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        model_name: {
            view_name: {
                key: value
                for key, value in summary.items()
                if key != "pair_rows" and key != "by_ability"
            }
            for view_name, summary in model_results.items()
        }
        for model_name, model_results in results.items()
    }
    print(OUTPUT)
    print(
        json.dumps(
            {
                "results": compact,
                "full_minus_mechanical": full_minus_mechanical,
                "sources_unchanged": report["sources_unchanged"],
                "decision": report["decision"],
                "gaze_decision": report["gaze_decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
