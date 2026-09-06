"""Small read-only diagnosis of geometry and patient-information sufficiency."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.patient_phenotypes import (  # noqa: E402
    build_joint_capacity_phenotypes,
)
from v10_candidates.patient_task_critic import (  # noqa: E402
    action_selection_summary,
)
from v10_env.config import V10EnvConfig  # noqa: E402


DATASET_PATH = ROOT / "reports" / "E1_DENSE_PHASE_MATCHED_BRANCH_TRAIN_DATASET.npz"
CONTRACT_PATH = ROOT / "docs" / "V10_FAST_REPRESENTATION_NEAREST_NEIGHBOR_DIAGNOSTIC.md"
REPORT_PATH = ROOT / "reports" / "E1_FAST_REPRESENTATION_NEAREST_NEIGHBOR_AUDIT.json"
CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dataset() -> dict[str, np.ndarray]:
    with np.load(DATASET_PATH, allow_pickle=False) as archive:
        return {name: np.array(archive[name], copy=True) for name in archive.files}


def _flatten_current(histories: np.ndarray) -> np.ndarray:
    values = np.asarray(histories, dtype=np.float64)
    if values.shape[1:] != (4, 19):
        raise ValueError(f"expected four-by-nineteen histories, received {values.shape}")
    return values.reshape(len(values), -1)


def _task_local_histories(histories: np.ndarray) -> np.ndarray:
    local = np.asarray(histories, dtype=np.float64).copy()
    position = local[:, :, 1:3].copy()
    velocity = local[:, :, 3:5].copy()
    error = local[:, :, 5:7].copy()

    position_norm = np.linalg.norm(position, axis=-1, keepdims=True)
    if np.any(position_norm <= 1.0e-8):
        raise ValueError("target position cannot define a local radial axis")
    radial = position / position_norm
    counterclockwise = np.stack((-radial[:, :, 1], radial[:, :, 0]), axis=-1)
    alignment = np.sum(counterclockwise * velocity, axis=-1, keepdims=True)
    tangent = counterclockwise * np.where(alignment >= 0.0, 1.0, -1.0)

    def project(vector: np.ndarray) -> np.ndarray:
        return np.stack(
            (
                np.sum(vector * radial, axis=-1),
                np.sum(vector * tangent, axis=-1),
            ),
            axis=-1,
        )

    local[:, :, 1:3] = project(position)
    local[:, :, 3:5] = project(velocity)
    local[:, :, 5:7] = project(error)
    return local.reshape(len(local), -1)


def _capacity_truth(phenotype_names: np.ndarray) -> np.ndarray:
    capacities = {
        phenotype.name: phenotype.capacity_fractions
        for phenotype in build_joint_capacity_phenotypes()
    }
    names = np.asarray(phenotype_names).astype(str)
    unknown = sorted(set(names.tolist()) - set(capacities))
    if unknown:
        raise ValueError(f"unknown phenotype names: {unknown}")
    return np.stack([capacities[name] for name in names], axis=0)


def _standardize_from_training(
    training: np.ndarray,
    evaluation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(training, axis=0)
    std = np.std(training, axis=0)
    std = np.where(std > 1.0e-8, std, 1.0)
    return (training - mean) / std, (evaluation - mean) / std


def _nearest_indices(training: np.ndarray, evaluation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    squared_distance = np.sum(
        (evaluation[:, None, :] - training[None, :, :]) ** 2,
        axis=2,
    )
    indices = np.argmin(squared_distance, axis=1)
    return indices, np.sqrt(squared_distance[np.arange(len(evaluation)), indices])


def _selection_gates(metrics: dict[str, Any], selected_gain_over_uniform: float) -> dict[str, bool]:
    return {
        "mean_gain_over_best_fixed_positive": metrics["mean_gain_over_best_shared"] > 0.0,
        "median_gain_over_best_fixed_nonnegative": metrics["median_gain_over_best_shared"] >= 0.0,
        "mean_within_state_rank_correlation_positive": metrics["mean_within_state_spearman"] > 0.0,
        "selected_return_better_than_uniform_random": selected_gain_over_uniform > 0.0,
        "unsupported_boundary_not_above_empirical_requirement": metrics[
            "unsupported_boundary_fraction"
        ] <= metrics["oracle_boundary_required_fraction"],
    }


def _evaluate_representation(
    *,
    features: np.ndarray,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    phases = arrays["phase_rad"].astype(np.float64)
    returns = arrays["empirical_returns"].astype(np.float64)
    phenotypes = arrays["phenotype_names"].astype(str)
    residuals = arrays["residual_action_grid"].astype(np.float64)

    folds: list[dict[str, Any]] = []
    all_gains: list[np.ndarray] = []
    all_optimum_matches: list[np.ndarray] = []
    all_phenotype_matches: list[np.ndarray] = []
    for phase in sorted(float(value) for value in np.unique(phases)):
        evaluation_mask = np.isclose(phases, phase, atol=1.0e-6)
        training_mask = ~evaluation_mask
        standardized_training, standardized_evaluation = _standardize_from_training(
            features[training_mask],
            features[evaluation_mask],
        )
        nearest, distances = _nearest_indices(
            standardized_training,
            standardized_evaluation,
        )
        training_returns = returns[training_mask]
        evaluation_returns = returns[evaluation_mask]
        training_phenotypes = phenotypes[training_mask]
        evaluation_phenotypes = phenotypes[evaluation_mask]
        transferred_curves = training_returns[nearest]

        selection = action_selection_summary(
            evaluation_returns,
            transferred_curves,
            residuals,
            evaluation_phenotypes,
        )
        selected_indices = selection.selected_indices
        selected_returns = evaluation_returns[
            np.arange(len(evaluation_returns)), selected_indices
        ]
        fixed_index = int(selection.summary["best_shared_index"])
        fixed_returns = evaluation_returns[:, fixed_index]
        uniform_returns = np.mean(evaluation_returns, axis=1)
        gains = selected_returns - fixed_returns
        optimum_matches = np.isclose(
            selected_returns,
            np.max(evaluation_returns, axis=1),
            rtol=0.0,
            atol=1.0e-9,
        )
        phenotype_matches = training_phenotypes[nearest] == evaluation_phenotypes
        selected_gain_over_uniform = float(np.mean(selected_returns - uniform_returns))
        gates = _selection_gates(selection.summary, selected_gain_over_uniform)

        folds.append(
            {
                "held_out_phase_rad": phase,
                "state_count": int(len(evaluation_returns)),
                "nearest_distance_mean": float(np.mean(distances)),
                "nearest_phenotype_agreement_fraction": float(np.mean(phenotype_matches)),
                "mean_gain_over_phase_best_fixed": float(np.mean(gains)),
                "median_gain_over_phase_best_fixed": float(np.median(gains)),
                "worst_state_gain_over_phase_best_fixed": float(np.min(gains)),
                "exact_best_action_agreement_fraction": float(np.mean(optimum_matches)),
                "mean_gain_over_uniform_random": selected_gain_over_uniform,
                "mean_within_state_rank_correlation": float(
                    selection.summary["mean_within_state_spearman"]
                ),
                "unsupported_boundary_fraction": float(
                    selection.summary["unsupported_boundary_fraction"]
                ),
                "empirical_boundary_required_fraction": float(
                    selection.summary["oracle_boundary_required_fraction"]
                ),
                "gates": gates,
                "passed": all(gates.values()),
            }
        )
        all_gains.append(gains)
        all_optimum_matches.append(optimum_matches)
        all_phenotype_matches.append(phenotype_matches)

    gains = np.concatenate(all_gains)
    optimum_matches = np.concatenate(all_optimum_matches)
    phenotype_matches = np.concatenate(all_phenotype_matches)
    return {
        "feature_dimension": int(features.shape[1]),
        "phase_pass_count": int(sum(bool(fold["passed"]) for fold in folds)),
        "phase_count": len(folds),
        "mean_gain_over_phase_best_fixed": float(np.mean(gains)),
        "median_gain_over_phase_best_fixed": float(np.median(gains)),
        "worst_state_gain_over_phase_best_fixed": float(np.min(gains)),
        "exact_best_action_agreement_fraction": float(np.mean(optimum_matches)),
        "nearest_phenotype_agreement_fraction": float(np.mean(phenotype_matches)),
        "folds": folds,
    }


def main() -> None:
    if REPORT_PATH.exists():
        raise FileExistsError(f"diagnostic report already exists: {REPORT_PATH}")
    arrays = _load_dataset()
    current = _flatten_current(arrays["histories"])
    local = _task_local_histories(arrays["histories"])
    capacity = _capacity_truth(arrays["phenotype_names"])
    representations = {
        "current_global_history": current,
        "task_local_history": local,
        "current_history_plus_capacity_truth": np.concatenate((current, capacity), axis=1),
    }
    results = {
        name: _evaluate_representation(features=features, arrays=arrays)
        for name, features in representations.items()
    }
    baseline = results["current_global_history"]
    comparison = {
        name: {
            "phase_pass_count_change": result["phase_pass_count"]
            - baseline["phase_pass_count"],
            "mean_gain_change": result["mean_gain_over_phase_best_fixed"]
            - baseline["mean_gain_over_phase_best_fixed"],
            "worst_state_gain_change": result["worst_state_gain_over_phase_best_fixed"]
            - baseline["worst_state_gain_over_phase_best_fixed"],
            "best_action_agreement_change": result[
                "exact_best_action_agreement_fraction"
            ]
            - baseline["exact_best_action_agreement_fraction"],
        }
        for name, result in results.items()
        if name != "current_global_history"
    }
    config = V10EnvConfig.from_yaml(CONFIG_PATH)
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "fast_read_only_representation_nearest_neighbor_diagnostic",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "dataset": {
            "path": str(DATASET_PATH.resolve()),
            "sha256": _sha256(DATASET_PATH),
            "state_count": int(len(arrays["histories"])),
            "historical_validation_loaded": False,
            "historical_test_loaded": False,
        },
        "method": {
            "held_out_unit": "complete task phase",
            "neighbor_count": 1,
            "standardization": "training phases only within each fold",
            "transferred_target": "complete seven-action empirical-return curve",
        },
        "results": results,
        "changes_from_current_global_history": comparison,
        "optimizer_steps": 0,
        "simulator_steps": 0,
        "formal_observation_changed": False,
        "source_hashes": {
            str(DATASET_PATH.resolve()): _sha256(DATASET_PATH),
            str(CONTRACT_PATH.resolve()): _sha256(CONTRACT_PATH),
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                name: {
                    "phase_pass_count": result["phase_pass_count"],
                    "mean_gain": result["mean_gain_over_phase_best_fixed"],
                    "worst_state_gain": result["worst_state_gain_over_phase_best_fixed"],
                    "best_action_agreement": result[
                        "exact_best_action_agreement_fraction"
                    ],
                    "phenotype_agreement": result[
                        "nearest_phenotype_agreement_fraction"
                    ],
                }
                for name, result in results.items()
            },
            indent=2,
        )
    )
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
