"""Grouped same-state action outcomes for block-level advantage learning."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from .replay_testbench import (
    DEFAULT_JOINT_STATE_QUOTAS,
    JOINT_STATE_NAMES,
)


PAIRED_ADVANTAGE_PROFILE = "same_state_seven_action_centered_return_v1"
ACTION_COUNT = 7


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_weights(weights: np.ndarray) -> np.ndarray:
    result = np.asarray(weights, dtype=np.float64)
    if result.ndim != 1 or np.any(result <= 0.0) or not np.all(np.isfinite(result)):
        raise ValueError("paired state weights must be a finite positive vector")
    return result / np.sum(result)


def center_action_returns(returns: np.ndarray) -> np.ndarray:
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != ACTION_COUNT:
        raise ValueError("paired returns must have seven actions per state")
    return values - np.mean(values, axis=1, keepdims=True)


def coverage_weights_from_codes(codes: np.ndarray) -> np.ndarray:
    values = np.asarray(codes, dtype=np.int64)
    counts = np.bincount(values, minlength=len(JOINT_STATE_NAMES))
    if np.any(counts == 0):
        raise ValueError("paired coverage is missing a joint-state audit group")
    quotas = np.asarray(DEFAULT_JOINT_STATE_QUOTAS, dtype=np.float64)
    weights = quotas[values] / counts[values]
    weights *= len(weights) / np.sum(weights)
    return weights.astype(np.float32)


def empirical_summary(
    returns: np.ndarray,
    weights: np.ndarray,
    residual_grid: np.ndarray,
) -> dict[str, Any]:
    values = np.asarray(returns, dtype=np.float64)
    weight = normalized_weights(weights)
    residuals = np.asarray(residual_grid, dtype=np.float64).reshape(-1)
    if values.ndim != 2 or values.shape[1] != len(residuals):
        raise ValueError("return matrix and residual grid do not align")
    mean_by_action = np.sum(weight[:, None] * values, axis=0)
    shared_index = int(np.argmax(mean_by_action))
    shared_returns = values[:, shared_index]
    oracle_returns = np.max(values, axis=1)
    optimal = np.isclose(
        values,
        oracle_returns[:, None],
        rtol=0.0,
        atol=1e-12,
    )
    boundary_columns = np.zeros(len(residuals), dtype=bool)
    boundary_columns[[0, -1]] = True
    boundary_required = np.all(~optimal | boundary_columns[None, :], axis=1)
    return {
        "state_count": int(len(values)),
        "weighted_mean_return_by_delta_k": {
            f"{residual:+.2f}": float(value)
            for residual, value in zip(residuals, mean_by_action, strict=True)
        },
        "best_shared_index": shared_index,
        "best_shared_delta_k": float(residuals[shared_index]),
        "weighted_mean_best_shared_return": float(np.sum(weight * shared_returns)),
        "weighted_mean_oracle_return": float(np.sum(weight * oracle_returns)),
        "weighted_mean_oracle_gain_over_shared": float(
            np.sum(weight * (oracle_returns - shared_returns))
        ),
        "oracle_boundary_required_fraction": float(
            np.sum(weight * boundary_required.astype(np.float64))
        ),
        "action_sensitive_fraction": float(
            np.sum(weight * (oracle_returns > shared_returns).astype(np.float64))
        ),
    }


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    data = np.asarray(values, dtype=np.float64)
    weight = normalized_weights(weights)
    order = np.argsort(data)
    cumulative = np.cumsum(weight[order])
    return float(data[order[np.searchsorted(cumulative, 0.5, side="left")]])


def _rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = rankdata(np.asarray(left, dtype=np.float64))
    right_rank = rankdata(np.asarray(right, dtype=np.float64))
    left_centered = left_rank - np.mean(left_rank)
    right_centered = right_rank - np.mean(right_rank)
    denominator = float(
        np.sqrt(np.sum(left_centered**2) * np.sum(right_centered**2))
    )
    if denominator == 0.0:
        return 0.0
    return float(np.sum(left_centered * right_centered) / denominator)


def action_selection_summary(
    *,
    returns: np.ndarray,
    predicted_values: np.ndarray,
    weights: np.ndarray,
    joint_state_codes: np.ndarray,
    residual_grid: np.ndarray,
) -> dict[str, Any]:
    measured = np.asarray(returns, dtype=np.float64)
    predicted = np.asarray(predicted_values, dtype=np.float64)
    weight = normalized_weights(weights)
    codes = np.asarray(joint_state_codes, dtype=np.int64)
    residuals = np.asarray(residual_grid, dtype=np.float64)
    if measured.shape != predicted.shape or measured.shape[1] != len(residuals):
        raise ValueError("measured and predicted seven-action matrices must align")
    empirical = empirical_summary(measured, weight, residuals)
    shared_index = int(empirical["best_shared_index"])
    selected_indices = np.argmax(predicted, axis=1)
    selected_returns = measured[np.arange(len(measured)), selected_indices]
    shared_returns = measured[:, shared_index]
    oracle_returns = np.max(measured, axis=1)
    gains = selected_returns - shared_returns
    optimal = np.isclose(
        measured,
        oracle_returns[:, None],
        rtol=0.0,
        atol=1e-12,
    )
    selected_optimal = optimal[np.arange(len(measured)), selected_indices]
    selected_boundary = (selected_indices == 0) | (
        selected_indices == len(residuals) - 1
    )
    unsupported_boundary = selected_boundary & ~selected_optimal
    correlations = np.asarray(
        [
            _rank_correlation(measured[index], predicted[index])
            for index in range(len(measured))
        ],
        dtype=np.float64,
    )
    per_state = {}
    for code, name in enumerate(JOINT_STATE_NAMES):
        selected = codes == code
        state_weight = normalized_weights(weight[selected])
        per_state[name] = {
            "state_count": int(np.sum(selected)),
            "weighted_mean_gain_over_best_shared": float(
                np.sum(state_weight * gains[selected])
            ),
            "weighted_mean_within_state_spearman": float(
                np.sum(state_weight * correlations[selected])
            ),
            "selected_boundary_fraction": float(
                np.sum(state_weight * selected_boundary[selected])
            ),
            "unsupported_boundary_fraction": float(
                np.sum(state_weight * unsupported_boundary[selected])
            ),
        }
    action_sensitive = oracle_returns > shared_returns
    return {
        **empirical,
        "weighted_mean_selected_return": float(np.sum(weight * selected_returns)),
        "weighted_mean_gain_over_best_shared": float(np.sum(weight * gains)),
        "weighted_median_gain_over_best_shared_report_only": weighted_median(
            gains, weight
        ),
        "weighted_positive_gain_fraction": float(
            np.sum(weight * (gains > 0.0))
        ),
        "weighted_mean_oracle_regret": float(
            np.sum(weight * (oracle_returns - selected_returns))
        ),
        "weighted_mean_within_state_spearman": float(
            np.sum(weight * correlations)
        ),
        "action_sensitive_weighted_median_gain_report_only": (
            weighted_median(gains[action_sensitive], weight[action_sensitive])
            if np.any(action_sensitive)
            else 0.0
        ),
        "exact_empirical_optimum_fraction": float(
            np.sum(weight * selected_optimal)
        ),
        "selected_boundary_fraction": float(np.sum(weight * selected_boundary)),
        "unsupported_boundary_fraction": float(
            np.sum(weight * unsupported_boundary)
        ),
        "selected_action_counts": {
            f"{residual:+.2f}": int(np.sum(selected_indices == index))
            for index, residual in enumerate(residuals)
        },
        "per_joint_state": per_state,
    }


@dataclass
class PairedBlockAdvantageDataset:
    arrays: dict[str, np.ndarray]
    manifest: dict[str, Any]

    @property
    def state_count(self) -> int:
        return int(self.arrays["observations"].shape[0])

    def validate(self) -> dict[str, Any]:
        required_state_fields = {
            "observations",
            "empirical_returns",
            "centered_returns",
            "sampling_weights",
            "episode_ids",
            "scenario_ids",
            "checkpoint_blocks",
            "checkpoint_steps",
            "joint_state_codes",
            "abilities",
            "behavior_profile_codes",
            "participation_low",
            "gaze_grade_codes",
            "gaze_source_sequence_indices",
        }
        required_global_fields = {"normalized_action_grid", "residual_action_grid"}
        missing = (required_state_fields | required_global_fields) - set(self.arrays)
        if missing:
            raise ValueError(f"paired dataset is missing fields: {sorted(missing)}")
        count = self.state_count
        for name in required_state_fields:
            if self.arrays[name].shape[0] != count:
                raise ValueError(f"{name} does not share the state-group axis")
        if self.arrays["empirical_returns"].shape != (count, ACTION_COUNT):
            raise ValueError("paired return matrix must have seven actions")
        if self.arrays["centered_returns"].shape != (count, ACTION_COUNT):
            raise ValueError("centered return matrix must have seven actions")
        if self.arrays["normalized_action_grid"].shape != (ACTION_COUNT, 1):
            raise ValueError("normalized action grid must be seven by one")
        if self.arrays["residual_action_grid"].shape != (ACTION_COUNT,):
            raise ValueError("residual action grid must contain seven values")
        numeric_fields = (
            "observations",
            "empirical_returns",
            "centered_returns",
            "sampling_weights",
            "abilities",
            "normalized_action_grid",
            "residual_action_grid",
        )
        if any(
            not np.all(np.isfinite(self.arrays[name])) for name in numeric_fields
        ):
            raise ValueError("paired dataset contains non-finite values")
        reconstructed = center_action_returns(self.arrays["empirical_returns"])
        maximum_centering_error = float(
            np.max(
                np.abs(
                    self.arrays["centered_returns"].astype(np.float64)
                    - reconstructed
                )
            )
        )
        maximum_centered_sum = float(
            np.max(
                np.abs(
                    np.sum(
                        self.arrays["centered_returns"].astype(np.float64),
                        axis=1,
                    )
                )
            )
        )
        weights = normalized_weights(self.arrays["sampling_weights"])
        codes = self.arrays["joint_state_codes"].astype(np.int64)
        counts = np.bincount(codes, minlength=len(JOINT_STATE_NAMES))
        if np.any(counts == 0):
            raise ValueError("paired dataset is missing a joint-state audit group")
        summary = empirical_summary(
            self.arrays["empirical_returns"],
            weights,
            self.arrays["residual_action_grid"],
        )
        return {
            "state_count": count,
            "observation_dimension": int(self.arrays["observations"].shape[1]),
            "action_count": ACTION_COUNT,
            "maximum_centering_error": maximum_centering_error,
            "maximum_centered_row_sum": maximum_centered_sum,
            "joint_state_counts": {
                name: int(counts[index])
                for index, name in enumerate(JOINT_STATE_NAMES)
            },
            "gaze_trials_used": sorted(
                {
                    int(value)
                    for value in self.arrays["gaze_source_sequence_indices"]
                }
            ),
            "empirical_summary": summary,
        }

    def save(self, path: str | Path) -> dict[str, str]:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **self.arrays)
        manifest_path = destination.with_suffix(".manifest.json")
        payload = dict(self.manifest)
        payload["dataset_path"] = str(destination.resolve())
        payload["dataset_sha256"] = _sha256(destination)
        payload["validation"] = self.validate()
        manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        return {
            "dataset": str(destination.resolve()),
            "dataset_sha256": _sha256(destination),
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": _sha256(manifest_path),
        }


def load_paired_block_advantage_dataset(
    path: str | Path,
) -> PairedBlockAdvantageDataset:
    source = Path(path)
    manifest_path = source.with_suffix(".manifest.json")
    if not source.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_sha256") != _sha256(source):
        raise ValueError("paired dataset hash does not match its manifest")
    result = PairedBlockAdvantageDataset(arrays=arrays, manifest=manifest)
    result.validate()
    return result
