"""Ablate fixed-reference and sparse continuous action schedules."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_policy.stable_window_critic import (
    STABLE_WINDOW_CRITIC_PROFILE,
    StableWindowCriticDataset,
    load_stable_window_critic_dataset,
    sha256,
)


CONTRACT = ROOT / "docs" / "V10_STABLE_WINDOW_ACTION_SCHEDULE_ABLATION_CONTRACT.md"


def _weights(dataset: StableWindowCriticDataset, indices: np.ndarray) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    arrays = dataset.arrays
    strata = arrays["collection_stratum_codes"][selected].astype(np.int64)
    episodes = arrays["episode_ids"][selected].astype(np.int64)
    runs = arrays["action_run_ids"][selected].astype(np.int64)
    active_strata = np.unique(strata)
    result = np.zeros(len(selected), dtype=np.float64)
    for stratum in active_strata:
        mask = strata == stratum
        keys = np.stack((episodes[mask], runs[mask]), axis=1)
        unique_runs, inverse = np.unique(keys, axis=0, return_inverse=True)
        positions = np.flatnonzero(mask)
        for run_index in range(len(unique_runs)):
            local = positions[inverse == run_index]
            result[local] = 1.0 / len(active_strata) / len(unique_runs) / len(local)
    if not np.isclose(np.sum(result), 1.0):
        raise ValueError("ablation weights do not sum to one")
    return result


def _design(
    observations: np.ndarray,
    actions: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    *,
    include_action: bool,
) -> np.ndarray:
    state = (np.asarray(observations, dtype=np.float64) - mean) / scale
    intercept = np.ones((len(state), 1), dtype=np.float64)
    if not include_action:
        return np.column_stack((intercept, state))
    action = np.asarray(actions, dtype=np.float64).reshape(-1, 1)
    return np.column_stack((intercept, state, action, action**2, state * action))


def _compare(
    dataset: StableWindowCriticDataset,
    fit_indices: np.ndarray,
    holdout_indices: np.ndarray,
) -> dict[str, Any]:
    fit = np.asarray(fit_indices, dtype=np.int64)
    holdout = np.asarray(holdout_indices, dtype=np.int64)
    fit_weights = _weights(dataset, fit)
    holdout_weights = _weights(dataset, holdout)
    observations = dataset.arrays["observations"].astype(np.float64)
    actions = dataset.arrays["actions"][:, 0].astype(np.float64)
    targets = dataset.arrays["targets"].astype(np.float64)
    mean = np.sum(fit_weights[:, None] * observations[fit], axis=0)
    variance = np.sum(
        fit_weights[:, None] * (observations[fit] - mean) ** 2, axis=0
    )
    scale = np.sqrt(variance)
    scale[scale <= 1e-12] = 1.0
    results: dict[str, float] = {}
    for name, include_action in (("state_only", False), ("state_action", True)):
        x_fit = _design(
            observations[fit], actions[fit], mean, scale, include_action=include_action
        )
        x_holdout = _design(
            observations[holdout],
            actions[holdout],
            mean,
            scale,
            include_action=include_action,
        )
        sqrt_weights = np.sqrt(fit_weights)
        coefficients, _, rank, _ = np.linalg.lstsq(
            x_fit * sqrt_weights[:, None],
            targets[fit] * sqrt_weights,
            rcond=None,
        )
        prediction = x_holdout @ coefficients
        results[f"{name}_mse"] = float(
            np.sum(holdout_weights * (prediction - targets[holdout]) ** 2)
        )
        results[f"{name}_rank"] = int(rank)
    gain = results["state_only_mse"] - results["state_action_mse"]
    return {
        "fit_sample_count": int(len(fit)),
        "holdout_sample_count": int(len(holdout)),
        **results,
        "state_only_minus_state_action_mse": gain,
        "relative_mse_improvement": (
            gain / results["state_only_mse"]
            if results["state_only_mse"] > 0.0
            else 0.0
        ),
    }


def _analyze_variant(
    dataset: StableWindowCriticDataset,
    selected: np.ndarray,
) -> dict[str, Any]:
    phases = np.round(dataset.arrays["initial_phases_rad"].astype(np.float64), 6)
    roots = dataset.arrays["root_seeds"].astype(np.int64)
    phase_rows: list[dict[str, Any]] = []
    for phase in sorted(float(value) for value in np.unique(phases[selected])):
        phase_indices = selected[phases[selected] == phase]
        other_indices = selected[phases[selected] != phase]
        cross = _compare(dataset, other_indices, phase_indices)
        root_rows = []
        for root in sorted(int(value) for value in np.unique(roots[phase_indices])):
            holdout = phase_indices[roots[phase_indices] == root]
            fit = phase_indices[roots[phase_indices] != root]
            root_rows.append({"root_seed": root, **_compare(dataset, fit, holdout)})
        root_gains = np.asarray([
            row["state_only_minus_state_action_mse"] for row in root_rows
        ])
        phase_rows.append({
            "phase_rad": phase,
            "sample_count": int(len(phase_indices)),
            "action_run_count": int(len(np.unique(np.stack((
                dataset.arrays["episode_ids"][phase_indices],
                dataset.arrays["action_run_ids"][phase_indices],
            ), axis=1), axis=0))),
            "unique_action_count": int(len(np.unique(np.round(
                dataset.arrays["actions"][phase_indices, 0], 6
            )))),
            "cross_phase_holdout": cross,
            "within_phase_root_holdout": {
                "positive_root_count": int(np.sum(root_gains > 0.0)),
                "root_count": len(root_rows),
                "mean_mse_gain": float(np.mean(root_gains)),
                "median_mse_gain": float(np.median(root_gains)),
                "folds": root_rows,
            },
        })
    return {
        "sample_count": int(len(selected)),
        "episode_count": int(len(np.unique(dataset.arrays["episode_ids"][selected]))),
        "action_run_count": int(len(np.unique(np.stack((
            dataset.arrays["episode_ids"][selected],
            dataset.arrays["action_run_ids"][selected],
        ), axis=1), axis=0))),
        "unique_action_count": int(len(np.unique(np.round(
            dataset.arrays["actions"][selected, 0], 6
        )))),
        "phases": phase_rows,
    }


def _markdown(report: dict[str, Any]) -> str:
    rows = []
    for name, variant in report["variants"].items():
        for phase in variant["phases"]:
            rows.append(
                f"| `{name}` | `{phase['phase_rad']:.6f}` | "
                f"{phase['sample_count']} | {phase['unique_action_count']} | "
                f"{phase['cross_phase_holdout']['state_only_minus_state_action_mse']:+.4f} | "
                f"{phase['within_phase_root_holdout']['mean_mse_gain']:+.4f} | "
                f"{phase['within_phase_root_holdout']['positive_root_count']}/"
                f"{phase['within_phase_root_holdout']['root_count']} |"
            )
    return "\n".join([
        "# E1 stable-window action-schedule ablation",
        "",
        "Training data only; no validation, simulator, or learner update.",
        "",
        "| Subset | Phase | Samples | Unique actions | Cross-phase MSE gain | Within-phase mean gain | Positive roots |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Positive MSE gain means that adding action improved held-out prediction.",
        "",
        f"Conclusion: {report['conclusion']}",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_TRAIN_DATASET.npz",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_ACTION_SCHEDULE_ABLATION.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_ACTION_SCHEDULE_ABLATION.md",
    )
    args = parser.parse_args()
    if args.output_json.exists() or args.output_markdown.exists():
        raise FileExistsError("action-schedule ablation artifact already exists")
    config = V10EnvConfig.from_yaml(args.config)
    dataset = load_stable_window_critic_dataset(args.train)
    expected = {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_data_profile": STABLE_WINDOW_CRITIC_PROFILE,
        "split": "train",
    }
    mismatches = {
        name: (dataset.manifest.get(name), value)
        for name, value in expected.items()
        if dataset.manifest.get(name) != value
    }
    if mismatches:
        raise ValueError(f"training manifest mismatch: {mismatches}")

    arrays = dataset.arrays
    all_indices = np.arange(dataset.size, dtype=np.int64)
    exploration = arrays["collection_stratum_codes"] == 0
    contract = ActionContract(config.action_profile)
    grid = np.asarray([
        contract.residual_to_normalized([value])[0]
        for value in contract.calibration_residual_grid
    ])
    action = arrays["actions"][:, 0].astype(np.float64)
    grid_mask = np.any(np.isclose(
        action[:, None], grid[None, :], rtol=0.0, atol=1e-6
    ), axis=1)
    masks = {
        "reference_augmented_all": np.ones(dataset.size, dtype=bool),
        "exploration_all": exploration,
        "exploration_grid_only": exploration & grid_mask,
    }
    variants = {
        name: _analyze_variant(dataset, all_indices[mask])
        for name, mask in masks.items()
    }
    grid_rows = variants["exploration_grid_only"]["phases"]
    grid_cross_positive = all(
        row["cross_phase_holdout"]["state_only_minus_state_action_mse"] > 0.0
        for row in grid_rows
    )
    grid_roots_positive = all(
        row["within_phase_root_holdout"]["positive_root_count"]
        == row["within_phase_root_holdout"]["root_count"]
        for row in grid_rows
    )
    if grid_cross_positive and grid_roots_positive:
        conclusion = (
            "The seven-point exploration grid restores stable incremental "
            "action information; sparse continuous or reference augmentation "
            "is implicated."
        )
    else:
        conclusion = (
            "The seven-point exploration grid does not restore stable action "
            "benefit across phases and root seeds; filtering the existing "
            "replay is insufficient."
        )
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "training-only stable-window action-schedule ablation",
        "contract": str(CONTRACT.resolve()),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_data_profile": STABLE_WINDOW_CRITIC_PROFILE,
        "validation_targets_loaded": False,
        "simulator_steps": 0,
        "neural_critic_updates": 0,
        "actor_updates": 0,
        "sac_updates": 0,
        "calibration_normalized_grid": grid.tolist(),
        "variants": variants,
        "conclusion": conclusion,
        "authorization": {
            "new_replay_authorized": False,
            "critic_authorized": False,
            "actor_authorized": False,
            "sac_authorized": False,
        },
        "source_hashes": {
            str(path.resolve()): sha256(path)
            for path in (
                args.config,
                args.train,
                args.train.with_suffix(".manifest.json"),
                CONTRACT,
                Path(__file__),
            )
        },
    }
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "json": str(args.output_json),
        "markdown": str(args.output_markdown),
        "variants": {
            name: [{
                "phase": row["phase_rad"],
                "cross_gain": row["cross_phase_holdout"]["state_only_minus_state_action_mse"],
                "within_gain": row["within_phase_root_holdout"]["mean_mse_gain"],
                "positive_roots": row["within_phase_root_holdout"]["positive_root_count"],
            } for row in variant["phases"]]
            for name, variant in variants.items()
        },
        "conclusion": conclusion,
    }, indent=2))


if __name__ == "__main__":
    main()
