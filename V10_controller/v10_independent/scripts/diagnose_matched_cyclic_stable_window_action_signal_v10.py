"""Diagnose action information in matched cyclic stable-window data."""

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

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.matched_cyclic_critic import (  # noqa: E402
    MATCHED_CYCLIC_CRITIC_PROFILE,
    MatchedCyclicCriticDataset,
    load_matched_cyclic_critic_dataset,
    sha256,
)


CONTRACT = (
    ROOT / "docs"
    / "V10_MATCHED_CYCLIC_STABLE_WINDOW_ACTION_SIGNAL_CONTRACT.md"
)


def _weights(
    dataset: MatchedCyclicCriticDataset, indices: np.ndarray
) -> np.ndarray:
    values = dataset.arrays["sample_weights"][indices].astype(np.float64)
    if np.any(values <= 0.0):
        raise ValueError("diagnostic subset contains non-positive weights")
    return values / np.sum(values)


def _design(
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    mean: np.ndarray,
    scale: np.ndarray,
    include_action: bool,
) -> np.ndarray:
    state = (np.asarray(observations, dtype=np.float64) - mean) / scale
    intercept = np.ones((len(state), 1), dtype=np.float64)
    if not include_action:
        return np.column_stack((intercept, state))
    action = np.asarray(actions, dtype=np.float64).reshape(-1, 1)
    return np.column_stack((intercept, state, action, action**2, state * action))


def _fit_and_compare(
    dataset: MatchedCyclicCriticDataset,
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
    fit_mean = np.sum(fit_weights[:, None] * observations[fit], axis=0)
    fit_variance = np.sum(
        fit_weights[:, None] * (observations[fit] - fit_mean) ** 2, axis=0
    )
    fit_scale = np.sqrt(fit_variance)
    fit_scale[fit_scale <= 1e-12] = 1.0

    rows: dict[str, Any] = {}
    for name, include_action in (("state_only", False), ("state_action", True)):
        fit_design = _design(
            observations[fit], actions[fit], mean=fit_mean, scale=fit_scale,
            include_action=include_action,
        )
        holdout_design = _design(
            observations[holdout], actions[holdout], mean=fit_mean,
            scale=fit_scale, include_action=include_action,
        )
        coefficients, _, rank, singular_values = np.linalg.lstsq(
            fit_design * np.sqrt(fit_weights)[:, None],
            targets[fit] * np.sqrt(fit_weights),
            rcond=None,
        )
        prediction = holdout_design @ coefficients
        mse = float(np.sum(
            holdout_weights * (prediction - targets[holdout]) ** 2
        ))
        rows[name] = {
            "feature_count": int(fit_design.shape[1]),
            "matrix_rank": int(rank),
            "minimum_singular_value": float(np.min(singular_values)),
            "weighted_holdout_mse": mse,
        }
    state_mse = rows["state_only"]["weighted_holdout_mse"]
    action_mse = rows["state_action"]["weighted_holdout_mse"]
    return {
        "fit_sample_count": int(len(fit)),
        "holdout_sample_count": int(len(holdout)),
        **rows,
        "state_only_minus_state_action_mse": state_mse - action_mse,
        "relative_mse_improvement": (
            (state_mse - action_mse) / state_mse if state_mse > 0.0 else 0.0
        ),
    }


def _action_summary(
    dataset: MatchedCyclicCriticDataset,
    indices: np.ndarray,
    action_contract: ActionContract,
) -> list[dict[str, Any]]:
    selected = np.asarray(indices, dtype=np.int64)
    weights = _weights(dataset, selected)
    actions = dataset.arrays["actions"][selected, 0].astype(np.float64)
    targets = dataset.arrays["targets"][selected].astype(np.float64)
    rounded = np.round(actions, 6)
    rows: list[dict[str, Any]] = []
    for action in sorted(float(value) for value in np.unique(rounded)):
        mask = np.isclose(rounded, action, rtol=0.0, atol=1e-8)
        local_weights = weights[mask]
        local_weights /= np.sum(local_weights)
        rows.append({
            "normalized_action": action,
            "residual_delta_k": float(
                action_contract.normalized_to_residual([action])[0]
            ),
            "sample_count": int(np.sum(mask)),
            "weighted_target_mean": float(np.sum(local_weights * targets[mask])),
        })
    return rows


def _markdown(report: dict[str, Any]) -> str:
    rows = []
    for item in report["phase_diagnostics"]:
        cross = item["cross_phase_holdout"]
        within = item["within_phase_root_holdout"]
        rows.append(
            f"| `{item['phase_rad']:.6f}` | "
            f"{cross['state_only_minus_state_action_mse']:+.4f} | "
            f"{100 * cross['relative_mse_improvement']:+.3f}% | "
            f"{within['mean_state_only_minus_state_action_mse']:+.4f} | "
            f"{within['positive_root_fold_count']}/{within['root_fold_count']} |"
        )
    return "\n".join([
        "# E1 matched cyclic stable-window action-signal diagnostic",
        "",
        f"Date: {report['created_at']}",
        "",
        "Training data only. Positive values mean action reduced held-out MSE.",
        "",
        "| Phase | Cross-phase MSE gain | Relative gain | Within-phase mean gain | Positive root folds |",
        "|---:|---:|---:|---:|---:|",
        *rows,
        "",
        report["interpretation"],
        "",
        "No neural Critic, Actor, validation replay, or SAC step is authorized by this report.",
        "",
    ])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train", type=Path,
        default=ROOT / "reports"
        / "E1_MATCHED_CYCLIC_STABLE_WINDOW_CRITIC_TRAIN_DATASET.npz",
    )
    parser.add_argument(
        "--output-json", type=Path,
        default=ROOT / "reports"
        / "E1_MATCHED_CYCLIC_STABLE_WINDOW_ACTION_SIGNAL_DIAGNOSTIC.json",
    )
    parser.add_argument(
        "--output-markdown", type=Path,
        default=ROOT / "reports"
        / "E1_MATCHED_CYCLIC_STABLE_WINDOW_ACTION_SIGNAL_DIAGNOSTIC.md",
    )
    args = parser.parse_args()
    if args.output_json.exists() or args.output_markdown.exists():
        raise FileExistsError("matched action-signal diagnostic already exists")
    config = V10EnvConfig.from_yaml(args.config)
    dataset = load_matched_cyclic_critic_dataset(args.train)
    expected = {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_data_profile": MATCHED_CYCLIC_CRITIC_PROFILE,
        "split": "train",
    }
    mismatches = {
        name: (dataset.manifest.get(name), value)
        for name, value in expected.items()
        if dataset.manifest.get(name) != value
    }
    if mismatches:
        raise ValueError(f"matched training manifest mismatch: {mismatches}")

    phases = np.round(dataset.arrays["initial_phases_rad"].astype(np.float64), 6)
    action_contract = ActionContract(config.action_profile)
    phase_diagnostics: list[dict[str, Any]] = []
    for phase in sorted(float(value) for value in np.unique(phases)):
        phase_indices = np.flatnonzero(phases == phase)
        other_indices = np.flatnonzero(phases != phase)
        root_rows: list[dict[str, Any]] = []
        for root in sorted(
            int(value)
            for value in np.unique(dataset.arrays["root_seeds"][phase_indices])
        ):
            root_holdout = phase_indices[
                dataset.arrays["root_seeds"][phase_indices] == root
            ]
            root_fit = phase_indices[
                dataset.arrays["root_seeds"][phase_indices] != root
            ]
            root_rows.append({
                "held_out_root_seed": root,
                **_fit_and_compare(dataset, root_fit, root_holdout),
            })
        root_gains = np.asarray([
            row["state_only_minus_state_action_mse"] for row in root_rows
        ])
        phase_diagnostics.append({
            "phase_rad": phase,
            "sample_count": int(len(phase_indices)),
            "action_summary": _action_summary(
                dataset, phase_indices, action_contract
            ),
            "cross_phase_holdout": _fit_and_compare(
                dataset, other_indices, phase_indices
            ),
            "within_phase_root_holdout": {
                "root_fold_count": len(root_rows),
                "positive_root_fold_count": int(np.sum(root_gains > 0.0)),
                "mean_state_only_minus_state_action_mse": float(np.mean(root_gains)),
                "median_state_only_minus_state_action_mse": float(np.median(root_gains)),
                "folds": root_rows,
            },
        })

    cross_gains = np.asarray([
        row["cross_phase_holdout"]["state_only_minus_state_action_mse"]
        for row in phase_diagnostics
    ])
    within_gains = np.asarray([
        row["within_phase_root_holdout"][
            "mean_state_only_minus_state_action_mse"
        ]
        for row in phase_diagnostics
    ])
    if np.all(cross_gains > 0.0) and np.all(within_gains > 0.0):
        interpretation = (
            "Matched cyclic replay shows positive incremental action information "
            "in every cross-phase and mean within-phase comparison."
        )
    elif np.all(cross_gains > 0.0):
        interpretation = (
            "Action improves every cross-phase comparison, but within-phase "
            "root holdouts remain mixed."
        )
    else:
        interpretation = (
            "Matched cyclic replay does not yet show uniformly transferable "
            "incremental action information across trajectory phases."
        )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "training-only matched cyclic stable-window action signal",
        "contract": str(CONTRACT.resolve()),
        "dataset": {
            "path": str(args.train.resolve()),
            "sha256": sha256(args.train),
            **dataset.validate(),
        },
        "method": {
            "validation_targets_loaded": False,
            "simulator_steps": 0,
            "neural_critic_updates": 0,
            "actor_updates": 0,
            "sac_updates": 0,
            "regularization": None,
            "hyperparameter_scan": False,
        },
        "phase_diagnostics": phase_diagnostics,
        "cross_phase_action_mse_gains": cross_gains.tolist(),
        "within_phase_mean_action_mse_gains": within_gains.tolist(),
        "interpretation": interpretation,
        "source_hashes": {
            str(path.resolve()): sha256(path)
            for path in (args.config, args.train, CONTRACT, Path(__file__))
        },
        "authorization": {
            "validation_replay_authorized": False,
            "neural_critic_authorized": False,
            "actor_authorized": False,
            "sac_authorized": False,
        },
    }
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    args.output_markdown.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "json": str(args.output_json),
        "markdown": str(args.output_markdown),
        "cross_phase_action_mse_gains": cross_gains.tolist(),
        "within_phase_mean_action_mse_gains": within_gains.tolist(),
        "interpretation": interpretation,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
