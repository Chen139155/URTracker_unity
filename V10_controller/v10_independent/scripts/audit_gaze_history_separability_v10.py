"""Audit whether deployable gaze history separates two patient states."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_env.timebase import TimeWindowMean
from v10_policy.scenarios import one_factor_scenarios


def _cross_validated_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> dict[str, float]:
    probabilities = np.zeros(len(labels), dtype=np.float64)
    predictions = np.zeros(len(labels), dtype=np.int64)
    splitter = GroupKFold(n_splits=5)
    for train_indices, test_indices in splitter.split(features, labels, groups):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2_000,
                class_weight="balanced",
                random_state=0,
            ),
        )
        model.fit(features[train_indices], labels[train_indices])
        probabilities[test_indices] = model.predict_proba(
            features[test_indices]
        )[:, 1]
        predictions[test_indices] = model.predict(features[test_indices])
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_GAZE_HISTORY_SEPARABILITY_AUDIT.json",
    )
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--history-seconds", type=float, default=4.0)
    parser.add_argument("--sample-stride", type=int, default=5)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument(
        "--negative-scenario",
        default="ability_low",
        help="One-factor scenario used as class 0.",
    )
    parser.add_argument(
        "--positive-scenario",
        default="engagement_low",
        help="One-factor scenario used as class 1.",
    )
    parser.add_argument(
        "--outlier-threshold-relative",
        type=float,
        default=2.7756044230758508 / 4.0,
        help=(
            "Observable radial-error threshold divided by the four-unit "
            "visual-task radius."
        ),
    )
    args = parser.parse_args()
    if args.history_seconds <= 0.0 or args.episode_seconds <= args.history_seconds:
        raise ValueError("episode must be longer than the positive history window")
    if args.sample_stride <= 0 or args.seed_count < 5:
        raise ValueError("sample stride must be positive and seed count at least five")

    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=args.episode_seconds,
        observation_profile="multimodal_patient_response_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    available_scenarios = {
        scenario.name: scenario for scenario in one_factor_scenarios()
    }
    selected_names = (args.negative_scenario, args.positive_scenario)
    if args.negative_scenario == args.positive_scenario:
        raise ValueError("classification scenarios must be different")
    missing = [name for name in selected_names if name not in available_scenarios]
    if missing:
        raise ValueError(f"unknown one-factor scenario(s): {missing}")
    scenarios = {
        name: available_scenarios[name] for name in selected_names
    }
    prototype = V10AssistEnv(config)
    order = list(prototype.observation_contract.order)
    gaze_index = order.index("e_c_norm")
    mechanical_indices = [
        index for index, name in enumerate(order) if name != "e_c_norm"
    ]
    prototype.close()

    mechanical_rows: list[np.ndarray] = []
    current_gaze_rows: list[np.ndarray] = []
    gaze_history_rows: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[int] = []
    scenario_summaries: dict[str, list[list[float]]] = {
        name: [] for name in scenarios
    }
    for seed_offset in range(args.seed_count):
        shared_seed = 4101 + seed_offset
        for scenario_name, scenario in scenarios.items():
            env = V10AssistEnv(config, seed=shared_seed)
            observation, _ = env.reset(
                seed=shared_seed,
                options=scenario.reset_options(),
            )
            gaze_error_window = TimeWindowMean(args.history_seconds)
            gaze_outlier_window = TimeWindowMean(args.history_seconds)
            gaze_error_window.append(
                0.0,
                env.last_gaze_sample.relative_error,
            )
            gaze_outlier_window.append(
                0.0,
                float(
                    env.last_gaze_sample.relative_error
                    > args.outlier_threshold_relative
                ),
            )
            episode_history_rows: list[list[float]] = []
            step_index = 0
            fixed_action = np.zeros(env.action_contract.dimension, dtype=np.float32)
            while True:
                observation, _, terminated, truncated, _ = env.step(fixed_action)
                gaze_error_window.append(
                    env.time_seconds,
                    env.last_gaze_sample.relative_error,
                )
                gaze_outlier_window.append(
                    env.time_seconds,
                    float(
                        env.last_gaze_sample.relative_error
                        > args.outlier_threshold_relative
                    ),
                )
                if (
                    env.time_seconds >= args.history_seconds
                    and step_index % args.sample_stride == 0
                ):
                    history_features = np.asarray(
                        [
                            gaze_error_window.mean,
                            gaze_error_window.std,
                            gaze_outlier_window.mean,
                        ],
                        dtype=np.float64,
                    )
                    mechanical_rows.append(observation[mechanical_indices].copy())
                    current_gaze_rows.append(
                        np.asarray([observation[gaze_index]], dtype=np.float64)
                    )
                    gaze_history_rows.append(history_features)
                    labels.append(
                        1 if scenario_name == args.positive_scenario else 0
                    )
                    groups.append(shared_seed)
                    episode_history_rows.append(history_features.tolist())
                step_index += 1
                if terminated or truncated:
                    break
            env.close()
            scenario_summaries[scenario_name].extend(episode_history_rows)

    mechanical = np.asarray(mechanical_rows, dtype=np.float64)
    current_gaze = np.asarray(current_gaze_rows, dtype=np.float64)
    gaze_history = np.asarray(gaze_history_rows, dtype=np.float64)
    gaze_moments = gaze_history[:, :2]
    label_array = np.asarray(labels, dtype=np.int64)
    group_array = np.asarray(groups, dtype=np.int64)
    feature_sets = {
        "mechanical_only": mechanical,
        "current_gaze_only": current_gaze,
        "gaze_moments_only": gaze_moments,
        "gaze_history_only": gaze_history,
        "mechanical_plus_current_gaze": np.column_stack(
            [mechanical, current_gaze]
        ),
        "mechanical_plus_gaze_moments": np.column_stack(
            [mechanical, gaze_moments]
        ),
        "mechanical_plus_gaze_history": np.column_stack(
            [mechanical, gaze_history]
        ),
    }
    results = {
        name: _cross_validated_metrics(values, label_array, group_array)
        for name, values in feature_sets.items()
    }
    summary = {}
    for scenario_name, values in scenario_summaries.items():
        array = np.asarray(values, dtype=np.float64)
        summary[scenario_name] = {
            "gaze_error_mean_relative": float(np.mean(array[:, 0])),
            "gaze_error_std_relative": float(np.mean(array[:, 1])),
            "gaze_outlier_fraction": float(np.mean(array[:, 2])),
        }
    report = {
        "scope": "simulation_gaze_history_separability_not_policy_evidence",
        "classification_target": (
            f"{args.positive_scenario} versus {args.negative_scenario}"
        ),
        "negative_class": args.negative_scenario,
        "positive_class": args.positive_scenario,
        "statistical_split": "five-fold grouped cross-validation by paired seed",
        "episode_seconds": args.episode_seconds,
        "history_seconds": args.history_seconds,
        "sample_stride": args.sample_stride,
        "seed_count": args.seed_count,
        "sample_count": len(label_array),
        "gaze_history_features": [
            "gaze_error_mean_relative",
            "gaze_error_std_relative",
            "gaze_outlier_fraction",
        ],
        "gaze_outlier_threshold_relative": args.outlier_threshold_relative,
        "scenario_gaze_summary": summary,
        "results": results,
        "evidence_boundary": (
            "This audit tests separability in the declared virtual-patient "
            "generator. It does not validate clinical engagement labels."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
