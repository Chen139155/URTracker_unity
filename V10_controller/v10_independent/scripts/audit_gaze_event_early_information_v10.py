"""Audit whether observable gaze events precede matched mechanical changes."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_policy.scenarios import one_factor_scenarios  # noqa: E402


SEEDS = tuple(range(5201, 5233))
FUTURE_SECONDS = 0.50
BOOTSTRAP_REPETITIONS = 5_000


def _tracking_error_m(info: dict[str, object]) -> float:
    target = np.asarray(info["target_position_m"], dtype=np.float64)
    endpoint = np.asarray(info["endpoint_position_m"], dtype=np.float64)
    return float(np.linalg.norm(target - endpoint))


def _grouped_probabilities(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    probabilities = np.zeros(len(labels), dtype=np.float64)
    splitter = GroupKFold(n_splits=5)
    for train, test in splitter.split(features, labels, groups):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2_000,
                class_weight="balanced",
                random_state=0,
            ),
        )
        model.fit(features[train], labels[train])
        probabilities[test] = model.predict_proba(features[test])[:, 1]
    return probabilities


def _bootstrap_group_auc_difference(
    *,
    labels: np.ndarray,
    groups: np.ndarray,
    mechanical_probabilities: np.ndarray,
    multimodal_probabilities: np.ndarray,
) -> list[float]:
    rng = np.random.default_rng(20260801)
    unique_groups = np.unique(groups)
    differences = []
    for _ in range(BOOTSTRAP_REPETITIONS):
        sampled_groups = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )
        sampled_indices = np.concatenate(
            [np.flatnonzero(groups == group) for group in sampled_groups]
        )
        sampled_labels = labels[sampled_indices]
        if len(np.unique(sampled_labels)) != 2:
            continue
        mechanical_auc = roc_auc_score(
            sampled_labels,
            mechanical_probabilities[sampled_indices],
        )
        multimodal_auc = roc_auc_score(
            sampled_labels,
            multimodal_probabilities[sampled_indices],
        )
        differences.append(float(multimodal_auc - mechanical_auc))
    return [
        float(value)
        for value in np.quantile(differences, [0.025, 0.975])
    ]


def _bootstrap_pair_mean_interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(20260802)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def main() -> None:
    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=24.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    attention_low = next(
        scenario
        for scenario in one_factor_scenarios()
        if scenario.name == "attention_low"
    )
    prototype = V10AssistEnv(config)
    feature_names = list(prototype.observation_contract.order)
    gaze_indices = np.asarray(
        [
            index
            for index, name in enumerate(feature_names)
            if name == "e_c_norm" or name.startswith("response_gaze_")
        ],
        dtype=np.int64,
    )
    mechanical_indices = np.asarray(
        [index for index in range(len(feature_names)) if index not in gaze_indices],
        dtype=np.int64,
    )
    prototype.close()

    paired_event_observations: list[np.ndarray] = []
    paired_normal_observations: list[np.ndarray] = []
    paired_groups: list[int] = []
    paired_future_error_change: list[float] = []
    pair_distances: list[float] = []
    event_counts: dict[int, int] = {}
    future_steps = int(round(FUTURE_SECONDS / config.outer_dt))

    for seed in SEEDS:
        env = V10AssistEnv(config, seed=seed)
        observation, info = env.reset(
            seed=seed,
            options=attention_low.reset_options(),
        )
        observations = [observation.copy()]
        infos = [info]
        action = np.zeros(env.action_contract.dimension, dtype=np.float32)
        while True:
            observation, _, terminated, truncated, info = env.step(action)
            observations.append(observation.copy())
            infos.append(info)
            if terminated or truncated:
                break
        env.close()

        observations_array = np.asarray(observations, dtype=np.float64)
        last_eligible = len(observations) - future_steps
        event_indices = [
            index
            for index in range(1, last_eligible)
            if bool(infos[index]["gaze_deviation_event_onset"])
        ]
        stable_normal_indices = [
            index
            for index in range(1, last_eligible)
            if all(
                infos[future_index]["gaze_attention_state"] == "normal"
                for future_index in range(index, index + future_steps + 1)
            )
        ]
        event_counts[seed] = len(event_indices)
        if not event_indices or not stable_normal_indices:
            continue

        mechanical = observations_array[:, mechanical_indices]
        scale = np.std(mechanical, axis=0)
        scale[scale < 1e-6] = 1.0
        available_normals = set(stable_normal_indices)
        for event_index in event_indices:
            candidates = [
                index
                for index in available_normals
                if abs(index - event_index) > future_steps
            ]
            if not candidates:
                break
            distances = [
                float(
                    np.linalg.norm(
                        (mechanical[index] - mechanical[event_index]) / scale
                    )
                )
                for index in candidates
            ]
            normal_index = candidates[int(np.argmin(distances))]
            available_normals.remove(normal_index)
            paired_event_observations.append(observations_array[event_index])
            paired_normal_observations.append(observations_array[normal_index])
            paired_groups.append(seed)
            pair_distances.append(float(min(distances)))
            event_error_change = (
                _tracking_error_m(infos[event_index + future_steps])
                - _tracking_error_m(infos[event_index])
            )
            normal_error_change = (
                _tracking_error_m(infos[normal_index + future_steps])
                - _tracking_error_m(infos[normal_index])
            )
            paired_future_error_change.append(
                event_error_change - normal_error_change
            )

    event_array = np.asarray(paired_event_observations, dtype=np.float64)
    normal_array = np.asarray(paired_normal_observations, dtype=np.float64)
    if len(event_array) < 20 or len(np.unique(paired_groups)) < 5:
        raise RuntimeError("too few matched gaze events for grouped audit")
    features = np.vstack([normal_array, event_array])
    labels = np.concatenate(
        [np.zeros(len(normal_array), dtype=np.int64), np.ones(len(event_array), dtype=np.int64)]
    )
    group_array = np.concatenate(
        [np.asarray(paired_groups), np.asarray(paired_groups)]
    )
    mechanical_probabilities = _grouped_probabilities(
        features[:, mechanical_indices], labels, group_array
    )
    multimodal_probabilities = _grouped_probabilities(
        features, labels, group_array
    )
    mechanical_auc = float(roc_auc_score(labels, mechanical_probabilities))
    multimodal_auc = float(roc_auc_score(labels, multimodal_probabilities))
    difference_interval = _bootstrap_group_auc_difference(
        labels=labels,
        groups=group_array,
        mechanical_probabilities=mechanical_probabilities,
        multimodal_probabilities=multimodal_probabilities,
    )
    future_difference = np.asarray(paired_future_error_change, dtype=np.float64)
    gates = {
        "every_seed_has_observable_events": all(
            count > 0 for count in event_counts.values()
        ),
        "multimodal_auc_exceeds_chance": multimodal_auc > 0.5,
        "gaze_adds_information_after_mechanical_matching": (
            difference_interval[0] > 0.0
        ),
    }
    report = {
        "scope": "event_aligned_gaze_early_information_audit",
        "training_started": False,
        "scenario": attention_low.name,
        "seeds": list(SEEDS),
        "future_horizon_seconds": FUTURE_SECONDS,
        "matching": (
            "within-run nearest stable-normal observation using deployable "
            "mechanical features; each normal observation used at most once"
        ),
        "policy_observation_features": feature_names,
        "gaze_feature_names": [feature_names[index] for index in gaze_indices],
        "matched_pair_count": len(event_array),
        "event_count_by_seed": event_counts,
        "mean_standardized_mechanical_pair_distance": float(
            np.mean(pair_distances)
        ),
        "classification": {
            "mechanical_grouped_auc": mechanical_auc,
            "multimodal_grouped_auc": multimodal_auc,
            "multimodal_minus_mechanical_auc": (
                multimodal_auc - mechanical_auc
            ),
            "group_bootstrap_95_interval": difference_interval,
        },
        "future_tracking_error_change_event_minus_matched_normal_m": {
            "mean": float(np.mean(future_difference)),
            "pair_bootstrap_95_interval": _bootstrap_pair_mean_interval(
                future_difference
            ),
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "evidence_boundary": (
            "This validates temporal information in the declared simulator, "
            "not a clinical attention label or patient-population effect size."
        ),
    }
    output = (
        ROOT
        / "reports"
        / "E0_GAZE_EVENT_EARLY_INFORMATION_AUDIT.json"
    )
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps(report["classification"], indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
