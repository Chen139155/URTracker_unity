"""Offline A/B/C history sufficiency diagnostic using the existing 2,800 transitions."""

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
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)


SOURCE_REPORT = ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.json"
CONTINUATION_REPORT = ROOT / "reports" / "E1_K30_CURRENT_POLICY_COVERAGE_CONTINUATION.json"
CONTRACT = ROOT / "docs" / "V10_K30_INPUT_INFORMATION_SUFFICIENCY_DIAGNOSTIC_CONTRACT.md"
LEDGER = ROOT / "docs" / "V10_K30_INPUT_INFORMATION_SUFFICIENCY_LAYER1_DECISION_LEDGER.md"
REPORT = ROOT / "reports" / "E1_K30_INPUT_INFORMATION_SUFFICIENCY_LAYER1.json"

NEIGHBOUR_COUNTS = (5, 10, 20)
TRACKING_BOUNDARY = 0.5
EXPECTED_TRAINING_GAZE_SOURCES = (0, 1, 6, 7, 16, 22, 23, 26)
EXPECTED_VALIDATION_GAZE_SOURCES = (49, 51)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _task_local_endpoint_velocity(
    *,
    endpoint_velocity_xy: np.ndarray,
    target_position_xy: np.ndarray,
    target_velocity_xy: np.ndarray,
    center_xy: np.ndarray,
    velocity_scale: float,
) -> np.ndarray:
    radial_vector = np.asarray(target_position_xy, dtype=np.float64) - center_xy
    radial_norm = float(np.linalg.norm(radial_vector))
    if radial_norm <= 1e-12:
        raise ValueError("target position cannot define the task radial direction")
    radial = radial_vector / radial_norm
    tangent = np.asarray([-radial[1], radial[0]], dtype=np.float64)
    if float(np.dot(tangent, target_velocity_xy)) < 0.0:
        tangent = -tangent
    endpoint_velocity = np.asarray(endpoint_velocity_xy, dtype=np.float64)
    return np.clip(
        np.asarray(
            [
                float(np.dot(endpoint_velocity, radial)) / velocity_scale,
                float(np.dot(endpoint_velocity, tangent)) / velocity_scale,
            ],
            dtype=np.float64,
        ),
        -1.0,
        1.0,
    )


def _episode_state_sequences(
    episode: dict[str, Any], *, center_xy: np.ndarray, velocity_scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trace = episode["decision_trace"]
    if len(trace) != 50:
        raise RuntimeError("input diagnostic requires complete 50-decision episodes")
    observations = [np.asarray(trace[0]["start_observation"], dtype=np.float64)]
    endpoint_velocities = [np.zeros(2, dtype=np.float64)]
    actions: list[int] = []
    for row in trace:
        observations.append(np.asarray(row["next_observation"], dtype=np.float64))
        actions.append(int(row["requested_action_index"]))
        endpoint_velocities.append(
            _task_local_endpoint_velocity(
                endpoint_velocity_xy=np.asarray(
                    row["endpoint_velocity_trace_mps"][-1], dtype=np.float64
                ),
                target_position_xy=np.asarray(
                    row["target_position_trace_m"][-1], dtype=np.float64
                ),
                target_velocity_xy=np.asarray(
                    row["target_velocity_trace_mps"][-1], dtype=np.float64
                ),
                center_xy=center_xy,
                velocity_scale=velocity_scale,
            )
        )
    observation_array = np.asarray(observations, dtype=np.float64)
    velocity_array = np.asarray(endpoint_velocities, dtype=np.float64)
    action_array = np.asarray(actions, dtype=np.int64)
    if observation_array.shape != (51, 13) or velocity_array.shape != (51, 2):
        raise RuntimeError("unexpected episode state sequence shape")
    return observation_array, velocity_array, action_array


def _history_feature(
    *,
    observations: np.ndarray,
    endpoint_velocities: np.ndarray,
    actions: np.ndarray,
    decision_index: int,
    history_steps: int,
    include_endpoint_velocity: bool,
) -> np.ndarray:
    observation_dim = 13 + (2 if include_endpoint_velocity else 0)
    history_observations = np.zeros(
        (history_steps, observation_dim), dtype=np.float64
    )
    previous_residuals = np.zeros(history_steps, dtype=np.float64)
    valid = np.zeros(history_steps, dtype=np.float64)
    first_state = max(0, decision_index - history_steps + 1)
    state_indices = list(range(first_state, decision_index + 1))
    destination_start = history_steps - len(state_indices)
    for offset, state_index in enumerate(state_indices, start=destination_start):
        history_observations[offset, :13] = observations[state_index]
        if include_endpoint_velocity:
            history_observations[offset, 13:] = endpoint_velocities[state_index]
        if state_index > 0:
            previous_residuals[offset] = float(
                base.RESIDUAL_GRID[int(actions[state_index - 1])]
            )
        valid[offset] = 1.0
    return np.concatenate(
        [history_observations.reshape(-1), previous_residuals, valid]
    )


def _items_from_episodes(
    episodes: list[dict[str, Any]], *, source_artifact: str, config: Any
) -> list[dict[str, Any]]:
    center = np.asarray(
        [config.trajectory.center_x_m, config.trajectory.center_y_m],
        dtype=np.float64,
    )
    velocity_scale = float(
        2.0
        * np.pi
        * config.trajectory.radius_m
        / min(config.trajectory.training_period_range_seconds)
    )
    items: list[dict[str, Any]] = []
    for episode_ordinal, episode in enumerate(episodes):
        observations, endpoint_velocities, actions = _episode_state_sequences(
            episode, center_xy=center, velocity_scale=velocity_scale
        )
        gaze_source = int(episode["gaze_source_sequence_index"])
        for decision_index, row in enumerate(episode["decision_trace"]):
            action_index = int(row["requested_action_index"])
            if action_index != int(actions[decision_index]):
                raise RuntimeError("action sequence is not aligned")
            items.append(
                {
                    "source_artifact": source_artifact,
                    "episode_ordinal": int(episode_ordinal),
                    "episode_index": int(episode["episode_index"]),
                    "decision_index": int(decision_index),
                    "gaze_source": gaze_source,
                    "action_index": action_index,
                    "delta_k": float(base.RESIDUAL_GRID[action_index]),
                    "label": float(row["block_fraction_above_20mm"]),
                    "scheme_features": {
                        "A_current_4s": _history_feature(
                            observations=observations,
                            endpoint_velocities=endpoint_velocities,
                            actions=actions,
                            decision_index=decision_index,
                            history_steps=8,
                            include_endpoint_velocity=False,
                        ),
                        "B_endpoint_velocity_4s": _history_feature(
                            observations=observations,
                            endpoint_velocities=endpoint_velocities,
                            actions=actions,
                            decision_index=decision_index,
                            history_steps=8,
                            include_endpoint_velocity=True,
                        ),
                        "C_current_8s": _history_feature(
                            observations=observations,
                            endpoint_velocities=endpoint_velocities,
                            actions=actions,
                            decision_index=decision_index,
                            history_steps=16,
                            include_endpoint_velocity=False,
                        ),
                    },
                }
            )
    return items


def _nearest_indices(
    features: np.ndarray,
    actions: np.ndarray,
    sources: np.ndarray,
    max_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    neighbour_indices = np.full((len(features), max_k), -1, dtype=np.int64)
    neighbour_distances = np.full((len(features), max_k), np.inf, dtype=np.float64)
    for action_index in range(len(base.RESIDUAL_GRID)):
        selected = np.flatnonzero(actions == action_index)
        if not len(selected):
            continue
        matrix = features[selected]
        squared_norm = np.sum(matrix * matrix, axis=1)
        squared_distance = np.maximum(
            squared_norm[:, None]
            + squared_norm[None, :]
            - 2.0 * matrix @ matrix.T,
            0.0,
        ) / matrix.shape[1]
        same_source = sources[selected, None] == sources[selected][None, :]
        squared_distance[same_source] = np.inf
        if np.any(np.sum(np.isfinite(squared_distance), axis=1) < max_k):
            raise RuntimeError(
                f"fewer than {max_k} cross-source same-action neighbours"
            )
        local = np.argpartition(squared_distance, max_k - 1, axis=1)[:, :max_k]
        local_distance = np.take_along_axis(squared_distance, local, axis=1)
        order = np.argsort(local_distance, axis=1, kind="stable")
        local = np.take_along_axis(local, order, axis=1)
        local_distance = np.take_along_axis(local_distance, order, axis=1)
        neighbour_indices[selected] = selected[local]
        neighbour_distances[selected] = np.sqrt(local_distance)
    return neighbour_indices, neighbour_distances


def _metric_summary(
    labels: np.ndarray,
    neighbour_labels: np.ndarray,
    neighbour_distances: np.ndarray,
) -> dict[str, Any]:
    local_mean = np.mean(neighbour_labels, axis=1)
    local_std = np.std(neighbour_labels, axis=1)
    crosses_boundary = np.logical_and(
        np.any(neighbour_labels <= TRACKING_BOUNDARY, axis=1),
        np.any(neighbour_labels > TRACKING_BOUNDARY, axis=1),
    )
    actual_failure = labels > TRACKING_BOUNDARY
    false_feasible = np.logical_and(actual_failure, local_mean <= TRACKING_BOUNDARY)
    return {
        "query_count": int(len(labels)),
        "actual_failure_count": int(np.sum(actual_failure)),
        "mean_neighbour_distance_rms": float(np.mean(neighbour_distances)),
        "mean_local_outcome_std": float(np.mean(local_std)),
        "cross_boundary_neighbour_set_fraction": float(np.mean(crosses_boundary)),
        "local_mean_absolute_error": float(np.mean(np.abs(local_mean - labels))),
        "false_feasible_count": int(np.sum(false_feasible)),
        "false_feasible_rate_among_actual_failures": (
            float(np.mean(false_feasible[actual_failure]))
            if np.any(actual_failure)
            else None
        ),
    }


def _scheme_report(items: list[dict[str, Any]], scheme: str) -> dict[str, Any]:
    features = np.asarray(
        [item["scheme_features"][scheme] for item in items], dtype=np.float64
    )
    labels = np.asarray([item["label"] for item in items], dtype=np.float64)
    actions = np.asarray([item["action_index"] for item in items], dtype=np.int64)
    sources = np.asarray([item["gaze_source"] for item in items], dtype=np.int64)
    neighbours, distances = _nearest_indices(
        features, actions, sources, max(NEIGHBOUR_COUNTS)
    )
    by_k: dict[str, Any] = {}
    for k in NEIGHBOUR_COUNTS:
        chosen = neighbours[:, :k]
        chosen_labels = labels[chosen]
        chosen_distances = distances[:, :k]
        per_source = {
            str(source): _metric_summary(
                labels[sources == source],
                chosen_labels[sources == source],
                chosen_distances[sources == source],
            )
            for source in sorted(set(sources.tolist()))
        }
        macro_fields = (
            "mean_local_outcome_std",
            "cross_boundary_neighbour_set_fraction",
            "local_mean_absolute_error",
            "false_feasible_rate_among_actual_failures",
        )
        macro = {
            field: float(
                np.mean(
                    [
                        row[field]
                        for row in per_source.values()
                        if row[field] is not None
                    ]
                )
            )
            for field in macro_fields
        }
        by_k[str(k)] = {
            "pooled": _metric_summary(labels, chosen_labels, chosen_distances),
            "gaze_source_equal_weight": macro,
            "by_gaze_source": per_source,
        }
    return {
        "feature_dimension": int(features.shape[1]),
        "by_k": by_k,
        "features": features,
        "labels": labels,
        "actions": actions,
        "sources": sources,
    }


def _known_failure_report(
    *,
    training_items: list[dict[str, Any]],
    query_items: list[dict[str, Any]],
    scheme: str,
) -> list[dict[str, Any]]:
    training_features = np.asarray(
        [item["scheme_features"][scheme] for item in training_items], dtype=np.float64
    )
    training_actions = np.asarray(
        [item["action_index"] for item in training_items], dtype=np.int64
    )
    training_labels = np.asarray(
        [item["label"] for item in training_items], dtype=np.float64
    )
    rows: list[dict[str, Any]] = []
    for query in query_items:
        query_feature = np.asarray(query["scheme_features"][scheme], dtype=np.float64)
        candidates = np.flatnonzero(training_actions == query["action_index"])
        distances = np.sqrt(
            np.mean(
                (training_features[candidates] - query_feature[None, :]) ** 2,
                axis=1,
            )
        )
        ordered = candidates[np.argsort(distances, kind="stable")]
        row = {
            "episode_index": query["episode_index"],
            "decision_index": query["decision_index"],
            "gaze_source": query["gaze_source"],
            "action_index": query["action_index"],
            "delta_k": query["delta_k"],
            "actual_violation_fraction": query["label"],
            "by_k": {},
        }
        for k in NEIGHBOUR_COUNTS:
            chosen = ordered[:k]
            labels = training_labels[chosen]
            row["by_k"][str(k)] = {
                "local_mean": float(np.mean(labels)),
                "local_std": float(np.std(labels)),
                "local_fraction_above_0_5": float(
                    np.mean(labels > TRACKING_BOUNDARY)
                ),
                "local_mean_absolute_error": float(
                    abs(float(np.mean(labels)) - query["label"])
                ),
                "would_be_false_feasible": bool(
                    float(np.mean(labels)) <= TRACKING_BOUNDARY
                ),
                "distance_rms": np.sqrt(
                    np.mean(
                        (training_features[chosen] - query_feature[None, :]) ** 2,
                        axis=1,
                    )
                ).astype(float).tolist(),
            }
        rows.append(row)
    return rows


def _comparison_summary(schemes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    baseline = schemes["A_current_4s"]
    result: dict[str, Any] = {}
    for scheme in ("B_endpoint_velocity_4s", "C_current_8s"):
        rows: dict[str, Any] = {}
        for k in NEIGHBOUR_COUNTS:
            key = str(k)
            current = schemes[scheme]["by_k"][key]
            reference = baseline["by_k"][key]
            source_improvements: dict[str, int] = {}
            for metric in (
                "mean_local_outcome_std",
                "cross_boundary_neighbour_set_fraction",
                "local_mean_absolute_error",
                "false_feasible_rate_among_actual_failures",
            ):
                source_improvements[metric] = int(
                    sum(
                        current["by_gaze_source"][source][metric]
                        < reference["by_gaze_source"][source][metric]
                        for source in current["by_gaze_source"]
                        if current["by_gaze_source"][source][metric] is not None
                        and reference["by_gaze_source"][source][metric] is not None
                    )
                )
            rows[key] = {
                "equal_weight_difference_from_A": {
                    metric: float(
                        current["gaze_source_equal_weight"][metric]
                        - reference["gaze_source_equal_weight"][metric]
                    )
                    for metric in current["gaze_source_equal_weight"]
                },
                "gaze_sources_improved_out_of_8": source_improvements,
            }
        result[scheme] = rows
    return result


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    continuation = json.loads(CONTINUATION_REPORT.read_text(encoding="utf-8"))
    config = k30._temporary_k30_config()
    training_episodes = [
        *source["training"]["episodes"],
        *continuation["training_episodes"],
    ]
    training_items = _items_from_episodes(
        training_episodes, source_artifact="combined_training_replay", config=config
    )
    if len(training_items) != 2800:
        raise RuntimeError(f"expected 2800 transitions, got {len(training_items)}")
    training_sources = sorted({item["gaze_source"] for item in training_items})
    if training_sources != list(EXPECTED_TRAINING_GAZE_SOURCES):
        raise RuntimeError(f"unexpected training gaze sources: {training_sources}")

    validation_items = _items_from_episodes(
        continuation["validation"]["episodes"],
        source_artifact="continued_policy_validation",
        config=config,
    )
    validation_sources = sorted({item["gaze_source"] for item in validation_items})
    if validation_sources != list(EXPECTED_VALIDATION_GAZE_SOURCES):
        raise RuntimeError(f"unexpected validation gaze sources: {validation_sources}")
    known_failures = [
        item
        for item in validation_items
        if item["label"] > TRACKING_BOUNDARY
        and continuation["validation"]["episodes"][item["episode_ordinal"]][
            "decision_trace"
        ][item["decision_index"]]["policy_decision"]["selection_branch"]
        == "qualified_patient_support"
    ]
    if len(known_failures) != 4:
        raise RuntimeError(f"expected four remaining false-feasible cases, got {len(known_failures)}")

    scheme_names = (
        "A_current_4s",
        "B_endpoint_velocity_4s",
        "C_current_8s",
    )
    scheme_reports: dict[str, dict[str, Any]] = {}
    for scheme in scheme_names:
        internal = _scheme_report(training_items, scheme)
        scheme_reports[scheme] = {
            "feature_dimension": internal["feature_dimension"],
            "by_k": internal["by_k"],
            "known_remaining_false_feasible": _known_failure_report(
                training_items=training_items,
                query_items=known_failures,
                scheme=scheme,
            ),
        }

    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "offline input-information sufficiency layer-1 diagnostic",
        "learner_updates": 0,
        "simulation_steps": 0,
        "actor_training": False,
        "source_transition_count": len(training_items),
        "source_episode_count": len(training_episodes),
        "training_gaze_sources": training_sources,
        "validation_gaze_sources": validation_sources,
        "known_remaining_false_feasible_count": len(known_failures),
        "velocity_normalization": {
            "basis": "trajectory radial/tangential frame already used by the observation contract",
            "scale_mps": float(
                2.0
                * np.pi
                * config.trajectory.radius_m
                / min(config.trajectory.training_period_range_seconds)
            ),
            "clipping": [-1.0, 1.0],
            "initial_endpoint_velocity_mps": [0.0, 0.0],
        },
        "schemes": scheme_reports,
        "comparison_to_A": _comparison_summary(scheme_reports),
        "automatic_second_layer_started": False,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                SOURCE_REPORT,
                CONTINUATION_REPORT,
                CONTRACT,
                LEDGER,
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    report = run()
    compact = {
        "report": str(REPORT),
        "source_transition_count": report["source_transition_count"],
        "known_remaining_false_feasible_count": report[
            "known_remaining_false_feasible_count"
        ],
        "schemes": {
            name: {
                "feature_dimension": row["feature_dimension"],
                "equal_weight_by_k": {
                    k: values["gaze_source_equal_weight"]
                    for k, values in row["by_k"].items()
                },
            }
            for name, row in report["schemes"].items()
        },
        "comparison_to_A": report["comparison_to_A"],
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
