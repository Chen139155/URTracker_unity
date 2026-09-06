"""Matched no-learning audit for persistent joint-capacity phenotypes."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.patient_phenotypes import build_joint_capacity_phenotypes
from v10_env.behavior import BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "E0_PATIENT_PHENOTYPE_OBSERVABILITY_SMOKE.json"
PERIODS = (8.0, 11.0)
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
BLOCK_STEPS = 25


def _signature(observations: np.ndarray) -> np.ndarray:
    blocks = observations[1:].reshape(-1, BLOCK_STEPS, observations.shape[1])
    error_norm = np.hypot(blocks[:, :, 5], blocks[:, :, 6])
    deployable = np.stack(
        (
            error_norm,
            blocks[:, :, 7],
            blocks[:, :, 8],
            blocks[:, :, 9],
            blocks[:, :, 10],
            blocks[:, :, 11],
            blocks[:, :, 12],
            blocks[:, :, 13],
            blocks[:, :, 14],
            blocks[:, :, 15],
        ),
        axis=-1,
    )
    return np.concatenate((deployable.mean(axis=1), deployable.std(axis=1)), axis=1).ravel()


def _run_case(
    base: V10EnvConfig,
    phenotype,
    *,
    period: float,
    phase: float,
    seed: int,
) -> tuple[dict[str, object], np.ndarray]:
    config = replace(phenotype.apply(base), episode_seconds=4.0)
    env = V10AssistEnv(config, seed=seed)
    observation, info = env.reset(
        seed=seed,
        options={
            "ability": 1.0,
            "behavior_profile": BehaviorProfile.STABLE_HIGH.value,
            "trajectory_period_seconds": period,
            "initial_phase_rad": phase,
        },
    )
    observations = [observation]
    errors = []
    active_forces = []
    interaction_forces = []
    active_limits = []
    robot_limits = []
    terminated_early = False
    zero_action = np.zeros(env.action_contract.dimension, dtype=np.float32)
    for _ in range(config.max_steps):
        observation, _, terminated, truncated, info = env.step(zero_action)
        observations.append(observation)
        errors.append(float(info["raw_observation"]["e_current_m"]))
        active_forces.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        interaction_forces.append(float(np.linalg.norm(info["interaction_force_n"])))
        active_limits.append(bool(info["patient_active_torque_limited"]))
        robot_limits.append(bool(info["robot_force_limited"]))
        if terminated:
            terminated_early = True
            break
        if truncated:
            break
    env.close()
    observation_array = np.asarray(observations, dtype=np.float64)
    row = {
        "phenotype": phenotype.name,
        "split": phenotype.split.value,
        "capacity_fractions": phenotype.capacity_fractions.tolist(),
        "maximum_active_joint_torque_n_m": list(
            config.patient.maximum_active_joint_torque_n_m
        ),
        "period_seconds": period,
        "phase_rad": phase,
        "seed": seed,
        "observation_count": int(observation_array.shape[0]),
        "mean_tracking_error_m": float(np.mean(errors)),
        "mean_patient_active_force_n": float(np.mean(active_forces)),
        "mean_interaction_force_n": float(np.mean(interaction_forces)),
        "active_torque_limit_fraction": float(np.mean(active_limits)),
        "any_robot_force_limit": bool(np.any(robot_limits)),
        "terminated_early": terminated_early,
        "all_observations_finite": bool(np.all(np.isfinite(observation_array))),
    }
    return row, _signature(observation_array)


def _nearest_centroid_accuracy(
    signatures: dict[tuple[str, int], np.ndarray],
    phenotype_names: tuple[str, ...],
    condition_count: int,
) -> tuple[float, list[dict[str, object]]]:
    predictions = []
    correct = 0
    total = 0
    for held_out in range(condition_count):
        centroids = {
            name: np.mean(
                [
                    signatures[(name, condition)]
                    for condition in range(condition_count)
                    if condition != held_out
                ],
                axis=0,
            )
            for name in phenotype_names
        }
        for name in phenotype_names:
            sample = signatures[(name, held_out)]
            distances = {
                candidate: float(np.linalg.norm(sample - centroid))
                for candidate, centroid in centroids.items()
            }
            predicted = min(distances, key=distances.get)
            correct += int(predicted == name)
            total += 1
            predictions.append(
                {
                    "held_out_condition": held_out,
                    "true": name,
                    "predicted": predicted,
                    "distance": distances[predicted],
                }
            )
    return correct / total, predictions


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    phenotypes = build_joint_capacity_phenotypes()
    rows = []
    signatures: dict[tuple[str, int], np.ndarray] = {}
    conditions = [
        (period, phase)
        for period in PERIODS
        for phase in PHASES
    ]
    for condition_index, (period, phase) in enumerate(conditions):
        seed = 2026080400 + condition_index
        for phenotype in phenotypes:
            row, signature = _run_case(
                base,
                phenotype,
                period=period,
                phase=phase,
                seed=seed,
            )
            rows.append(row)
            signatures[(phenotype.name, condition_index)] = signature

    phenotype_names = tuple(phenotype.name for phenotype in phenotypes)
    pair_distances = []
    collision_pairs = []
    for left_index, left in enumerate(phenotype_names):
        for right in phenotype_names[left_index + 1 :]:
            distances = [
                float(
                    np.linalg.norm(
                        signatures[(left, condition)]
                        - signatures[(right, condition)]
                    )
                    / math.sqrt(signatures[(left, condition)].size)
                )
                for condition in range(len(conditions))
            ]
            pair_distances.extend(distances)
            if all(distance <= 1.0e-8 for distance in distances):
                collision_pairs.append([left, right])

    accuracy, predictions = _nearest_centroid_accuracy(
        signatures,
        phenotype_names,
        len(conditions),
    )
    report = {
        "scope": "isolated joint-capacity phenotype observability smoke",
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "optimizer_steps": 0,
        "replay_steps": 0,
        "episode_seconds": 4.0,
        "conditions": [
            {"period_seconds": period, "phase_rad": phase}
            for period, phase in conditions
        ],
        "phenotypes": [
            {
                "name": phenotype.name,
                "split": phenotype.split.value,
                "capacity_fractions": phenotype.capacity_fractions.tolist(),
            }
            for phenotype in phenotypes
        ],
        "summary": {
            "episode_count": len(rows),
            "all_finite": all(row["all_observations_finite"] for row in rows),
            "early_termination_count": sum(
                int(row["terminated_early"]) for row in rows
            ),
            "robot_force_limit_episode_count": sum(
                int(row["any_robot_force_limit"]) for row in rows
            ),
            "exact_collision_pairs": collision_pairs,
            "matched_signature_distance_min": float(np.min(pair_distances)),
            "matched_signature_distance_median": float(np.median(pair_distances)),
            "matched_signature_distance_max": float(np.max(pair_distances)),
            "leave_one_condition_nearest_centroid_accuracy": accuracy,
            "chance_accuracy": 1.0 / len(phenotypes),
        },
        "rows": rows,
        "classification_predictions": predictions,
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
