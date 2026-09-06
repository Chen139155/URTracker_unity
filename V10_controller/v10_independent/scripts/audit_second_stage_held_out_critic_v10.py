"""Fit and audit a critic for the candidate second-stage decision only."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import SAC


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.second_stage_dataset import (  # noqa: E402
    SecondStageResponseDataset,
    load_second_stage_response_dataset,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_env.macro_action import DiscountedActionRepeatWrapper  # noqa: E402
from v10_policy.paired_critic_pretraining import (  # noqa: E402
    PairedResponseDataset,
    critic_values,
    pretrain_sac_critic,
)


TRAIN = ROOT / "reports" / "E1_SECOND_STAGE_HELD_OUT_TRAIN_4GROUP_DATASET.npz"
VALIDATION = (
    ROOT / "reports" / "E1_SECOND_STAGE_HELD_OUT_VALIDATION_2GROUP_DATASET.npz"
)
OUTPUT = ROOT / "reports" / "E1_SECOND_STAGE_HELD_OUT_CRITIC_SMOKE.json"
MODEL = ROOT / "reports" / "E1_SECOND_STAGE_HELD_OUT_CRITIC_SMOKE.critic_model.zip"
GRID = np.asarray([-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.00])
COMPARISON_RANGE_M = 0.050


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _as_legacy(dataset: SecondStageResponseDataset) -> PairedResponseDataset:
    recovery = np.asarray(
        [name == "single_lapse_then_recovery" for name in dataset.profile_names],
        dtype=np.float32,
    )
    return PairedResponseDataset(
        observations=dataset.observations,
        normalized_actions=dataset.normalized_actions,
        macro_returns=dataset.discounted_returns,
        scenario_names=dataset.profile_names,
        episode_seeds=dataset.state_ids,
        simulation_seeds=dataset.group_seeds,
        group_indices=dataset.group_indices,
        abilities=dataset.abilities,
        engagement_levels=dataset.low_recruitment_fractions,
        attention_levels=recovery,
        residual_actions=dataset.residual_actions,
        checkpoint_wait_seconds=np.zeros(dataset.sample_count, dtype=np.float32),
        checkpoint_time_seconds=np.full(
            dataset.sample_count, 3.12, dtype=np.float32
        ),
        checkpoint_gaze_relative_error=np.zeros(
            dataset.sample_count, dtype=np.float32
        ),
        checkpoint_gaze_deviated=~recovery.astype(np.bool_),
    )


def _rank_correlation(measured: np.ndarray, predicted: np.ndarray) -> float:
    measured_rank = np.argsort(np.argsort(measured)).astype(np.float64)
    predicted_rank = np.argsort(np.argsort(predicted)).astype(np.float64)
    return float(np.corrcoef(measured_rank, predicted_rank)[0, 1])


def _evaluate(
    model: SAC,
    dataset: SecondStageResponseDataset,
) -> dict:
    predicted = critic_values(
        model,
        dataset.observations,
        dataset.normalized_actions,
    )
    state_rows = {}
    selected_indices = []
    oracle_indices = []
    rank_correlations = []
    for state_id in np.unique(dataset.state_ids):
        indices = np.flatnonzero(dataset.state_ids == state_id)
        order = np.argsort(dataset.residual_actions[indices])
        indices = indices[order]
        measured = dataset.discounted_returns[indices]
        estimates = predicted[indices]
        selected = int(indices[int(np.argmax(estimates))])
        oracle = int(indices[int(np.argmax(measured))])
        selected_indices.append(selected)
        oracle_indices.append(oracle)
        rank_correlations.append(_rank_correlation(measured, estimates))
        state_rows[int(state_id)] = {
            "indices": indices,
            "selected_index": selected,
            "oracle_index": oracle,
        }

    pair_rows = []
    profile_array = np.asarray(dataset.profile_names)
    for pair_id in np.unique(dataset.pair_ids):
        pair_indices = np.flatnonzero(dataset.pair_ids == pair_id)
        states = np.unique(dataset.state_ids[pair_indices])
        if len(states) != 2:
            raise ValueError("a response pair must contain exactly two states")
        selected = [state_rows[int(state)]["selected_index"] for state in states]
        conditional_value = float(np.mean(dataset.discounted_returns[selected]))
        state_action_returns = []
        for state in states:
            indices = state_rows[int(state)]["indices"]
            state_action_returns.append(dataset.discounted_returns[indices])
        shared_values = np.mean(np.stack(state_action_returns), axis=0)
        best_shared_value = float(np.max(shared_values))
        first = int(pair_indices[0])
        pair_rows.append(
            {
                "pair_id": int(pair_id),
                "group_index": int(dataset.group_indices[first]),
                "ability": float(dataset.abilities[first]),
                "low_recruitment_fraction": float(
                    dataset.low_recruitment_fractions[first]
                ),
                "initial_phase_rad": float(dataset.initial_phases_rad[first]),
                "selected_delta_k_by_profile": {
                    str(profile_array[index]): float(dataset.residual_actions[index])
                    for index in selected
                },
                "measured_conditional_value": conditional_value,
                "best_measured_shared_value": best_shared_value,
                "measured_response_conditioned_gain": (
                    conditional_value - best_shared_value
                ),
            }
        )

    selected_indices = np.asarray(selected_indices, dtype=np.int64)
    oracle_indices = np.asarray(oracle_indices, dtype=np.int64)
    selected_residuals = dataset.residual_actions[selected_indices]
    oracle_residuals = dataset.residual_actions[oracle_indices]
    selected_boundary = np.isclose(selected_residuals, GRID[0]) | np.isclose(
        selected_residuals, GRID[-1]
    )
    oracle_boundary = np.isclose(oracle_residuals, GRID[0]) | np.isclose(
        oracle_residuals, GRID[-1]
    )
    gains = np.asarray(
        [row["measured_response_conditioned_gain"] for row in pair_rows],
        dtype=np.float64,
    )
    by_ability = {}
    for ability in sorted(set(float(value) for value in dataset.abilities)):
        subset = [row for row in pair_rows if np.isclose(row["ability"], ability)]
        by_ability[str(ability)] = {
            "pair_count": len(subset),
            "mean_measured_gain": float(
                np.mean([row["measured_response_conditioned_gain"] for row in subset])
            ),
            "median_measured_gain": float(
                np.median([row["measured_response_conditioned_gain"] for row in subset])
            ),
        }
    return {
        "critic_outputs_finite": bool(np.all(np.isfinite(predicted))),
        "within_state_rank_correlation": {
            "minimum": float(np.min(rank_correlations)),
            "median": float(np.median(rank_correlations)),
            "mean": float(np.mean(rank_correlations)),
            "maximum": float(np.max(rank_correlations)),
        },
        "measured_response_conditioned_gain": {
            "minimum": float(np.min(gains)),
            "median": float(np.median(gains)),
            "mean": float(np.mean(gains)),
            "maximum": float(np.max(gains)),
            "positive_fraction": float(np.mean(gains > 0.0)),
        },
        "critic_selected_boundary_fraction": float(np.mean(selected_boundary)),
        "oracle_boundary_fraction": float(np.mean(oracle_boundary)),
        "all_selected_within_comparison_range": bool(
            np.all(dataset.maximum_tracking_errors_m[selected_indices] <= COMPARISON_RANGE_M)
        ),
        "any_selected_robot_force_limit": bool(
            np.any(dataset.robot_force_limited[selected_indices])
        ),
        "any_selected_numerical_failure": bool(
            np.any(dataset.numerical_failure[selected_indices])
        ),
        "by_ability": by_ability,
        "pair_rows": pair_rows,
    }


def main() -> None:
    train_hash = _sha256(TRAIN)
    validation_hash = _sha256(VALIDATION)
    train = load_second_stage_response_dataset(TRAIN)
    validation = load_second_stage_response_dataset(VALIDATION)
    train.validate(GRID)
    validation.validate(GRID)
    train_groups = set(int(value) for value in train.group_seeds)
    validation_groups = set(int(value) for value in validation.group_seeds)
    train_phases = set(float(value) for value in train.initial_phases_rad)
    validation_phases = set(float(value) for value in validation.initial_phases_rad)
    data_gates = {
        "train_has_four_root_seed_groups": train.independent_group_count == 4,
        "validation_has_two_root_seed_groups": validation.independent_group_count == 2,
        "root_seed_groups_are_disjoint": train_groups.isdisjoint(validation_groups),
        "training_and_validation_phases_are_disjoint": all(
            not any(np.isclose(value, other) for other in validation_phases)
            for value in train_phases
        ),
        "all_train_returns_finite": bool(np.all(np.isfinite(train.discounted_returns))),
        "all_validation_returns_finite": bool(
            np.all(np.isfinite(validation.discounted_returns))
        ),
        "no_dataset_numerical_failure": not bool(
            np.any(train.numerical_failure) or np.any(validation.numerical_failure)
        ),
        "no_dataset_robot_force_limit": not bool(
            np.any(train.robot_force_limited) or np.any(validation.robot_force_limited)
        ),
        "source_datasets_unchanged": (
            train_hash == _sha256(TRAIN) and validation_hash == _sha256(VALIDATION)
        ),
    }
    if not all(data_gates.values()):
        report = {
            "scope": "second_stage_held_out_critic_precheck",
            "training_started": False,
            "critic_started": False,
            "actor_started": False,
            "online_sac_steps": 0,
            "data_gates": data_gates,
            "all_gates_passed": False,
            "decision": "stop before critic fitting",
        }
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        raise SystemExit(2)

    config_path = ROOT / "configs" / "v10_default.yaml"
    base = V10EnvConfig.from_yaml(config_path)
    config = replace(base, episode_seconds=6.0)
    repeat_steps = int(round(1.0 / config.outer_dt))
    env = DiscountedActionRepeatWrapper(
        V10AssistEnv(config, seed=20260803),
        repeat_steps=repeat_steps,
        micro_discount_gamma=config.reward_discount_gamma,
    )
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=1_000,
        learning_starts=0,
        batch_size=128,
        tau=0.005,
        gamma=config.reward_discount_gamma**repeat_steps,
        train_freq=1,
        gradient_steps=1,
        ent_coef=0.01,
        target_entropy=-1.0,
        policy_kwargs={"net_arch": [128, 128]},
        seed=47,
        device="cpu",
        verbose=0,
    )
    before = _evaluate(model, validation)
    fit = pretrain_sac_critic(
        model=model,
        dataset=_as_legacy(train),
        gradient_steps=2_000,
        batch_size=128,
        learning_rate=3e-4,
        seed=47,
    )
    after = _evaluate(model, validation)
    model.save(str(MODEL))
    env.close()
    gains = after["measured_response_conditioned_gain"]
    rank = after["within_state_rank_correlation"]
    critic_gates = {
        "critic_fit_loss_decreased": fit["final_mean_loss"] < fit["initial_mean_loss"],
        "critic_outputs_finite": after["critic_outputs_finite"],
        "held_out_mean_rank_correlation_positive": rank["mean"] > 0.0,
        "held_out_mean_measured_gain_positive": gains["mean"] > 0.0,
        "held_out_median_measured_gain_positive": gains["median"] > 0.0,
        "critic_does_not_add_boundary_selection": (
            after["critic_selected_boundary_fraction"]
            <= after["oracle_boundary_fraction"]
            and after["critic_selected_boundary_fraction"] < 1.0
        ),
        "all_selected_outcomes_within_comparison_range": after[
            "all_selected_within_comparison_range"
        ],
        "no_selected_robot_force_limit": not after["any_selected_robot_force_limit"],
        "no_selected_numerical_failure": not after["any_selected_numerical_failure"],
    }
    report = {
        "scope": "second_stage_held_out_critic_smoke",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_SECOND_STAGE_HELD_OUT_LEARNER_CONTRACT.md",
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "train_dataset": str(TRAIN.resolve()),
        "train_dataset_sha256": train_hash,
        "validation_dataset": str(VALIDATION.resolve()),
        "validation_dataset_sha256": validation_hash,
        "critic_model": str(MODEL.resolve()),
        "critic_model_sha256": _sha256(MODEL),
        "training_started": True,
        "critic_started": True,
        "actor_started": False,
        "online_sac_steps": 0,
        "gradient_steps": 2_000,
        "data_gates": data_gates,
        "fit": fit,
        "validation_before_fit": before,
        "validation_after_fit": after,
        "critic_gates": critic_gates,
        "all_gates_passed": bool(all(data_gates.values()) and all(critic_gates.values())),
        "decision": (
            "critic smoke passes; extend untouched validation before any actor fit"
            if all(critic_gates.values())
            else "stop before validation extension, actor fitting, replay supplementation, and online SAC"
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)
    print(
        json.dumps(
            {
                "fit": fit,
                "validation_before_fit": {
                    key: value for key, value in before.items() if key != "pair_rows"
                },
                "validation_after_fit": {
                    key: value for key, value in after.items() if key != "pair_rows"
                },
                "critic_gates": critic_gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
