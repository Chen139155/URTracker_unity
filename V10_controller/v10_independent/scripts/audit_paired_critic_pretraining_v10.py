"""Smoke-test supervised critic initialization on held-out paired states."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import SAC
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_env.macro_action import DiscountedActionRepeatWrapper  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.model_metadata import sha256_file  # noqa: E402
from v10_policy.paired_critic_pretraining import (  # noqa: E402
    collect_paired_response_dataset,
    load_paired_response_dataset,
    pretrain_sac_critic,
    save_paired_response_dataset,
    summarize_action_contrasts,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=2)
    parser.add_argument("--validation-groups", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=2_000)
    parser.add_argument("--train-dataset", type=Path)
    parser.add_argument("--validation-dataset", type=Path)
    parser.add_argument("--train-dataset-output", type=Path)
    parser.add_argument("--validation-dataset-output", type=Path)
    args = parser.parse_args()

    config_path = ROOT / "configs" / "v10_default.yaml"
    config_revision = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )["version"]
    config = replace(
        V10EnvConfig.from_yaml(config_path),
        episode_seconds=24.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_coupled_d_fixed_m_dk_m080_p100",
        reward_action_smoothness_weight=0.0,
    )
    train = (
        load_paired_response_dataset(args.train_dataset)
        if args.train_dataset is not None
        else collect_paired_response_dataset(
            config=config,
            groups_per_scenario=args.train_groups,
            seed=7101,
        )
    )
    validation = (
        load_paired_response_dataset(args.validation_dataset)
        if args.validation_dataset is not None
        else collect_paired_response_dataset(
            config=config,
            groups_per_scenario=args.validation_groups,
            seed=8101,
        )
    )
    if args.train_dataset_output is not None:
        save_paired_response_dataset(train, args.train_dataset_output)
    if args.validation_dataset_output is not None:
        save_paired_response_dataset(validation, args.validation_dataset_output)

    def dataset_alignment_audit(dataset):
        state_indices = np.asarray(
            [
                np.flatnonzero(dataset.episode_seeds == episode_seed)[0]
                for episode_seed in np.unique(dataset.episode_seeds)
            ],
            dtype=np.int64,
        )
        attention_levels = sorted(
            np.unique(dataset.attention_levels[state_indices])
        )
        attention_summary = {}
        for level in attention_levels:
            selected = state_indices[
                np.isclose(dataset.attention_levels[state_indices], level)
            ]
            attention_summary[f"{float(level):.2f}"] = {
                "state_count": len(selected),
                "mean_gaze_relative_error": float(
                    np.mean(dataset.checkpoint_gaze_relative_error[selected])
                ),
                "deviated_fraction": float(
                    np.mean(dataset.checkpoint_gaze_deviated[selected])
                ),
            }
        alignment_ok = True
        shared_seed_ok = True
        for group in np.unique(dataset.group_indices[state_indices]):
            selected = state_indices[
                dataset.group_indices[state_indices] == group
            ]
            alignment_ok &= (
                len(np.unique(dataset.checkpoint_time_seconds[selected])) == 1
            )
            shared_seed_ok &= (
                len(np.unique(dataset.simulation_seeds[selected])) == 1
            )
        action_counts = np.unique(
            dataset.episode_seeds,
            return_counts=True,
        )[1]
        return {
            "attention_summary": attention_summary,
            "time_aligned_within_group": bool(alignment_ok),
            "simulation_seed_shared_within_group": bool(shared_seed_ok),
            "actions_per_state": sorted(set(action_counts.tolist())),
            "all_returns_finite": bool(
                np.all(np.isfinite(dataset.macro_returns))
            ),
        }

    train_data_audit = dataset_alignment_audit(train)
    validation_data_audit = dataset_alignment_audit(validation)
    low_key = f"{float(np.min(train.attention_levels)):.2f}"
    high_key = f"{float(np.max(train.attention_levels)):.2f}"
    pooled_low_gaze = np.concatenate(
        [
            train.checkpoint_gaze_relative_error[
                np.isclose(train.attention_levels, np.min(train.attention_levels))
            ][:: len(np.unique(train.residual_actions))],
            validation.checkpoint_gaze_relative_error[
                np.isclose(
                    validation.attention_levels,
                    np.min(validation.attention_levels),
                )
            ][:: len(np.unique(validation.residual_actions))],
        ]
    )
    pooled_high_gaze = np.concatenate(
        [
            train.checkpoint_gaze_relative_error[
                np.isclose(train.attention_levels, np.max(train.attention_levels))
            ][:: len(np.unique(train.residual_actions))],
            validation.checkpoint_gaze_relative_error[
                np.isclose(
                    validation.attention_levels,
                    np.max(validation.attention_levels),
                )
            ][:: len(np.unique(validation.residual_actions))],
        ]
    )
    data_gates = {
        "train_time_aligned": train_data_audit["time_aligned_within_group"],
        "validation_time_aligned": validation_data_audit[
            "time_aligned_within_group"
        ],
        "train_shared_component_seed": train_data_audit[
            "simulation_seed_shared_within_group"
        ],
        "validation_shared_component_seed": validation_data_audit[
            "simulation_seed_shared_within_group"
        ],
        "all_returns_finite": (
            train_data_audit["all_returns_finite"]
            and validation_data_audit["all_returns_finite"]
        ),
        "low_attention_observed_gaze_error_above_high_attention": (
            float(np.mean(pooled_low_gaze))
            > float(np.mean(pooled_high_gaze))
        ),
    }
    data_audit = {
        "train": train_data_audit,
        "validation": validation_data_audit,
        "low_attention_key": low_key,
        "high_attention_key": high_key,
        "pooled_low_attention_mean_gaze_relative_error": float(
            np.mean(pooled_low_gaze)
        ),
        "pooled_high_attention_mean_gaze_relative_error": float(
            np.mean(pooled_high_gaze)
        ),
        "gates": data_gates,
    }
    if not all(data_gates.values()):
        report = {
            "scope": "time_aligned_paired_dataset_precheck",
            "project": "V10",
            "config_revision": config_revision,
            "config_sha256": sha256_file(config_path),
            "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "online_sac_steps": 0,
            "critic_pretraining_started": False,
            "data_audit": data_audit,
            "all_gates_passed": False,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(args.output)
        print(json.dumps(data_audit, indent=2))
        raise SystemExit(2)
    repeat_steps = int(round(1.5 / config.outer_dt))
    env = DiscountedActionRepeatWrapper(
        V10AssistEnv(config, seed=9101),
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
        gamma=config.reward_discount_gamma ** repeat_steps,
        train_freq=1,
        gradient_steps=1,
        ent_coef=0.01,
        target_entropy=-1.0,
        policy_kwargs={"net_arch": [128, 128]},
        seed=47,
        device="cpu",
        verbose=0,
    )
    before = summarize_action_contrasts(model=model, dataset=validation)
    fit = pretrain_sac_critic(
        model=model,
        dataset=train,
        gradient_steps=args.gradient_steps,
        seed=47,
    )
    train_summary = summarize_action_contrasts(model=model, dataset=train)
    validation_summary = summarize_action_contrasts(
        model=model,
        dataset=validation,
    )
    aggregate = validation_summary["aggregate"]
    gates = {
        "critic_fit_loss_decreased": (
            fit["final_mean_loss"] < fit["initial_mean_loss"]
        ),
        "held_out_contrast_correlation_positive": (
            validation_summary["overall_correlation"] > 0.0
        ),
        "held_out_low_ability_mean_direction_positive": (
            aggregate["ability_low"]["mean_critic_high_minus_low"] > 0.0
        ),
        "held_out_capable_low_attention_mean_direction_negative": (
            aggregate["capable_attention_low"][
                "mean_critic_high_minus_low"
            ]
            < 0.0
        ),
        "held_out_capable_low_engagement_mean_direction_negative": (
            aggregate["capable_engagement_low_attention_not_low"][
                "mean_critic_high_minus_low"
            ]
            < 0.0
        ),
    }
    model_path = args.output.with_suffix(".critic_model.zip")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    train_dataset_path = args.train_dataset or args.train_dataset_output
    validation_dataset_path = (
        args.validation_dataset or args.validation_dataset_output
    )
    report = {
        "scope": "range_calibrated_paired_macro_return_critic_pretraining",
        "project": "V10",
        "config_revision": config_revision,
        "config_sha256": sha256_file(config_path),
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_pretraining_started": True,
        "online_sac_steps": 0,
        "train_seed_family": 7101,
        "validation_seed_family": 8101,
        "train_groups_per_scenario": args.train_groups,
        "validation_groups_per_scenario": args.validation_groups,
        "train_samples": train.sample_count,
        "validation_samples": validation.sample_count,
        "critic_model": str(model_path.resolve()),
        "critic_model_sha256": sha256_file(model_path),
        "train_dataset": (
            str((args.train_dataset or args.train_dataset_output).resolve())
            if (args.train_dataset or args.train_dataset_output) is not None
            else None
        ),
        "validation_dataset": (
            str(
                (
                    args.validation_dataset
                    or args.validation_dataset_output
                ).resolve()
            )
            if (
                args.validation_dataset
                or args.validation_dataset_output
            ) is not None
            else None
        ),
        "train_dataset_sha256": (
            sha256_file(train_dataset_path)
            if train_dataset_path is not None
            else None
        ),
        "validation_dataset_sha256": (
            sha256_file(validation_dataset_path)
            if validation_dataset_path is not None
            else None
        ),
        "critic_fit": fit,
        "data_audit": data_audit,
        "validation_before_pretraining": before,
        "train_after_pretraining": train_summary,
        "validation_after_pretraining": validation_summary,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "maximum_train_event_wait_seconds": float(
            np.max(train.checkpoint_wait_seconds)
        ),
        "maximum_validation_event_wait_seconds": float(
            np.max(validation.checkpoint_wait_seconds)
        ),
        "train_checkpoint_time_range_seconds": [
            float(np.min(train.checkpoint_time_seconds)),
            float(np.max(train.checkpoint_time_seconds)),
        ],
        "validation_checkpoint_time_range_seconds": [
            float(np.min(validation.checkpoint_time_seconds)),
            float(np.max(validation.checkpoint_time_seconds)),
        ],
        "paired_collection_protocol": (
            "shared_component_seeds_and_time_aligned_attention_checkpoint"
        ),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    env.close()
    print(args.output)
    print(json.dumps(validation_summary["aggregate"], indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
