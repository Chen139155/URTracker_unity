"""Audit uncertainty-aware pooled empirical actor initialization."""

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

from v10_bridge.action_contract import ActionContract  # noqa: E402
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
    pooled_bootstrap_action_targets,
    pretrain_sac_actor_from_pooled_targets,
    summarize_actor_relative_effects,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--critic-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=5)
    parser.add_argument("--validation-groups", type=int, default=2)
    parser.add_argument("--gradient-steps", type=int, default=2_000)
    parser.add_argument("--train-dataset", type=Path)
    parser.add_argument("--validation-dataset", type=Path)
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
            seed=7201,
        )
    )
    validation = (
        load_paired_response_dataset(args.validation_dataset)
        if args.validation_dataset is not None
        else collect_paired_response_dataset(
            config=config,
            groups_per_scenario=args.validation_groups,
            seed=8201,
        )
    )
    scenario_targets = pooled_bootstrap_action_targets(
        dataset=train,
        bootstrap_repetitions=5_000,
        seed=20260810,
    )
    contract = ActionContract(config.action_profile)
    target_rows = []
    for scenario_name, target in scenario_targets.items():
        index = train.scenario_names.index(scenario_name)
        target_rows.append(
            {
                "scenario": scenario_name,
                "ability": float(train.abilities[index]),
                "engagement": float(train.engagement_levels[index]),
                "attention": float(train.attention_levels[index]),
                "target_residual_action": float(
                    contract.normalized_to_residual(
                        [target["normalized_action"]]
                    )[0]
                ),
                "lower_boundary_winner_probability": float(
                    target["winner_probabilities"][0]
                ),
            }
        )
    abilities = sorted({row["ability"] for row in target_rows})
    engagements = sorted({row["engagement"] for row in target_rows})
    attentions = sorted({row["attention"] for row in target_rows})

    def target_for(*, ability: float, engagement: float, attention: float) -> float:
        matches = [
            row["target_residual_action"]
            for row in target_rows
            if np.isclose(row["ability"], ability)
            and np.isclose(row["engagement"], engagement)
            and np.isclose(row["attention"], attention)
        ]
        if len(matches) != 1:
            raise ValueError("factorial pooled target rows are incomplete")
        return float(matches[0])

    capable_abilities = abilities[1:]
    attention_differences = [
        target_for(
            ability=ability,
            engagement=engagement,
            attention=attentions[0],
        )
        - target_for(
            ability=ability,
            engagement=engagement,
            attention=attentions[-1],
        )
        for ability in capable_abilities
        for engagement in engagements
    ]
    engagement_differences = [
        target_for(
            ability=ability,
            engagement=engagements[0],
            attention=attention,
        )
        - target_for(
            ability=ability,
            engagement=engagements[-1],
            attention=attention,
        )
        for ability in capable_abilities
        for attention in attentions[1:]
    ]
    ability_differences = [
        target_for(
            ability=abilities[0],
            engagement=engagement,
            attention=attention,
        )
        - target_for(
            ability=abilities[-1],
            engagement=engagement,
            attention=attention,
        )
        for engagement in engagements
        for attention in attentions
    ]
    high_ability_rows = [
        row
        for row in target_rows
        if np.isclose(row["ability"], abilities[-1])
    ]
    target_audit = {
        "capable_low_attention_minus_high_mean": float(
            np.mean(attention_differences)
        ),
        "capable_low_engagement_minus_high_mean": float(
            np.mean(engagement_differences)
        ),
        "low_ability_minus_high_ability_mean": float(
            np.mean(ability_differences)
        ),
        "high_ability_mean_lower_boundary_winner_probability": float(
            np.mean(
                [
                    row["lower_boundary_winner_probability"]
                    for row in high_ability_rows
                ]
            )
        ),
        "rows": target_rows,
    }
    target_gates = {
        "capable_low_attention_target_has_less_assistance": (
            target_audit["capable_low_attention_minus_high_mean"] < 0.0
        ),
        "capable_low_engagement_target_has_less_assistance": (
            target_audit["capable_low_engagement_minus_high_mean"] < 0.0
        ),
        "low_ability_target_has_more_assistance": (
            target_audit["low_ability_minus_high_ability_mean"] > 0.0
        ),
        "high_ability_target_not_concentrated_at_lower_boundary": (
            target_audit[
                "high_ability_mean_lower_boundary_winner_probability"
            ]
            < 0.5
        ),
    }
    report_identity = {
        "project": "V10",
        "config_revision": config_revision,
        "config_sha256": sha256_file(config_path),
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
    }
    if not all(target_gates.values()):
        report = {
            "scope": "range_calibrated_pooled_target_precheck",
            **report_identity,
            "online_sac_steps": 0,
            "critic_model": str(args.critic_model.resolve()),
            "scenario_targets": scenario_targets,
            "target_audit": target_audit,
            "target_gates": target_gates,
            "all_gates_passed": False,
            "stopped_before_actor_pretraining": True,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(args.output)
        print(json.dumps(target_audit, indent=2))
        print(json.dumps(target_gates, indent=2))
        raise SystemExit(2)
    repeat_steps = int(round(1.5 / config.outer_dt))
    env = DiscountedActionRepeatWrapper(
        V10AssistEnv(config, seed=9201),
        repeat_steps=repeat_steps,
        micro_discount_gamma=config.reward_discount_gamma,
    )
    model = SAC.load(args.critic_model, env=env, device="cpu")
    before = summarize_actor_relative_effects(
        model=model,
        dataset=validation,
        action_contract=contract,
    )
    fit = pretrain_sac_actor_from_pooled_targets(
        model=model,
        dataset=train,
        scenario_targets=scenario_targets,
        gradient_steps=args.gradient_steps,
        seed=47,
    )
    train_summary = summarize_actor_relative_effects(
        model=model,
        dataset=train,
        action_contract=contract,
    )
    validation_summary = summarize_actor_relative_effects(
        model=model,
        dataset=validation,
        action_contract=contract,
    )
    attention_interval = validation_summary[
        "attention_low_minus_high"
    ]["bootstrap_95_interval"]
    engagement_interval = validation_summary[
        "engagement_low_minus_high"
    ]["bootstrap_95_interval"]
    ability_interval = validation_summary[
        "ability_low_minus_high"
    ]["bootstrap_95_interval"]
    gates = {
        "supervised_actor_loss_decreased": (
            fit["final_mean_loss"] < fit["initial_mean_loss"]
        ),
        "low_attention_has_less_assistance_than_high_attention": (
            attention_interval[1] < 0.0
        ),
        "low_engagement_has_less_assistance_than_high_engagement": (
            engagement_interval[1] < 0.0
        ),
        "low_ability_has_more_assistance_than_high_ability": (
            ability_interval[0] > 0.0
        ),
        "no_actor_boundary_concentration": (
            validation_summary["boundary_action_fraction_above_0_99"] == 0.0
        ),
    }
    model_path = args.output.with_suffix(".actor_model.zip")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    report = {
        "scope": "range_calibrated_pooled_actor_pretraining",
        **report_identity,
        "online_sac_steps": 0,
        "critic_model": str(args.critic_model.resolve()),
        "critic_model_sha256": sha256_file(args.critic_model),
        "actor_model": str(model_path.resolve()),
        "actor_model_sha256": sha256_file(model_path),
        "train_dataset": (
            str(args.train_dataset.resolve())
            if args.train_dataset is not None
            else None
        ),
        "validation_dataset": (
            str(args.validation_dataset.resolve())
            if args.validation_dataset is not None
            else None
        ),
        "train_dataset_sha256": (
            sha256_file(args.train_dataset)
            if args.train_dataset is not None
            else None
        ),
        "validation_dataset_sha256": (
            sha256_file(args.validation_dataset)
            if args.validation_dataset is not None
            else None
        ),
        "train_groups_per_scenario": args.train_groups,
        "validation_groups_per_scenario": args.validation_groups,
        "scenario_targets": scenario_targets,
        "target_audit": target_audit,
        "target_gates": target_gates,
        "actor_fit": fit,
        "validation_before_pretraining": before,
        "train_after_pretraining": train_summary,
        "validation_after_pretraining": validation_summary,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    env.close()
    print(args.output)
    print(json.dumps(validation_summary, indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
