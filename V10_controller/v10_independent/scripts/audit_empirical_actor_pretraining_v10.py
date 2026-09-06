"""Audit actor cloning from held-out paired empirical best actions."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from stable_baselines3 import SAC


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_env.macro_action import DiscountedActionRepeatWrapper  # noqa: E402
from v10_policy.paired_critic_pretraining import (  # noqa: E402
    collect_paired_response_dataset,
    pretrain_sac_actor_from_empirical_best_actions,
    summarize_actor_against_empirical_grid,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--critic-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=2)
    parser.add_argument("--validation-groups", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=2_000)
    args = parser.parse_args()

    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=24.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_coupled_d_fixed_m_dk_m080_p100",
        reward_action_smoothness_weight=0.0,
    )
    train = collect_paired_response_dataset(
        config=config,
        groups_per_scenario=args.train_groups,
        seed=7101,
    )
    validation = collect_paired_response_dataset(
        config=config,
        groups_per_scenario=args.validation_groups,
        seed=8101,
    )
    repeat_steps = int(round(1.5 / config.outer_dt))
    env = DiscountedActionRepeatWrapper(
        V10AssistEnv(config, seed=9101),
        repeat_steps=repeat_steps,
        micro_discount_gamma=config.reward_discount_gamma,
    )
    model = SAC.load(args.critic_model, env=env, device="cpu")
    contract = ActionContract(config.action_profile)
    before = summarize_actor_against_empirical_grid(
        model=model,
        dataset=validation,
        action_contract=contract,
    )
    fit = pretrain_sac_actor_from_empirical_best_actions(
        model=model,
        dataset=train,
        gradient_steps=args.gradient_steps,
        seed=47,
    )
    train_summary = summarize_actor_against_empirical_grid(
        model=model,
        dataset=train,
        action_contract=contract,
    )
    validation_summary = summarize_actor_against_empirical_grid(
        model=model,
        dataset=validation,
        action_contract=contract,
    )
    aggregate = validation_summary["aggregate"]
    gates = {
        "supervised_actor_loss_decreased": (
            fit["final_mean_loss"] < fit["initial_mean_loss"]
        ),
        "held_out_empirical_regret_decreased": (
            validation_summary["mean_empirical_regret"]
            < before["mean_empirical_regret"]
        ),
        "held_out_low_ability_actor_positive": (
            aggregate["ability_low"]["mean_actor_residual_action"] > 0.0
        ),
        "held_out_capable_low_attention_actor_negative": (
            aggregate["capable_attention_low"][
                "mean_actor_residual_action"
            ]
            < 0.0
        ),
        "held_out_capable_low_engagement_actor_negative": (
            aggregate["capable_engagement_low_attention_not_low"][
                "mean_actor_residual_action"
            ]
            < 0.0
        ),
        "no_unsupported_boundary_action": (
            validation_summary["unsupported_boundary_action_fraction"] == 0.0
        ),
    }
    report = {
        "scope": "empirical_paired_best_action_supervised_actor_smoke",
        "online_sac_steps": 0,
        "critic_model": str(args.critic_model.resolve()),
        "train_groups_per_scenario": args.train_groups,
        "validation_groups_per_scenario": args.validation_groups,
        "actor_fit": fit,
        "validation_before_pretraining": before,
        "train_after_pretraining": train_summary,
        "validation_after_pretraining": validation_summary,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    model.save(str(args.output.with_suffix(".actor_model.zip")))
    env.close()
    print(args.output)
    print(json.dumps(aggregate, indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
