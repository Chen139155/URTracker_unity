"""Compare macro critic action contrasts with paired simulated returns."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.inference import load_validated_sac
from v10_policy.scenarios import one_factor_scenarios


def _critic_value(model, observation: np.ndarray, action: np.ndarray) -> float:
    with torch.no_grad():
        observation_tensor = torch.as_tensor(
            observation[None, :], dtype=torch.float32, device=model.device
        )
        action_tensor = torch.as_tensor(
            action[None, :], dtype=torch.float32, device=model.device
        )
        q_values = model.critic(observation_tensor, action_tensor)
        return float(torch.minimum(q_values[0], q_values[1]).cpu().item())


def _branch_return(
    env: V10AssistEnv,
    *,
    normalized_action: np.ndarray,
    steps: int,
    gamma: float,
) -> dict[str, float]:
    branch = copy.deepcopy(env)
    discount = 1.0
    totals = {
        "reward": 0.0,
        "tracking": 0.0,
        "robot_contribution": 0.0,
    }
    final_info: dict[str, object] = {}
    for _ in range(steps):
        _, reward, terminated, truncated, final_info = branch.step(
            normalized_action
        )
        totals["reward"] += discount * float(reward)
        totals["tracking"] += discount * float(final_info["r_tracking"])
        totals["robot_contribution"] += discount * float(
            final_info["r_robot_contribution"]
        )
        discount *= gamma
        if terminated or truncated:
            branch.close()
            raise RuntimeError("empirical macro branch ended before horizon")
    totals["final_error_m"] = float(
        final_info["raw_observation"]["e_current_m"]
    )
    branch.close()
    return totals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    parser.add_argument(
        "--decision-stride", type=int, default=4,
        help="Evaluate every Nth macro decision to bound diagnostic cost.",
    )
    args = parser.parse_args()
    if args.decision_stride <= 0:
        raise ValueError("decision stride must be positive")

    base = args.directory / args.model_name
    config_path = base.with_suffix(".config.json")
    training = json.loads(
        base.with_suffix(".training.json").read_text(encoding="utf-8")
    )
    config = V10EnvConfig.from_json(config_path)
    model, metadata = load_validated_sac(
        model_path=base.with_suffix(".zip"),
        metadata_path=base.with_suffix(".metadata.json"),
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    hold_steps = int(training["physical_outer_steps_per_macro_transition"])
    contract = ActionContract(config.action_profile)
    low_action = contract.residual_to_normalized([-0.40]).astype(np.float32)
    high_action = contract.residual_to_normalized([0.50]).astype(np.float32)
    scenarios = {
        scenario.name: scenario
        for scenario in one_factor_scenarios()
        if scenario.name in ("ability_low", "engagement_low", "attention_low")
    }

    rows: list[dict[str, float | int | str]] = []
    for scenario_name, scenario in scenarios.items():
        for seed in args.seeds:
            env = V10AssistEnv(config, seed=seed)
            observation, info = env.reset(
                seed=seed, options=scenario.reset_options()
            )
            decision_index = 0
            while True:
                if decision_index % args.decision_stride == 0:
                    low = _branch_return(
                        env,
                        normalized_action=low_action,
                        steps=hold_steps,
                        gamma=config.reward_discount_gamma,
                    )
                    high = _branch_return(
                        env,
                        normalized_action=high_action,
                        steps=hold_steps,
                        gamma=config.reward_discount_gamma,
                    )
                    critic_contrast = _critic_value(
                        model, observation, high_action
                    ) - _critic_value(model, observation, low_action)
                    rows.append(
                        {
                            "scenario": scenario_name,
                            "seed": seed,
                            "decision_index": decision_index,
                            "critic_high_minus_low_q": critic_contrast,
                            "empirical_high_minus_low_reward": (
                                high["reward"] - low["reward"]
                            ),
                            "empirical_high_minus_low_tracking": (
                                high["tracking"] - low["tracking"]
                            ),
                            "empirical_high_minus_low_robot_contribution": (
                                high["robot_contribution"]
                                - low["robot_contribution"]
                            ),
                            "empirical_high_minus_low_final_error_m": (
                                high["final_error_m"] - low["final_error_m"]
                            ),
                        }
                    )
                actor_action, _ = model.predict(observation, deterministic=True)
                actor_action = np.asarray(actor_action, dtype=np.float32).reshape(1)
                terminated = False
                truncated = False
                for _ in range(hold_steps):
                    observation, _, terminated, truncated, info = env.step(
                        actor_action
                    )
                    if terminated or truncated:
                        break
                decision_index += 1
                if terminated or truncated:
                    break
            env.close()

    aggregate: dict[str, dict[str, float | int]] = {}
    for scenario_name in scenarios:
        selected = [row for row in rows if row["scenario"] == scenario_name]
        critic = np.asarray(
            [row["critic_high_minus_low_q"] for row in selected], dtype=np.float64
        )
        empirical = np.asarray(
            [row["empirical_high_minus_low_reward"] for row in selected],
            dtype=np.float64,
        )
        aggregate[scenario_name] = {
            "sample_count": len(selected),
            "mean_critic_high_minus_low_q": float(np.mean(critic)),
            "critic_prefers_high_fraction": float(np.mean(critic > 0.0)),
            "mean_empirical_high_minus_low_reward": float(np.mean(empirical)),
            "empirical_high_better_fraction": float(np.mean(empirical > 0.0)),
            "critic_empirical_sign_agreement_fraction": float(
                np.mean(np.sign(critic) == np.sign(empirical))
            ),
            "critic_empirical_correlation": float(
                np.corrcoef(critic, empirical)[0, 1]
            ),
        }
    report = {
        "scope": "macro_critic_vs_paired_simulated_return_diagnostic",
        "model_metadata": metadata,
        "action_horizon_seconds": training["action_horizon_seconds"],
        "decision_stride": args.decision_stride,
        "seeds": args.seeds,
        "low_delta_k": -0.40,
        "high_delta_k": 0.50,
        "aggregate": aggregate,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
