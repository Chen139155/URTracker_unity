"""Audit actor and critic only at registered macro-action boundaries."""

from __future__ import annotations

import argparse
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


def _critic_values(model, observation: np.ndarray, actions: np.ndarray) -> np.ndarray:
    observations = np.repeat(observation[None, :], len(actions), axis=0)
    with torch.no_grad():
        observation_tensor = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=model.device,
        )
        action_tensor = torch.as_tensor(
            actions,
            dtype=torch.float32,
            device=model.device,
        )
        q_values = model.critic(observation_tensor, action_tensor)
        minimum_q = torch.minimum(q_values[0], q_values[1])
    return minimum_q.detach().cpu().numpy().reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    parser.add_argument("--action-grid-size", type=int, default=101)
    args = parser.parse_args()
    if args.action_grid_size < 3:
        raise ValueError("action grid size must be at least three")

    base = args.directory / args.model_name
    config_path = base.with_suffix(".config.json")
    training_path = base.with_suffix(".training.json")
    config = V10EnvConfig.from_json(config_path)
    training = json.loads(training_path.read_text(encoding="utf-8"))
    model, metadata = load_validated_sac(
        model_path=base.with_suffix(".zip"),
        metadata_path=base.with_suffix(".metadata.json"),
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    hold_steps = int(training["physical_outer_steps_per_macro_transition"])
    contract = ActionContract(config.action_profile)
    if contract.dimension != 1:
        raise ValueError("macro actor-critic audit requires one action")
    action_grid = np.linspace(
        -1.0, 1.0, args.action_grid_size, dtype=np.float32
    )[:, None]
    scenarios = {
        scenario.name: scenario
        for scenario in one_factor_scenarios()
        if scenario.name
        in (
            "ability_low",
            "ability_high",
            "engagement_low",
            "engagement_high",
            "attention_low",
            "attention_high",
        )
    }

    rows: list[dict[str, object]] = []
    for scenario_name, scenario in scenarios.items():
        for seed in args.seeds:
            env = V10AssistEnv(config, seed=seed)
            observation, info = env.reset(
                seed=seed,
                options=scenario.reset_options(),
            )
            decision_index = 0
            while True:
                actor_action, _ = model.predict(observation, deterministic=True)
                actor_action = np.asarray(actor_action, dtype=np.float32).reshape(1)
                q_grid = _critic_values(model, observation, action_grid)
                best_index = int(np.argmax(q_grid))
                critic_action = action_grid[best_index]
                actor_q = float(
                    _critic_values(model, observation, actor_action[None, :])[0]
                )
                slope_step = 0.02
                lower = np.clip(actor_action - slope_step, -1.0, 1.0)
                upper = np.clip(actor_action + slope_step, -1.0, 1.0)
                slope = float(
                    (
                        _critic_values(model, observation, upper[None, :])[0]
                        - _critic_values(model, observation, lower[None, :])[0]
                    )
                    / float(upper[0] - lower[0])
                )
                rows.append(
                    {
                        "scenario": scenario_name,
                        "seed": seed,
                        "decision_index": decision_index,
                        "actor_delta_k": float(
                            contract.normalized_to_residual(actor_action)[0]
                        ),
                        "critic_best_delta_k": float(
                            contract.normalized_to_residual(critic_action)[0]
                        ),
                        "critic_q_advantage_over_actor": float(
                            q_grid[best_index] - actor_q
                        ),
                        "local_critic_q_slope_at_actor": slope,
                        "normalized_observation": observation.tolist(),
                    }
                )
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
        actor = np.asarray([row["actor_delta_k"] for row in selected])
        critic = np.asarray([row["critic_best_delta_k"] for row in selected])
        slopes = np.asarray(
            [row["local_critic_q_slope_at_actor"] for row in selected]
        )
        aggregate[scenario_name] = {
            "sample_count": len(selected),
            "mean_actor_delta_k": float(np.mean(actor)),
            "actor_positive_fraction": float(np.mean(actor > 0.0)),
            "mean_critic_best_delta_k": float(np.mean(critic)),
            "critic_best_positive_fraction": float(np.mean(critic > 0.0)),
            "actor_critic_same_sign_fraction": float(
                np.mean(np.sign(actor) == np.sign(critic))
            ),
            "mean_critic_q_advantage_over_actor": float(
                np.mean(
                    [row["critic_q_advantage_over_actor"] for row in selected]
                )
            ),
            "mean_local_critic_q_slope_at_actor": float(np.mean(slopes)),
            "local_critic_q_slope_positive_fraction": float(
                np.mean(slopes > 0.0)
            ),
        }
    report = {
        "scope": "macro_decision_boundary_actor_critic_diagnostic",
        "model_metadata": metadata,
        "action_horizon_seconds": training["action_horizon_seconds"],
        "physical_outer_steps_per_macro_transition": hold_steps,
        "seeds": args.seeds,
        "aggregate": aggregate,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
