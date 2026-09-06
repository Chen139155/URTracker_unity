"""Compare actor commands with critic preferences on closed-loop states."""

from __future__ import annotations

import argparse
from dataclasses import replace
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
    parser.add_argument(
        "--output-name",
        default="closed_loop_actor_critic_audit.json",
    )
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--sample-stride", type=int, default=10)
    parser.add_argument("--action-grid-size", type=int, default=101)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[101, 102, 103],
    )
    args = parser.parse_args()
    if args.sample_stride <= 0:
        raise ValueError("sample stride must be positive")
    if args.action_grid_size < 3:
        raise ValueError("action grid size must be at least three")

    model_path = args.directory / f"{args.model_name}.zip"
    metadata_path = args.directory / f"{args.model_name}.metadata.json"
    config_path = args.directory / f"{args.model_name}.config.json"
    config = replace(
        V10EnvConfig.from_json(config_path),
        episode_seconds=args.episode_seconds,
    )
    model, metadata = load_validated_sac(
        model_path=model_path,
        metadata_path=metadata_path,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    action_contract = ActionContract(config.action_profile)
    if action_contract.dimension != 1:
        raise ValueError("this audit requires a one-dimensional action profile")
    action_grid = np.linspace(
        -1.0,
        1.0,
        args.action_grid_size,
        dtype=np.float32,
    )[:, None]
    scenarios = {
        scenario.name: scenario
        for scenario in one_factor_scenarios()
        if scenario.name
        in ("ability_low", "ability_high", "engagement_low", "engagement_high")
    }

    rows: list[dict[str, object]] = []
    for scenario_name, scenario in scenarios.items():
        for seed in args.seeds:
            env = V10AssistEnv(config, seed=seed)
            observation, info = env.reset(
                seed=seed,
                options=scenario.reset_options(),
            )
            step_index = 0
            while True:
                actor_action, _ = model.predict(observation, deterministic=True)
                actor_action = np.asarray(actor_action, dtype=np.float32).reshape(1)
                if step_index % args.sample_stride == 0:
                    q_grid = _critic_values(model, observation, action_grid)
                    best_index = int(np.argmax(q_grid))
                    critic_action = action_grid[best_index]
                    actor_q = float(
                        _critic_values(
                            model,
                            observation,
                            actor_action[None, :],
                        )[0]
                    )
                    rows.append(
                        {
                            "scenario": scenario_name,
                            "seed": seed,
                            "step_index": step_index,
                            "actor_delta_k": float(
                                action_contract.normalized_to_residual(
                                    actor_action
                                )[0]
                            ),
                            "critic_best_delta_k": float(
                                action_contract.normalized_to_residual(
                                    critic_action
                                )[0]
                            ),
                            "critic_q_advantage_over_actor": float(
                                q_grid[best_index] - actor_q
                            ),
                            "critic_q_range": float(
                                np.max(q_grid) - np.min(q_grid)
                            ),
                            "normalized_observation": observation.tolist(),
                        }
                    )
                observation, _, terminated, truncated, info = env.step(
                    actor_action
                )
                step_index += 1
                if terminated or truncated:
                    break
            env.close()

    order = list(V10AssistEnv(config).observation_contract.order)
    aggregate: dict[str, dict[str, object]] = {}
    for scenario_name in scenarios:
        selected = [row for row in rows if row["scenario"] == scenario_name]
        actor = np.asarray([row["actor_delta_k"] for row in selected])
        critic = np.asarray([row["critic_best_delta_k"] for row in selected])
        q_advantage = np.asarray(
            [row["critic_q_advantage_over_actor"] for row in selected]
        )
        observations = np.asarray(
            [row["normalized_observation"] for row in selected],
            dtype=np.float64,
        )
        aggregate[scenario_name] = {
            "sample_count": len(selected),
            "mean_actor_delta_k": float(np.mean(actor)),
            "mean_critic_best_delta_k": float(np.mean(critic)),
            "mean_critic_q_advantage_over_actor": float(np.mean(q_advantage)),
            "actor_critic_same_sign_fraction": float(
                np.mean(np.sign(actor) == np.sign(critic))
            ),
            "mean_normalized_observation": {
                name: float(np.mean(observations[:, index]))
                for index, name in enumerate(order)
            },
            "actor_observation_correlation": {
                name: float(np.corrcoef(observations[:, index], actor)[0, 1])
                if np.std(observations[:, index]) > 0.0
                and np.std(actor) > 0.0
                else 0.0
                for index, name in enumerate(order)
            },
        }

    report = {
        "scope": "closed_loop_actor_critic_diagnostic_not_training_evidence",
        "model_metadata": metadata,
        "observation_profile": config.observation_profile,
        "observation_order": order,
        "action_profile": config.action_profile,
        "episode_seconds": args.episode_seconds,
        "sample_stride": args.sample_stride,
        "action_grid_size": args.action_grid_size,
        "seeds": args.seeds,
        "aggregate": aggregate,
        "rows": rows,
    }
    output = args.directory / args.output_name
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
