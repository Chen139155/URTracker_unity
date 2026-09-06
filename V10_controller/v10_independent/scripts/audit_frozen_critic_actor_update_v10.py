"""Test whether the SAC actor can follow a frozen critic on saved replay."""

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
from v10_policy.inference import load_validated_sac


def _critic_values(model, observations: np.ndarray, actions: np.ndarray) -> np.ndarray:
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


def _evaluate_states(
    model,
    action_contract: ActionContract,
    states_by_scenario: dict[str, np.ndarray],
    action_grid: np.ndarray,
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for scenario, observations in states_by_scenario.items():
        actor_actions = np.asarray(
            [
                model.predict(observation, deterministic=True)[0]
                for observation in observations
            ],
            dtype=np.float32,
        ).reshape(-1, 1)
        actor_q = _critic_values(model, observations, actor_actions)
        slope_step = 0.02
        lower_actions = np.clip(actor_actions - slope_step, -1.0, 1.0)
        upper_actions = np.clip(actor_actions + slope_step, -1.0, 1.0)
        lower_q = _critic_values(model, observations, lower_actions)
        upper_q = _critic_values(model, observations, upper_actions)
        action_span = (upper_actions - lower_actions).reshape(-1)
        local_q_slope = np.divide(
            upper_q - lower_q,
            action_span,
            out=np.zeros_like(upper_q),
            where=action_span > 0.0,
        )
        critic_best_actions: list[float] = []
        critic_best_q: list[float] = []
        for observation in observations:
            repeated = np.repeat(observation[None, :], len(action_grid), axis=0)
            q_grid = _critic_values(model, repeated, action_grid)
            best_index = int(np.argmax(q_grid))
            critic_best_actions.append(float(action_grid[best_index, 0]))
            critic_best_q.append(float(q_grid[best_index]))
        actor_residuals = np.asarray(
            [
                action_contract.normalized_to_residual(action)[0]
                for action in actor_actions
            ],
            dtype=np.float64,
        )
        critic_residuals = np.asarray(
            [
                action_contract.normalized_to_residual(
                    np.asarray([action], dtype=np.float32)
                )[0]
                for action in critic_best_actions
            ],
            dtype=np.float64,
        )
        result[scenario] = {
            "sample_count": int(len(observations)),
            "mean_actor_delta_k": float(np.mean(actor_residuals)),
            "actor_positive_fraction": float(np.mean(actor_residuals > 0.0)),
            "mean_critic_best_delta_k": float(np.mean(critic_residuals)),
            "critic_positive_fraction": float(np.mean(critic_residuals > 0.0)),
            "mean_critic_q_advantage_over_actor": float(
                np.mean(np.asarray(critic_best_q) - actor_q)
            ),
            "mean_local_critic_q_slope_at_actor": float(
                np.mean(local_q_slope)
            ),
            "local_critic_q_slope_positive_fraction": float(
                np.mean(local_q_slope > 0.0)
            ),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--state-audit", type=Path, required=True)
    parser.add_argument(
        "--output-name",
        default="frozen_critic_actor_update_audit.json",
    )
    parser.add_argument(
        "--update-checkpoints",
        type=int,
        nargs="+",
        default=[0, 100, 500, 2000],
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--action-grid-size", type=int, default=101)
    parser.add_argument("--seed", type=int, default=4701)
    args = parser.parse_args()
    checkpoints = sorted(set(args.update_checkpoints))
    if not checkpoints or checkpoints[0] != 0 or any(value < 0 for value in checkpoints):
        raise ValueError("update checkpoints must include zero and be non-negative")
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    if args.action_grid_size < 3:
        raise ValueError("action grid size must be at least three")

    base = args.directory / args.model_name
    model_path = base.with_suffix(".zip")
    metadata_path = base.with_suffix(".metadata.json")
    config_path = base.with_suffix(".config.json")
    replay_path = base.with_suffix(".replay_buffer.pkl")
    training_path = base.with_suffix(".training.json")
    config = V10EnvConfig.from_json(config_path)
    training = json.loads(training_path.read_text(encoding="utf-8"))
    model, metadata = load_validated_sac(
        model_path=model_path,
        metadata_path=metadata_path,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    model.load_replay_buffer(str(replay_path))
    if model.replay_buffer is None or model.replay_buffer.size() == 0:
        raise RuntimeError("source replay buffer did not load")
    action_contract = ActionContract(config.action_profile)
    if action_contract.dimension != 1:
        raise ValueError("this audit requires a one-dimensional action profile")

    state_audit = json.loads(args.state_audit.read_text(encoding="utf-8"))
    states_by_scenario = {
        scenario: np.asarray(
            [
                row["normalized_observation"]
                for row in state_audit["rows"]
                if row["scenario"] == scenario
            ],
            dtype=np.float32,
        )
        for scenario in ("ability_low", "engagement_low")
    }
    if any(len(states) == 0 for states in states_by_scenario.values()):
        raise ValueError("state audit lacks a required scenario")
    action_grid = np.linspace(
        -1.0,
        1.0,
        args.action_grid_size,
        dtype=np.float32,
    )[:, None]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    for parameter in model.critic.parameters():
        parameter.requires_grad_(False)
    entropy_coefficient = float(training["ent_coef"])
    rows: list[dict[str, object]] = []
    completed_updates = 0
    for checkpoint in checkpoints:
        losses: list[float] = []
        while completed_updates < checkpoint:
            replay_data = model.replay_buffer.sample(
                args.batch_size,
                env=model._vec_normalize_env,
            )
            actor_actions, log_prob = model.actor.action_log_prob(
                replay_data.observations
            )
            q_values = model.critic(replay_data.observations, actor_actions)
            minimum_q = torch.minimum(q_values[0], q_values[1])
            actor_loss = (
                entropy_coefficient * log_prob - minimum_q
            ).mean()
            model.actor.optimizer.zero_grad()
            actor_loss.backward()
            model.actor.optimizer.step()
            losses.append(float(actor_loss.detach().cpu().item()))
            completed_updates += 1
        rows.append(
            {
                "actor_updates": checkpoint,
                "mean_actor_loss_since_previous_checkpoint": (
                    float(np.mean(losses)) if losses else None
                ),
                "scenarios": _evaluate_states(
                    model,
                    action_contract,
                    states_by_scenario,
                    action_grid,
                ),
            }
        )

    report = {
        "scope": "in_memory_frozen_critic_actor_optimization_diagnostic",
        "source_model": str(model_path.resolve()),
        "source_model_sha256": metadata["model_sha256"],
        "source_replay_buffer": str(replay_path.resolve()),
        "source_replay_buffer_size": int(model.replay_buffer.size()),
        "source_state_audit": str(args.state_audit.resolve()),
        "critic_updated": False,
        "actor_saved": False,
        "entropy_coefficient": entropy_coefficient,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "rows": rows,
    }
    output = args.directory / args.output_name
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
