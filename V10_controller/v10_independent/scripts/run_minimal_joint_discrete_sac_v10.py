"""Run the approved small joint discrete-SAC closed-loop construction test."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import (
    DiscreteRecurrentSAC,
    HistoryTransitionReplay,
    OrderedHistory,
)
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import decisions_per_episode, make_complete_session_env
from v10_policy.replay_testbench import ReplayScenario


CONTRACT = ROOT / "docs" / "V10_MINIMAL_JOINT_DISCRETE_SAC_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_MINIMAL_JOINT_DISCRETE_SAC.json"
MODEL = ROOT / "reports" / "E1_MINIMAL_JOINT_DISCRETE_SAC.model.pt"
TRAIN_EPISODES = 30
HISTORY_STEPS = 8
BATCH_SIZE = 64
TRAIN_SEED = 2026080507
EVALUATION_SEED = 2026080508
ABILITIES = (0.2, 0.5, 0.8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scenario_set(*, group_id: int, seed_namespace: int, validation: bool) -> tuple[ReplayScenario, ...]:
    phases = (
        (np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4)
        if validation
        else (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)
    )
    periods = (9.0,) if validation else (8.0, 11.0)
    scenarios: list[ReplayScenario] = []
    scenario_id = 0
    for ability_index, ability in enumerate(ABILITIES):
        for period_index, period in enumerate(periods):
            for phase_index, phase in enumerate(phases):
                scenarios.append(
                    ReplayScenario(
                        scenario_id=scenario_id,
                        group_id=group_id,
                        seed=seed_namespace + ability_index * 100 + period_index * 10 + phase_index,
                        ability=ability,
                        behavior_profile="stable_high_participation",
                        low_recruitment_fraction=0.5,
                        initial_phase_rad=float(phase),
                        trajectory_period_seconds=float(period),
                    )
                )
                scenario_id += 1
    return tuple(scenarios)


def _maximum_change(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    return float(
        max(
            (
                torch.max(torch.abs(old - new.detach().cpu())).item()
                for old, new in zip(before, module.parameters(), strict=True)
            ),
            default=0.0,
        )
    )


def _train(
    config: V10EnvConfig,
    normalized_grid: np.ndarray,
) -> tuple[DiscreteRecurrentSAC, dict[str, object]]:
    scenarios = _scenario_set(group_id=5_701, seed_namespace=570_100, validation=False)
    env = make_complete_session_env(
        config,
        scheduler_seed=TRAIN_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48)),
    )
    observation_dim = int(env.observation_space.shape[0])
    learner = DiscreteRecurrentSAC(
        observation_dim,
        len(normalized_grid),
        seed=TRAIN_SEED,
        gamma=env.macro_discount_gamma,
    )
    replay = HistoryTransitionReplay(
        observation_dim,
        len(normalized_grid),
        HISTORY_STEPS,
        capacity=4096,
        seed=TRAIN_SEED,
    )
    actor_before = [value.detach().cpu().clone() for value in learner.actor.parameters()]
    first_before = [value.detach().cpu().clone() for value in learner.critics.first.parameters()]
    second_before = [value.detach().cpu().clone() for value in learner.critics.second.parameters()]
    update_rows = []
    episode_rows = []
    numerical_failures = 0

    for episode_index in range(TRAIN_EPISODES):
        observation, reset_info = env.reset(seed=TRAIN_SEED if episode_index == 0 else None)
        history = OrderedHistory(observation_dim, len(normalized_grid), HISTORY_STEPS)
        history.append(observation, None)
        episode_return = 0.0
        action_indices = []
        executed_residuals = []
        last_info = reset_info
        for _ in range(decisions_per_episode(config)):
            state = history.snapshot()
            action_index = learner.act(*state, deterministic=False)
            next_observation, reward, terminated, truncated, last_info = env.step(
                np.asarray([normalized_grid[action_index]], dtype=np.float32)
            )
            next_history = OrderedHistory(observation_dim, len(normalized_grid), HISTORY_STEPS)
            next_history.observations[:] = history.observations
            next_history.previous_actions[:] = history.previous_actions
            next_history.valid[:] = history.valid
            next_history.append(next_observation, action_index)
            replay.add(
                observations=state[0],
                previous_actions=state[1],
                valid=state[2],
                action=action_index,
                reward=reward,
                next_observations=next_history.observations,
                next_previous_actions=next_history.previous_actions,
                next_valid=next_history.valid,
                terminated=terminated,
            )
            if len(replay) >= BATCH_SIZE:
                update = learner.update(replay.sample(BATCH_SIZE))
                update_rows.append(update)
                if not update.all_finite:
                    raise RuntimeError("joint SAC update became non-finite")
            history = next_history
            episode_return += float(reward)
            action_indices.append(action_index)
            executed_residuals.append(float(np.asarray(last_info["policy_action"])[0]))
            numerical_failures += int(bool(terminated))
            if terminated or truncated:
                break
        if len(action_indices) != decisions_per_episode(config):
            raise RuntimeError("training episode did not complete all 50 decisions")
        episode_rows.append(
            {
                "episode": episode_index,
                "ability": float(reset_info["episode_initial_ability"]),
                "return": episode_return,
                "mean_commanded_residual": float(np.mean(np.asarray(ActionContract(config.action_profile).calibration_residual_grid)[action_indices])),
                "mean_executed_residual": float(np.mean(executed_residuals)),
                "boundary_fraction": float(np.mean(np.isin(action_indices, [0, len(normalized_grid) - 1]))),
            }
        )
    env.close()
    return learner, {
        "episodes": episode_rows,
        "episode_count": len(episode_rows),
        "decision_count": TRAIN_EPISODES * decisions_per_episode(config),
        "replay_size": len(replay),
        "joint_update_count": learner.update_count,
        "first_update_after_decision": BATCH_SIZE,
        "separate_critic_pretraining_updates": 0,
        "separate_actor_pretraining_updates": 0,
        "actor_max_parameter_change": _maximum_change(actor_before, learner.actor),
        "first_critic_max_parameter_change": _maximum_change(first_before, learner.critics.first),
        "second_critic_max_parameter_change": _maximum_change(second_before, learner.critics.second),
        "final_alpha": update_rows[-1].alpha if update_rows else None,
        "final_entropy": update_rows[-1].entropy if update_rows else None,
        "last_50_mean_critic_loss": float(np.mean([row.critic_loss for row in update_rows[-50:]])),
        "last_50_mean_actor_loss": float(np.mean([row.actor_loss for row in update_rows[-50:]])),
        "all_updates_finite": all(row.all_finite for row in update_rows),
        "numerical_failure_count": numerical_failures,
    }


def _evaluate_controller(
    config: V10EnvConfig,
    normalized_grid: np.ndarray,
    action_selector: Callable[[OrderedHistory, np.random.Generator], int],
    *,
    random_seed: int,
) -> dict[str, object]:
    scenarios = _scenario_set(group_id=5_702, seed_namespace=570_200, validation=True)
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48, 56)),
    )
    rng = np.random.default_rng(random_seed)
    rows = []
    for episode_index in range(len(scenarios)):
        observation, reset_info = env.reset(seed=EVALUATION_SEED if episode_index == 0 else None)
        history = OrderedHistory(int(env.observation_space.shape[0]), len(normalized_grid), HISTORY_STEPS)
        history.append(observation, None)
        episode_return = 0.0
        commanded_indices = []
        executed_residuals = []
        robot_forces = []
        tracking_errors = []
        numerical_failure = False
        for _ in range(decisions_per_episode(config)):
            action_index = int(action_selector(history, rng))
            next_observation, reward, terminated, truncated, info = env.step(
                np.asarray([normalized_grid[action_index]], dtype=np.float32)
            )
            history.append(next_observation, action_index)
            episode_return += float(reward)
            commanded_indices.append(action_index)
            executed_residuals.append(float(np.asarray(info["policy_action"])[0]))
            robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
            tracking_errors.append(float(info["raw_observation"]["e_current_m"]))
            numerical_failure |= bool(terminated)
            if terminated or truncated:
                break
        rows.append(
            {
                "episode": episode_index,
                "scenario_id": int(reset_info["training_scenario_id"]),
                "ability": float(reset_info["episode_initial_ability"]),
                "return": episode_return,
                "mean_commanded_residual": float(np.mean(np.asarray(ActionContract(config.action_profile).calibration_residual_grid)[commanded_indices])),
                "mean_executed_residual": float(np.mean(executed_residuals)),
                "boundary_fraction": float(np.mean(np.isin(commanded_indices, [0, len(normalized_grid) - 1]))),
                "mean_robot_force_n": float(np.mean(robot_forces)),
                "mean_tracking_error_m": float(np.mean(tracking_errors)),
                "numerical_failure": numerical_failure,
            }
        )
    env.close()
    by_ability: dict[str, dict[str, float]] = {}
    for ability in ABILITIES:
        selected = [row for row in rows if np.isclose(row["ability"], ability)]
        by_ability[f"{ability:.1f}"] = {
            "episode_count": len(selected),
            "mean_return": float(np.mean([row["return"] for row in selected])),
            "mean_commanded_residual": float(np.mean([row["mean_commanded_residual"] for row in selected])),
            "mean_executed_residual": float(np.mean([row["mean_executed_residual"] for row in selected])),
            "boundary_fraction": float(np.mean([row["boundary_fraction"] for row in selected])),
            "mean_robot_force_n": float(np.mean([row["mean_robot_force_n"] for row in selected])),
            "mean_tracking_error_m": float(np.mean([row["mean_tracking_error_m"] for row in selected])),
        }
    return {
        "episodes": rows,
        "episode_count": len(rows),
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "median_return": float(np.median([row["return"] for row in rows])),
        "boundary_fraction": float(np.mean([row["boundary_fraction"] for row in rows])),
        "numerical_failure_count": int(sum(row["numerical_failure"] for row in rows)),
        "by_ability": by_ability,
    }


def run(config_path: Path) -> int:
    torch.set_num_threads(1)
    config = V10EnvConfig.from_yaml(config_path)
    action_contract = ActionContract(config.action_profile)
    residual_grid = np.asarray(action_contract.calibration_residual_grid, dtype=np.float64)
    normalized_grid = np.asarray(
        [action_contract.residual_to_normalized([value])[0] for value in residual_grid],
        dtype=np.float32,
    )
    learner, training = _train(config, normalized_grid)
    learned = _evaluate_controller(
        config,
        normalized_grid,
        lambda history, rng: learner.act(*history.snapshot(), deterministic=True),
        random_seed=EVALUATION_SEED + 1,
    )
    random = _evaluate_controller(
        config,
        normalized_grid,
        lambda history, rng: int(rng.integers(0, len(normalized_grid))),
        random_seed=EVALUATION_SEED + 2,
    )
    paired_gains = np.asarray(
        [left["return"] - right["return"] for left, right in zip(learned["episodes"], random["episodes"], strict=True)],
        dtype=np.float64,
    )
    low_action = learned["by_ability"]["0.2"]["mean_executed_residual"]
    high_action = learned["by_ability"]["0.8"]["mean_executed_residual"]
    gates = {
        "configuration_identity": CONFIGURATION_REVISION == "V10-R20260805-01",
        "seven_registered_actions": np.allclose(residual_grid, [-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0]),
        "joint_updates_only": training["joint_update_count"] > 0 and training["separate_critic_pretraining_updates"] == 0 and training["separate_actor_pretraining_updates"] == 0,
        "actor_and_both_critics_changed": training["actor_max_parameter_change"] > 0 and training["first_critic_max_parameter_change"] > 0 and training["second_critic_max_parameter_change"] > 0,
        "all_updates_finite": training["all_updates_finite"],
        "no_numerical_failure": training["numerical_failure_count"] == 0 and learned["numerical_failure_count"] == 0 and random["numerical_failure_count"] == 0,
        "learned_return_above_random": learned["mean_return"] > random["mean_return"],
        "low_ability_receives_more_assistance_than_high_ability": low_action > high_action,
    }
    passed = bool(all(gates.values()))
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "minimal joint recurrent discrete SAC construction smoke",
        "contract": str(CONTRACT.resolve()),
        "algorithm": {
            "policy": "categorical seven-action Actor",
            "critics": "recurrent twin seven-value Critics",
            "history_steps": HISTORY_STEPS,
            "history_seconds": HISTORY_STEPS * 0.5,
            "decision_interval_seconds": 0.5,
            "residual_grid": residual_grid.tolist(),
            "separate_critic_pretraining": False,
            "separate_actor_pretraining": False,
        },
        "training": training,
        "evaluation": {
            "learned": learned,
            "random": random,
            "paired_return_gain_mean": float(np.mean(paired_gains)),
            "paired_return_gain_median": float(np.median(paired_gains)),
            "paired_return_gain_positive_fraction": float(np.mean(paired_gains > 0.0)),
            "low_minus_high_executed_residual": float(low_action - high_action),
        },
        "gates": gates,
        "all_gates_passed": passed,
        "decision": "retain for the next closed-loop comparison" if passed else "stop; diagnose the failed joint closed-loop signal without enlarging training",
        "model_retained": passed,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "discrete_recurrent_sac.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    if passed:
        torch.save(
            {
                "project": "V10",
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "residual_grid": residual_grid,
                "history_steps": HISTORY_STEPS,
                "learner": learner.state_dict(),
            },
            MODEL,
        )
    print(json.dumps({"report": str(REPORT), "all_gates_passed": passed, "gates": gates, "learned_mean_return": learned["mean_return"], "random_mean_return": random["mean_return"], "low_minus_high_executed_residual": low_action - high_action, "model_retained": passed}, indent=2))
    return 0 if passed else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "v10_default.yaml")
    args = parser.parse_args()
    return run(args.config.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
