"""Train and audit a twin Critic on frozen behavior-patient replay."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import rankdata
from stable_baselines3 import SAC
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.frozen_replay import load_frozen_behavior_replay
from v10_policy.model_metadata import sha256_file
from v10_policy.replay_testbench import JOINT_STATE_NAMES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discounted_episode_returns(
    rewards: np.ndarray,
    episode_ids: np.ndarray,
    gamma: float,
) -> np.ndarray:
    rewards = np.asarray(rewards, dtype=np.float64)
    episode_ids = np.asarray(episode_ids)
    if rewards.ndim != 1 or episode_ids.shape != rewards.shape:
        raise ValueError("rewards and episode ids must be aligned vectors")
    returns = np.empty_like(rewards)
    running = 0.0
    next_episode = None
    for index in range(len(rewards) - 1, -1, -1):
        episode = episode_ids[index]
        if next_episode is None or episode != next_episode:
            running = 0.0
        running = float(rewards[index]) + float(gamma) * running
        returns[index] = running
        next_episode = episode
    return returns


def normalized_weights(weights: np.ndarray) -> np.ndarray:
    result = np.asarray(weights, dtype=np.float64)
    if result.ndim != 1 or np.any(result <= 0.0) or not np.all(np.isfinite(result)):
        raise ValueError("metric weights must be a finite positive vector")
    return result / np.sum(result)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(normalized_weights(weights) * np.asarray(values)))


def weighted_correlation(
    left: np.ndarray,
    right: np.ndarray,
    weights: np.ndarray,
) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    weight = normalized_weights(weights)
    left_centered = left - np.sum(weight * left)
    right_centered = right - np.sum(weight * right)
    denominator = np.sqrt(
        np.sum(weight * left_centered**2)
        * np.sum(weight * right_centered**2)
    )
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(weight * left_centered * right_centered) / denominator)


def prediction_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
    *,
    baseline_value: float,
) -> dict[str, float]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    weight = normalized_weights(weights)
    errors = predictions - targets
    mse = float(np.sum(weight * errors**2))
    baseline_mse = float(np.sum(weight * (baseline_value - targets) ** 2))
    prediction_mean = float(np.sum(weight * predictions))
    prediction_variance = float(
        np.sum(weight * (predictions - prediction_mean) ** 2)
    )
    if prediction_variance > 0.0:
        covariance = float(
            np.sum(
                weight
                * (predictions - prediction_mean)
                * (targets - np.sum(weight * targets))
            )
        )
        calibration_slope = covariance / prediction_variance
    else:
        calibration_slope = 0.0
    calibration_intercept = float(
        np.sum(weight * targets) - calibration_slope * prediction_mean
    )
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.sum(weight * np.abs(errors))),
        "mean_predictor_baseline_mse": baseline_mse,
        "r_squared_against_mean_baseline": (
            float(1.0 - mse / baseline_mse) if baseline_mse > 0.0 else 0.0
        ),
        "weighted_pearson_correlation": weighted_correlation(
            targets, predictions, weight
        ),
        "weighted_spearman_correlation": weighted_correlation(
            rankdata(targets), rankdata(predictions), weight
        ),
        "calibration_slope": float(calibration_slope),
        "calibration_intercept": calibration_intercept,
        "mean_error": float(np.sum(weight * errors)),
    }


def critic_predictions(
    model: SAC,
    observations: np.ndarray,
    actions: np.ndarray,
    *,
    target_mean: float,
    target_std: float,
    outputs_are_standardized: bool,
    batch_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(observations), batch_size):
            stop = min(start + batch_size, len(observations))
            observation_tensor = torch.as_tensor(
                observations[start:stop], dtype=torch.float32, device=model.device
            )
            action_tensor = torch.as_tensor(
                actions[start:stop], dtype=torch.float32, device=model.device
            )
            first, second = model.critic(observation_tensor, action_tensor)
            first_parts.append(first.detach().cpu().numpy().reshape(-1))
            second_parts.append(second.detach().cpu().numpy().reshape(-1))
    first_values = np.concatenate(first_parts).astype(np.float64)
    second_values = np.concatenate(second_parts).astype(np.float64)
    if outputs_are_standardized:
        first_values = first_values * target_std + target_mean
        second_values = second_values * target_std + target_mean
    return first_values, second_values


def action_bin_summary(
    *,
    action_contract: ActionContract,
    actions: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    residual_grid = np.asarray(
        action_contract.calibration_residual_grid, dtype=np.float64
    )
    normalized_grid = np.asarray(
        [action_contract.residual_to_normalized([value])[0] for value in residual_grid]
    )
    action_values = np.asarray(actions, dtype=np.float64).reshape(-1)
    assignments = np.argmin(
        np.abs(action_values[:, None] - normalized_grid[None, :]), axis=1
    )
    rows = []
    empirical_means = []
    predicted_means = []
    for index, (residual, normalized) in enumerate(
        zip(residual_grid, normalized_grid, strict=True)
    ):
        selected = assignments == index
        empirical = weighted_mean(targets[selected], weights[selected])
        predicted = weighted_mean(predictions[selected], weights[selected])
        empirical_means.append(empirical)
        predicted_means.append(predicted)
        rows.append(
            {
                "delta_k": float(residual),
                "normalized_action": float(normalized),
                "transition_count": int(np.sum(selected)),
                "weighted_measured_mean_return": empirical,
                "weighted_predicted_mean_return": predicted,
            }
        )
    return {
        "rows": rows,
        "mean_return_pearson_correlation": float(
            np.corrcoef(empirical_means, predicted_means)[0, 1]
        ),
        "measured_best_delta_k": float(residual_grid[int(np.argmax(empirical_means))]),
        "predicted_best_delta_k": float(residual_grid[int(np.argmax(predicted_means))]),
    }


def grid_landscape(
    *,
    model: SAC,
    action_contract: ActionContract,
    observations: np.ndarray,
    probabilities: np.ndarray,
    rng: np.random.Generator,
    target_mean: float,
    target_std: float,
) -> dict[str, Any]:
    state_count = min(8192, len(observations))
    indices = rng.choice(
        len(observations), size=state_count, replace=False, p=probabilities
    )
    states = observations[indices]
    residual_grid = np.asarray(
        action_contract.calibration_residual_grid, dtype=np.float64
    )
    action_grid = np.asarray(
        [action_contract.residual_to_normalized([value]) for value in residual_grid],
        dtype=np.float32,
    )
    repeated_states = np.repeat(states, len(action_grid), axis=0)
    tiled_actions = np.tile(action_grid, (state_count, 1))
    first, second = critic_predictions(
        model,
        repeated_states,
        tiled_actions,
        target_mean=target_mean,
        target_std=target_std,
        outputs_are_standardized=True,
    )
    minimum = np.minimum(first, second).reshape(state_count, len(action_grid))
    winners = np.argmax(minimum, axis=1)
    lower = winners == 0
    upper = winners == len(action_grid) - 1
    counts = np.bincount(winners, minlength=len(action_grid))
    return {
        "sampled_state_count": state_count,
        "residual_grid": residual_grid.tolist(),
        "winner_counts": {
            f"{value:+.2f}": int(count)
            for value, count in zip(residual_grid, counts, strict=True)
        },
        "lower_boundary_fraction": float(np.mean(lower)),
        "upper_boundary_fraction": float(np.mean(upper)),
        "total_boundary_fraction": float(np.mean(lower | upper)),
        "interior_fraction": float(np.mean(~(lower | upper))),
        "mean_q_span_across_grid": float(np.mean(np.ptp(minimum, axis=1))),
    }


def evaluate(
    *,
    model: SAC,
    replay,
    targets: np.ndarray,
    train_target_mean: float,
    train_target_std: float,
    action_contract: ActionContract,
    permutation_seed: int,
) -> dict[str, Any]:
    arrays = replay.dataset.arrays
    weights = arrays["sampling_weights"].astype(np.float64)
    first, second = critic_predictions(
        model,
        arrays["observations"],
        arrays["commanded_actions"],
        target_mean=train_target_mean,
        target_std=train_target_std,
        outputs_are_standardized=True,
    )
    minimum = np.minimum(first, second)
    aggregate = prediction_metrics(
        targets, minimum, weights, baseline_value=train_target_mean
    )
    first_metrics = prediction_metrics(
        targets, first, weights, baseline_value=train_target_mean
    )
    second_metrics = prediction_metrics(
        targets, second, weights, baseline_value=train_target_mean
    )
    per_state = {}
    codes = arrays["joint_state_codes"].astype(np.int64)
    for index, name in enumerate(JOINT_STATE_NAMES):
        selected = codes == index
        per_state[name] = prediction_metrics(
            targets[selected],
            minimum[selected],
            weights[selected],
            baseline_value=train_target_mean,
        )

    permutation = np.random.default_rng(permutation_seed).permutation(replay.size)
    permuted_first, permuted_second = critic_predictions(
        model,
        arrays["observations"],
        arrays["commanded_actions"][permutation],
        target_mean=train_target_mean,
        target_std=train_target_std,
        outputs_are_standardized=True,
    )
    permuted_minimum = np.minimum(permuted_first, permuted_second)
    permuted_metrics = prediction_metrics(
        targets, permuted_minimum, weights, baseline_value=train_target_mean
    )
    time_values = arrays["time_seconds"].astype(np.float64)
    return {
        "aggregate": aggregate,
        "first_critic": first_metrics,
        "second_critic": second_metrics,
        "per_joint_state": per_state,
        "twin_critic_mean_absolute_disagreement": weighted_mean(
            np.abs(first - second), weights
        ),
        "twin_critic_maximum_absolute_disagreement": float(
            np.max(np.abs(first - second))
        ),
        "permuted_action": {
            **permuted_metrics,
            "mse_increase_over_correct_action": float(
                permuted_metrics["mse"] - aggregate["mse"]
            ),
        },
        "action_bins": action_bin_summary(
            action_contract=action_contract,
            actions=arrays["commanded_actions"],
            targets=targets,
            predictions=minimum,
            weights=weights,
        ),
        "episode_time_diagnostic": {
            "return_time_correlation": weighted_correlation(
                targets, time_values, weights
            ),
            "prediction_error_time_correlation": weighted_correlation(
                minimum - targets, time_values, weights
            ),
        },
    }


def actor_state(model: SAC) -> list[torch.Tensor]:
    return [parameter.detach().cpu().clone() for parameter in model.actor.parameters()]


def actor_maximum_change(before: list[torch.Tensor], model: SAC) -> float:
    after = [parameter.detach().cpu() for parameter in model.actor.parameters()]
    return max(
        float(torch.max(torch.abs(left - right)).item())
        for left, right in zip(before, after, strict=True)
    )


def rescale_critic_output(model: SAC, mean: float, std: float) -> None:
    with torch.no_grad():
        for q_network in model.critic.q_networks:
            final = q_network[-1]
            if not isinstance(final, torch.nn.Linear):
                raise TypeError("Critic output layer must be linear")
            final.weight.mul_(std)
            final.bias.mul_(std).add_(mean)
    model.critic_target.load_state_dict(model.critic.state_dict())


def audit(
    *,
    config_path: Path,
    train_path: Path,
    validation_path: Path,
    output_path: Path,
    seed: int,
    gradient_steps: int,
    return_discount_gamma: float | None = None,
    contract_path: Path | None = None,
    scope: str = "frozen_behavior_replay_twin_critic_effect_audit",
    temporal_contract: str | None = None,
    entry_script_path: Path | None = None,
) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    train = load_frozen_behavior_replay(train_path, split="train", config=config)
    validation = load_frozen_behavior_replay(
        validation_path, split="validation", config=config
    )
    gamma = (
        config.reward_discount_gamma
        if return_discount_gamma is None
        else float(return_discount_gamma)
    )
    if not 0.0 < gamma <= 1.0:
        raise ValueError("return discount gamma must lie in (0, 1]")
    train_arrays = train.dataset.arrays
    validation_arrays = validation.dataset.arrays
    train_returns = discounted_episode_returns(
        train_arrays["rewards"], train_arrays["episode_ids"], gamma
    )
    validation_returns = discounted_episode_returns(
        validation_arrays["rewards"], validation_arrays["episode_ids"], gamma
    )
    train_weights = normalized_weights(train_arrays["sampling_weights"])
    target_mean = float(np.sum(train_weights * train_returns))
    target_std = float(
        np.sqrt(np.sum(train_weights * (train_returns - target_mean) ** 2))
    )
    if target_std <= 1e-8:
        raise ValueError("training returns require nonzero weighted variance")

    np.random.seed(seed)
    torch.manual_seed(seed)
    env = V10AssistEnv(config, seed=seed)
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=1_000,
        learning_starts=0,
        batch_size=128,
        tau=0.005,
        gamma=gamma,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        target_entropy="auto",
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        device="cpu",
        verbose=0,
    )
    initial_actor = actor_state(model)
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=3e-4)
    rng = np.random.default_rng(seed)
    checkpoints = sorted(
        set([0, gradient_steps // 4, gradient_steps // 2, 3 * gradient_steps // 4, gradient_steps])
    )
    checkpoint_rows = []
    losses: list[float] = []
    gradients_finite = True
    outputs_finite = True
    completed = 0
    action_contract = ActionContract(config.action_profile)
    try:
        for checkpoint in checkpoints:
            checkpoint_losses = []
            while completed < checkpoint:
                batch = train.sample(128, rng=rng)
                targets = (
                    train_returns[batch.indices] - target_mean
                ) / target_std
                observations = torch.as_tensor(
                    batch.observations, dtype=torch.float32, device=model.device
                )
                actions = torch.as_tensor(
                    batch.actions, dtype=torch.float32, device=model.device
                )
                target_tensor = torch.as_tensor(
                    targets.reshape(-1, 1), dtype=torch.float32, device=model.device
                )
                first, second = model.critic(observations, actions)
                loss = 0.5 * (
                    F.mse_loss(first, target_tensor)
                    + F.mse_loss(second, target_tensor)
                )
                outputs_finite &= bool(
                    torch.isfinite(first).all()
                    and torch.isfinite(second).all()
                    and torch.isfinite(loss)
                )
                if not outputs_finite:
                    break
                optimizer.zero_grad()
                loss.backward()
                gradients_finite &= all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                    for parameter in model.critic.parameters()
                )
                if not gradients_finite:
                    break
                optimizer.step()
                value = float(loss.detach().cpu().item())
                losses.append(value)
                checkpoint_losses.append(value)
                completed += 1
            validation_metrics = evaluate(
                model=model,
                replay=validation,
                targets=validation_returns,
                train_target_mean=target_mean,
                train_target_std=target_std,
                action_contract=action_contract,
                permutation_seed=seed + 10_000,
            )
            checkpoint_rows.append(
                {
                    "gradient_updates": completed,
                    "mean_training_loss_since_previous_checkpoint": (
                        float(np.mean(checkpoint_losses))
                        if checkpoint_losses
                        else None
                    ),
                    "validation": validation_metrics,
                }
            )
            if not outputs_finite or not gradients_finite:
                break

        final_validation = checkpoint_rows[-1]["validation"]
        landscape = grid_landscape(
            model=model,
            action_contract=action_contract,
            observations=validation_arrays["observations"],
            probabilities=validation.probabilities,
            rng=np.random.default_rng(seed + 20_000),
            target_mean=target_mean,
            target_std=target_std,
        )
        actor_change = actor_maximum_change(initial_actor, model)
        initial_loss = float(np.mean(losses[: min(100, len(losses))]))
        final_loss = float(np.mean(losses[-min(100, len(losses)) :]))
        aggregate = final_validation["aggregate"]
        per_state = final_validation["per_joint_state"]
        gates = {
            "critic_fit_loss_decreased": final_loss < initial_loss,
            "held_out_mse_beats_mean_predictor": (
                aggregate["mse"] < aggregate["mean_predictor_baseline_mse"]
            ),
            "held_out_pearson_positive": (
                aggregate["weighted_pearson_correlation"] > 0.0
            ),
            "held_out_spearman_positive": (
                aggregate["weighted_spearman_correlation"] > 0.0
            ),
            "all_joint_state_pearson_correlations_positive": all(
                metrics["weighted_pearson_correlation"] > 0.0
                for metrics in per_state.values()
            ),
            "permuted_action_increases_held_out_mse": (
                final_validation["permuted_action"][
                    "mse_increase_over_correct_action"
                ]
                > 0.0
            ),
            "seven_action_bin_mean_correlation_positive": (
                final_validation["action_bins"][
                    "mean_return_pearson_correlation"
                ]
                > 0.0
            ),
            "both_critics_independently_beat_mean_predictor": (
                final_validation["first_critic"]["mse"]
                < final_validation["first_critic"]["mean_predictor_baseline_mse"]
                and final_validation["second_critic"]["mse"]
                < final_validation["second_critic"]["mean_predictor_baseline_mse"]
            ),
            "critic_outputs_finite": outputs_finite,
            "critic_gradients_finite": gradients_finite,
            "grid_preferences_not_universally_boundary": (
                landscape["total_boundary_fraction"] < 1.0
            ),
            "actor_parameters_unchanged": actor_change == 0.0,
            "zero_environment_and_online_sac_steps": True,
        }
        rescale_critic_output(model, target_mean, target_std)
        model_path = output_path.with_suffix(".critic_model.zip")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path))
        report = {
            "project": "V10",
            "timestamp": datetime.now().astimezone().isoformat(),
            "scope": scope,
            "contract": str(
                (
                    contract_path
                    or ROOT
                    / "docs"
                    / "V10_FROZEN_BEHAVIOR_CRITIC_EFFECT_CONTRACT.md"
                ).resolve()
            ),
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "temporal_contract": temporal_contract,
            "seed": seed,
            "training": {
                "gradient_updates_requested": gradient_steps,
                "gradient_updates_completed": completed,
                "batch_size": 128,
                "learning_rate": 3e-4,
                "gamma": gamma,
                "network_architecture": [128, 128],
                "objective": "twin_critic_mse_to_standardized_complete_episode_return",
                "target_weighted_mean": target_mean,
                "target_weighted_std": target_std,
                "initial_mean_loss": initial_loss,
                "final_mean_loss": final_loss,
            },
            "train_replay": train.summary().__dict__,
            "validation_replay": validation.summary().__dict__,
            "checkpoint_results": checkpoint_rows,
            "final_validation": final_validation,
            "validation_grid_landscape": landscape,
            "actor_maximum_parameter_change": actor_change,
            "optimizer_steps": completed,
            "environment_steps": 0,
            "online_sac_steps": 0,
            "critic_model": str(model_path.resolve()),
            "critic_model_sha256": sha256_file(model_path),
            "gates": gates,
            "all_gates_passed": all(gates.values()),
            "decision": (
                "run confirmation seeds 4702 and 4703"
                if all(gates.values())
                else "stop before confirmation seeds and Actor fitting"
            ),
            "source_hashes": {
                str(config_path.resolve()): sha256(config_path),
                str(train_path.resolve()): sha256(train_path),
                str(validation_path.resolve()): sha256(validation_path),
                str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
                **(
                    {
                        str(entry_script_path.resolve()): sha256(
                            entry_script_path.resolve()
                        )
                    }
                    if entry_script_path is not None
                    else {}
                ),
            },
        }
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        return report
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument("--seed", type=int, default=4701)
    parser.add_argument("--gradient-steps", type=int, default=3750)
    parser.add_argument(
        "--output",
        type=Path,
        default=(ROOT / "reports" / "E1_FROZEN_BEHAVIOR_CRITIC_EFFECT_SEED4701.json"),
    )
    args = parser.parse_args()
    if args.gradient_steps <= 0:
        raise ValueError("gradient steps must be positive")
    report = audit(
        config_path=args.config,
        train_path=args.train,
        validation_path=args.validation,
        output_path=args.output,
        seed=args.seed,
        gradient_steps=args.gradient_steps,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
                "final_validation": report["final_validation"]["aggregate"],
                "grid_landscape": report["validation_grid_landscape"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
