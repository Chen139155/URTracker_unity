"""Train and audit a twin Critic on same-state centered action returns."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from stable_baselines3 import SAC
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit_frozen_behavior_critic_effect_v10 import (
    actor_maximum_change,
    actor_state,
    rescale_critic_output,
    sha256,
)
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.model_metadata import sha256_file
from v10_policy.paired_block_advantage import (
    PAIRED_ADVANTAGE_PROFILE,
    PairedBlockAdvantageDataset,
    action_selection_summary,
    load_paired_block_advantage_dataset,
    normalized_weights,
)


STATE_BATCH_SIZE = 64
LEARNING_RATE = 3e-4
GRADIENT_UPDATES = 600
MACRO_GAMMA = 0.99**25


def validate_contract(
    dataset: PairedBlockAdvantageDataset,
    *,
    split: str,
    config: V10EnvConfig,
) -> None:
    expected = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "paired_advantage_profile": PAIRED_ADVANTAGE_PROFILE,
        "split": split,
    }
    mismatches = {
        name: (dataset.manifest.get(name), value)
        for name, value in expected.items()
        if dataset.manifest.get(name) != value
    }
    if mismatches:
        raise ValueError(f"paired advantage manifest mismatch: {mismatches}")


def critic_action_values(
    model: SAC,
    dataset: PairedBlockAdvantageDataset,
    *,
    target_rms: float,
    outputs_are_standardized: bool,
) -> tuple[np.ndarray, np.ndarray]:
    observations = dataset.arrays["observations"]
    actions = dataset.arrays["normalized_action_grid"]
    state_count = len(observations)
    repeated_observations = np.repeat(observations, len(actions), axis=0)
    tiled_actions = np.tile(actions, (state_count, 1))
    with torch.no_grad():
        observation_tensor = torch.as_tensor(
            repeated_observations, dtype=torch.float32, device=model.device
        )
        action_tensor = torch.as_tensor(
            tiled_actions, dtype=torch.float32, device=model.device
        )
        first, second = model.critic(observation_tensor, action_tensor)
    first_values = first.detach().cpu().numpy().reshape(state_count, len(actions))
    second_values = second.detach().cpu().numpy().reshape(state_count, len(actions))
    if outputs_are_standardized:
        first_values = first_values * target_rms
        second_values = second_values * target_rms
    return first_values.astype(np.float64), second_values.astype(np.float64)


def full_centered_loss(
    model: SAC,
    dataset: PairedBlockAdvantageDataset,
    *,
    target_rms: float,
) -> float:
    first, second = critic_action_values(
        model,
        dataset,
        target_rms=target_rms,
        outputs_are_standardized=False,
    )
    first -= np.mean(first, axis=1, keepdims=True)
    second -= np.mean(second, axis=1, keepdims=True)
    targets = dataset.arrays["centered_returns"].astype(np.float64) / target_rms
    weights = normalized_weights(dataset.arrays["sampling_weights"])
    first_error = np.mean((first - targets) ** 2, axis=1)
    second_error = np.mean((second - targets) ** 2, axis=1)
    return float(0.5 * np.sum(weights * (first_error + second_error)))


def evaluate(
    model: SAC,
    dataset: PairedBlockAdvantageDataset,
    *,
    target_rms: float,
) -> dict[str, Any]:
    first, second = critic_action_values(
        model,
        dataset,
        target_rms=target_rms,
        outputs_are_standardized=True,
    )
    minimum = np.minimum(first, second)
    result = action_selection_summary(
        returns=dataset.arrays["empirical_returns"],
        predicted_values=minimum,
        weights=dataset.arrays["sampling_weights"],
        joint_state_codes=dataset.arrays["joint_state_codes"],
        residual_grid=dataset.arrays["residual_action_grid"],
    )
    result["twin_mean_absolute_difference"] = float(
        np.mean(np.abs(first - second))
    )
    result["mean_predicted_action_span"] = float(
        np.mean(np.max(minimum, axis=1) - np.min(minimum, axis=1))
    )
    return result


def audit(
    *,
    config_path: Path,
    train_path: Path,
    validation_path: Path,
    output_path: Path,
    seed: int,
) -> dict[str, Any]:
    if output_path.exists() or output_path.with_suffix(".critic_model.zip").exists():
        raise FileExistsError(f"centered Critic artifact already exists: {output_path}")
    config = V10EnvConfig.from_yaml(config_path)
    train = load_paired_block_advantage_dataset(train_path)
    validation = load_paired_block_advantage_dataset(validation_path)
    validate_contract(train, split="train", config=config)
    validate_contract(validation, split="validation", config=config)
    train_weights = normalized_weights(train.arrays["sampling_weights"])
    centered_targets = train.arrays["centered_returns"].astype(np.float64)
    target_rms = float(
        np.sqrt(np.sum(train_weights * np.mean(centered_targets**2, axis=1)))
    )
    if target_rms <= 1e-8:
        raise ValueError("centered action targets require nonzero RMS")

    np.random.seed(seed)
    torch.manual_seed(seed)
    env = V10AssistEnv(config, seed=seed)
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=LEARNING_RATE,
        buffer_size=1_000,
        learning_starts=0,
        batch_size=128,
        tau=0.005,
        gamma=MACRO_GAMMA,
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
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    checkpoints = [0, 150, 300, 450, 600]
    checkpoint_rows = []
    outputs_finite = True
    gradients_finite = True
    completed = 0
    try:
        for checkpoint in checkpoints:
            while completed < checkpoint:
                indices = rng.choice(
                    train.state_count,
                    size=STATE_BATCH_SIZE,
                    replace=True,
                    p=train_weights,
                )
                observations = np.repeat(
                    train.arrays["observations"][indices], 7, axis=0
                )
                actions = np.tile(
                    train.arrays["normalized_action_grid"],
                    (STATE_BATCH_SIZE, 1),
                )
                targets = (
                    train.arrays["centered_returns"][indices] / target_rms
                )
                observation_tensor = torch.as_tensor(
                    observations, dtype=torch.float32, device=model.device
                )
                action_tensor = torch.as_tensor(
                    actions, dtype=torch.float32, device=model.device
                )
                target_tensor = torch.as_tensor(
                    targets, dtype=torch.float32, device=model.device
                )
                first, second = model.critic(
                    observation_tensor, action_tensor
                )
                first = first.reshape(STATE_BATCH_SIZE, 7)
                second = second.reshape(STATE_BATCH_SIZE, 7)
                first_centered = first - torch.mean(first, dim=1, keepdim=True)
                second_centered = second - torch.mean(second, dim=1, keepdim=True)
                loss = 0.5 * (
                    F.mse_loss(first_centered, target_tensor)
                    + F.mse_loss(second_centered, target_tensor)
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
                    parameter.grad is None
                    or bool(torch.isfinite(parameter.grad).all())
                    for parameter in model.critic.parameters()
                )
                if not gradients_finite:
                    break
                optimizer.step()
                completed += 1
            checkpoint_rows.append(
                {
                    "gradient_updates": completed,
                    "full_training_centered_mse": full_centered_loss(
                        model, train, target_rms=target_rms
                    ),
                    "validation": evaluate(
                        model, validation, target_rms=target_rms
                    ),
                }
            )
            if not outputs_finite or not gradients_finite:
                break

        initial_loss = float(checkpoint_rows[0]["full_training_centered_mse"])
        final_loss = float(checkpoint_rows[-1]["full_training_centered_mse"])
        final_validation = checkpoint_rows[-1]["validation"]
        per_state = final_validation["per_joint_state"]
        actor_change = actor_maximum_change(initial_actor, model)
        gates = {
            "critic_fit_loss_decreased": final_loss < initial_loss,
            "selected_mean_return_beats_dynamic_best_shared": (
                final_validation["weighted_mean_gain_over_best_shared"] > 0.0
            ),
            "all_joint_state_mean_gains_nonnegative": all(
                metrics["weighted_mean_gain_over_best_shared"] >= 0.0
                for metrics in per_state.values()
            ),
            "overall_within_state_spearman_positive": (
                final_validation["weighted_mean_within_state_spearman"] > 0.0
            ),
            "all_joint_state_spearman_positive": all(
                metrics["weighted_mean_within_state_spearman"] > 0.0
                for metrics in per_state.values()
            ),
            "critic_does_not_add_boundary_selection": (
                final_validation["selected_boundary_fraction"]
                <= final_validation["oracle_boundary_required_fraction"] + 1e-12
            ),
            "all_selected_boundaries_have_empirical_support": (
                final_validation["unsupported_boundary_fraction"] == 0.0
            ),
            "critic_outputs_finite": outputs_finite,
            "critic_gradients_finite": gradients_finite,
            "actor_parameters_unchanged": actor_change == 0.0,
            "zero_simulator_actor_joint_and_online_sac_updates": True,
        }
        rescale_critic_output(model, 0.0, target_rms)
        model_path = output_path.with_suffix(".critic_model.zip")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path))
        report = {
            "project": "V10",
            "timestamp": datetime.now().astimezone().isoformat(),
            "scope": "centered_same_state_action_advantage_twin_critic_audit",
            "contract": str(
                (
                    ROOT
                    / "docs"
                    / "V10_CENTERED_ACTION_ADVANTAGE_CRITIC_CONTRACT.md"
                ).resolve()
            ),
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "paired_advantage_profile": PAIRED_ADVANTAGE_PROFILE,
            "seed": seed,
            "training": {
                "gradient_updates_requested": GRADIENT_UPDATES,
                "gradient_updates_completed": completed,
                "state_group_batch_size": STATE_BATCH_SIZE,
                "actions_per_state_group": 7,
                "learning_rate": LEARNING_RATE,
                "network_architecture": [128, 128],
                "objective": "twin_mse_to_same_state_centered_action_return",
                "target_weighted_rms": target_rms,
                "absolute_return_used_as_target": False,
                "shared_action_used_as_target": False,
                "validation_selected_early_stopping": False,
                "initial_full_training_loss": initial_loss,
                "final_full_training_loss": final_loss,
            },
            "train_dataset": str(train_path.resolve()),
            "validation_dataset": str(validation_path.resolve()),
            "checkpoint_results": checkpoint_rows,
            "final_validation": final_validation,
            "actor_maximum_parameter_change": actor_change,
            "optimizer_steps": completed,
            "environment_steps": 0,
            "actor_updates": 0,
            "joint_sac_updates": 0,
            "online_sac_steps": 0,
            "critic_model": str(model_path.resolve()),
            "critic_model_sha256": sha256_file(model_path),
            "gates": gates,
            "all_gates_passed": all(gates.values()),
            "decision": (
                "run next registered confirmation seed"
                if all(gates.values())
                else "stop before the next seed and Actor fitting"
            ),
            "source_hashes": {
                str(config_path.resolve()): sha256(config_path),
                str(train_path.resolve()): sha256(train_path),
                str(train_path.with_suffix(".manifest.json").resolve()): sha256(
                    train_path.with_suffix(".manifest.json")
                ),
                str(validation_path.resolve()): sha256(validation_path),
                str(
                    validation_path.with_suffix(".manifest.json").resolve()
                ): sha256(validation_path.with_suffix(".manifest.json")),
                str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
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
            ROOT / "reports" / "E1_PAIRED_BLOCK_ADVANTAGE_TRAIN_DATASET.npz"
        ),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_PAIRED_BLOCK_ADVANTAGE_VALIDATION_DATASET.npz"
        ),
    )
    parser.add_argument("--seed", type=int, default=4701)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_CENTERED_ACTION_ADVANTAGE_CRITIC_SEED4701.json"
        ),
    )
    args = parser.parse_args()
    report = audit(
        config_path=args.config,
        train_path=args.train,
        validation_path=args.validation,
        output_path=args.output,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
                "final_validation": report["final_validation"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
