"""Select a centered Critic stopping point using training-only grouped folds."""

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

from audit_centered_action_advantage_critic_v10 import (
    LEARNING_RATE,
    MACRO_GAMMA,
    STATE_BATCH_SIZE,
    critic_action_values,
    full_centered_loss,
    validate_contract,
)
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
from v10_policy.centered_critic_selection import (
    REGISTERED_CHECKPOINTS,
    quarter_phase_fold_ids,
    select_checkpoint_by_oof_gain,
    validate_group_folds,
)
from v10_policy.model_metadata import sha256_file
from v10_policy.paired_block_advantage import (
    PAIRED_ADVANTAGE_PROFILE,
    PairedBlockAdvantageDataset,
    action_selection_summary,
    coverage_weights_from_codes,
    load_paired_block_advantage_dataset,
    normalized_weights,
)


SEED = 4701
CHECKPOINTS_WITH_ZERO = (0, *REGISTERED_CHECKPOINTS)
CONTRACT = ROOT / "docs" / "V10_CENTERED_CRITIC_TRAINING_ONLY_MODEL_SELECTION_CONTRACT.md"


def subset_dataset(
    dataset: PairedBlockAdvantageDataset,
    indices: np.ndarray,
) -> PairedBlockAdvantageDataset:
    selected = np.asarray(indices, dtype=np.int64)
    arrays: dict[str, np.ndarray] = {}
    for name, values in dataset.arrays.items():
        if name in {"normalized_action_grid", "residual_action_grid"}:
            arrays[name] = values.copy()
        elif values.shape[0] == dataset.state_count:
            arrays[name] = values[selected].copy()
        else:
            raise ValueError(f"unclassified paired-data axis for {name}")
    arrays["sampling_weights"] = coverage_weights_from_codes(
        arrays["joint_state_codes"]
    )
    return PairedBlockAdvantageDataset(
        arrays=arrays,
        manifest={**dataset.manifest, "split": "train"},
    )


def make_model(config: V10EnvConfig, *, seed: int) -> tuple[V10AssistEnv, SAC]:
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
    return env, model


def train_fold(
    *,
    config: V10EnvConfig,
    fit: PairedBlockAdvantageDataset,
    holdout: PairedBlockAdvantageDataset,
    seed: int,
) -> dict[str, Any]:
    fit_weights = normalized_weights(fit.arrays["sampling_weights"])
    targets = fit.arrays["centered_returns"].astype(np.float64)
    target_rms = float(
        np.sqrt(np.sum(fit_weights * np.mean(targets**2, axis=1)))
    )
    if target_rms <= 1e-8:
        raise ValueError("centered action targets require nonzero RMS")

    np.random.seed(seed)
    torch.manual_seed(seed)
    env, model = make_model(config, seed=seed)
    initial_actor = actor_state(model)
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    completed = 0
    outputs_finite = True
    gradients_finite = True
    rows: list[dict[str, Any]] = []
    predictions: dict[int, np.ndarray] = {}
    try:
        for checkpoint in CHECKPOINTS_WITH_ZERO:
            while completed < checkpoint:
                indices = rng.choice(
                    fit.state_count,
                    size=STATE_BATCH_SIZE,
                    replace=True,
                    p=fit_weights,
                )
                observations = np.repeat(
                    fit.arrays["observations"][indices], 7, axis=0
                )
                actions = np.tile(
                    fit.arrays["normalized_action_grid"],
                    (STATE_BATCH_SIZE, 1),
                )
                batch_targets = fit.arrays["centered_returns"][indices] / target_rms
                observation_tensor = torch.as_tensor(
                    observations, dtype=torch.float32, device=model.device
                )
                action_tensor = torch.as_tensor(
                    actions, dtype=torch.float32, device=model.device
                )
                target_tensor = torch.as_tensor(
                    batch_targets, dtype=torch.float32, device=model.device
                )
                first, second = model.critic(observation_tensor, action_tensor)
                first = first.reshape(STATE_BATCH_SIZE, 7)
                second = second.reshape(STATE_BATCH_SIZE, 7)
                first -= torch.mean(first, dim=1, keepdim=True)
                second -= torch.mean(second, dim=1, keepdim=True)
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
                    parameter.grad is None
                    or bool(torch.isfinite(parameter.grad).all())
                    for parameter in model.critic.parameters()
                )
                if not gradients_finite:
                    break
                optimizer.step()
                completed += 1

            first_values, second_values = critic_action_values(
                model,
                holdout,
                target_rms=target_rms,
                outputs_are_standardized=True,
            )
            prediction = np.minimum(first_values, second_values)
            predictions[checkpoint] = prediction
            summary = action_selection_summary(
                returns=holdout.arrays["empirical_returns"],
                predicted_values=prediction,
                weights=holdout.arrays["sampling_weights"],
                joint_state_codes=holdout.arrays["joint_state_codes"],
                residual_grid=holdout.arrays["residual_action_grid"],
            )
            rows.append(
                {
                    "gradient_updates": completed,
                    "fit_centered_mse": full_centered_loss(
                        model, fit, target_rms=target_rms
                    ),
                    "holdout": summary,
                }
            )
            if not outputs_finite or not gradients_finite:
                break
        return {
            "rows": rows,
            "predictions": predictions,
            "target_rms": target_rms,
            "outputs_finite": outputs_finite,
            "gradients_finite": gradients_finite,
            "actor_maximum_parameter_change": actor_maximum_change(
                initial_actor, model
            ),
        }
    finally:
        env.close()


def fit_full_model(
    *,
    config: V10EnvConfig,
    train: PairedBlockAdvantageDataset,
    updates: int,
    seed: int,
    model_path: Path,
) -> dict[str, Any]:
    weights = normalized_weights(train.arrays["sampling_weights"])
    targets = train.arrays["centered_returns"].astype(np.float64)
    target_rms = float(np.sqrt(np.sum(weights * np.mean(targets**2, axis=1))))
    np.random.seed(seed)
    torch.manual_seed(seed)
    env, model = make_model(config, seed=seed)
    initial_actor = actor_state(model)
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    outputs_finite = True
    gradients_finite = True
    initial_loss = full_centered_loss(model, train, target_rms=target_rms)
    try:
        for _ in range(updates):
            indices = rng.choice(
                train.state_count,
                size=STATE_BATCH_SIZE,
                replace=True,
                p=weights,
            )
            observations = np.repeat(train.arrays["observations"][indices], 7, axis=0)
            actions = np.tile(
                train.arrays["normalized_action_grid"], (STATE_BATCH_SIZE, 1)
            )
            batch_targets = train.arrays["centered_returns"][indices] / target_rms
            observation_tensor = torch.as_tensor(
                observations, dtype=torch.float32, device=model.device
            )
            action_tensor = torch.as_tensor(
                actions, dtype=torch.float32, device=model.device
            )
            target_tensor = torch.as_tensor(
                batch_targets, dtype=torch.float32, device=model.device
            )
            first, second = model.critic(observation_tensor, action_tensor)
            first = first.reshape(STATE_BATCH_SIZE, 7)
            second = second.reshape(STATE_BATCH_SIZE, 7)
            first -= torch.mean(first, dim=1, keepdim=True)
            second -= torch.mean(second, dim=1, keepdim=True)
            loss = 0.5 * (
                F.mse_loss(first, target_tensor)
                + F.mse_loss(second, target_tensor)
            )
            outputs_finite &= bool(
                torch.isfinite(first).all()
                and torch.isfinite(second).all()
                and torch.isfinite(loss)
            )
            optimizer.zero_grad()
            loss.backward()
            gradients_finite &= all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.critic.parameters()
            )
            if not outputs_finite or not gradients_finite:
                raise RuntimeError("non-finite full-data Critic fit")
            optimizer.step()
        final_loss = full_centered_loss(model, train, target_rms=target_rms)
        actor_change = actor_maximum_change(initial_actor, model)
        rescale_critic_output(model, 0.0, target_rms)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(model_path))
        return {
            "updates": updates,
            "target_rms": target_rms,
            "initial_centered_mse": initial_loss,
            "final_centered_mse": final_loss,
            "outputs_finite": outputs_finite,
            "gradients_finite": gradients_finite,
            "actor_maximum_parameter_change": actor_change,
            "model": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
        }
    finally:
        env.close()


def audit(
    *,
    config_path: Path,
    train_path: Path,
    train_source_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    model_path = output_path.with_suffix(".critic_model.zip")
    if output_path.exists() or model_path.exists():
        raise FileExistsError(f"training-only selection artifact exists: {output_path}")
    config = V10EnvConfig.from_yaml(config_path)
    train = load_paired_block_advantage_dataset(train_path)
    validate_contract(train, split="train", config=config)
    with np.load(train_source_path, allow_pickle=False) as archive:
        episode_ids = train.arrays["episode_ids"].astype(np.int64)
        source_episode_ids = archive["episode_episode_ids"].astype(np.int64)
        if not np.array_equal(source_episode_ids, np.arange(len(source_episode_ids))):
            raise ValueError("training source episode identifiers are not positional")
        group_ids = archive["episode_seeds"][episode_ids].astype(np.int64)
        phases = archive["episode_initial_phases_rad"][episode_ids].astype(np.float64)
        periods = archive["episode_trajectory_periods_seconds"][episode_ids]
        abilities = archive["episode_abilities"][episode_ids]
    fold_ids = quarter_phase_fold_ids(phases)
    validate_group_folds(group_ids, fold_ids)

    oof_predictions = {
        checkpoint: np.full_like(
            train.arrays["empirical_returns"], np.nan, dtype=np.float64
        )
        for checkpoint in REGISTERED_CHECKPOINTS
    }
    oof_counts = np.zeros(train.state_count, dtype=np.int8)
    fold_reports: list[dict[str, Any]] = []
    all_outputs_finite = True
    all_gradients_finite = True
    maximum_actor_change = 0.0
    for fold in range(4):
        holdout_indices = np.flatnonzero(fold_ids == fold)
        fit_indices = np.flatnonzero(fold_ids != fold)
        fit = subset_dataset(train, fit_indices)
        holdout = subset_dataset(train, holdout_indices)
        result = train_fold(
            config=config,
            fit=fit,
            holdout=holdout,
            seed=SEED,
        )
        for checkpoint in REGISTERED_CHECKPOINTS:
            oof_predictions[checkpoint][holdout_indices] = result["predictions"][
                checkpoint
            ]
        oof_counts[holdout_indices] += 1
        all_outputs_finite &= bool(result["outputs_finite"])
        all_gradients_finite &= bool(result["gradients_finite"])
        maximum_actor_change = max(
            maximum_actor_change,
            float(result["actor_maximum_parameter_change"]),
        )
        fold_reports.append(
            {
                "fold": fold,
                "held_out_phase_rad": float(phases[holdout_indices[0]]),
                "fit_state_count": int(len(fit_indices)),
                "holdout_state_count": int(len(holdout_indices)),
                "root_group_count": int(len(np.unique(group_ids[holdout_indices]))),
                "periods_seconds": sorted(
                    float(value) for value in np.unique(periods[holdout_indices])
                ),
                "abilities": sorted(
                    float(value) for value in np.unique(abilities[holdout_indices])
                ),
                "checkpoint_results": result["rows"],
                "outputs_finite": bool(result["outputs_finite"]),
                "gradients_finite": bool(result["gradients_finite"]),
                "actor_maximum_parameter_change": float(
                    result["actor_maximum_parameter_change"]
                ),
            }
        )

    checkpoint_summaries: dict[int, dict[str, Any]] = {}
    fold_gain_by_checkpoint: dict[int, list[float]] = {}
    for checkpoint in REGISTERED_CHECKPOINTS:
        prediction = oof_predictions[checkpoint]
        if not np.all(np.isfinite(prediction)):
            raise RuntimeError(f"checkpoint {checkpoint} has incomplete OOF values")
        checkpoint_summaries[checkpoint] = action_selection_summary(
            returns=train.arrays["empirical_returns"],
            predicted_values=prediction,
            weights=train.arrays["sampling_weights"],
            joint_state_codes=train.arrays["joint_state_codes"],
            residual_grid=train.arrays["residual_action_grid"],
        )
        fold_gain_by_checkpoint[checkpoint] = [
            float(
                fold_reports[fold]["checkpoint_results"][
                    CHECKPOINTS_WITH_ZERO.index(checkpoint)
                ]["holdout"]["weighted_mean_gain_over_best_shared"]
            )
            for fold in range(4)
        ]

    selected = select_checkpoint_by_oof_gain(checkpoint_summaries)
    selected_summary = checkpoint_summaries[selected]
    selected_joint = selected_summary["per_joint_state"]
    selected_losses_decreased = all(
        fold["checkpoint_results"][CHECKPOINTS_WITH_ZERO.index(selected)][
            "fit_centered_mse"
        ]
        < fold["checkpoint_results"][0]["fit_centered_mse"]
        for fold in fold_reports
    )
    gates = {
        "every_state_has_one_oof_prediction": bool(np.all(oof_counts == 1)),
        "all_root_groups_remain_within_one_fold": True,
        "each_fold_has_both_periods_and_all_abilities": all(
            len(fold["periods_seconds"]) == 2 and len(fold["abilities"]) == 3
            for fold in fold_reports
        ),
        "selected_oof_mean_gain_positive": (
            selected_summary["weighted_mean_gain_over_best_shared"] > 0.0
        ),
        "selected_gain_positive_in_every_fold": all(
            value > 0.0 for value in fold_gain_by_checkpoint[selected]
        ),
        "selected_all_joint_state_mean_gains_nonnegative": all(
            row["weighted_mean_gain_over_best_shared"] >= 0.0
            for row in selected_joint.values()
        ),
        "selected_overall_within_state_spearman_positive": (
            selected_summary["weighted_mean_within_state_spearman"] > 0.0
        ),
        "selected_all_joint_state_spearman_positive": all(
            row["weighted_mean_within_state_spearman"] > 0.0
            for row in selected_joint.values()
        ),
        "selected_does_not_add_boundary_selection": (
            selected_summary["selected_boundary_fraction"]
            <= selected_summary["oracle_boundary_required_fraction"] + 1e-12
        ),
        "selected_boundaries_have_empirical_support": (
            selected_summary["unsupported_boundary_fraction"] == 0.0
        ),
        "fit_loss_decreased_in_every_fold": selected_losses_decreased,
        "critic_outputs_finite": all_outputs_finite,
        "critic_gradients_finite": all_gradients_finite,
        "actor_parameters_unchanged": maximum_actor_change == 0.0,
        "zero_simulator_actor_joint_and_online_sac_updates": True,
        "consumed_validation_not_loaded": True,
    }
    passed = all(gates.values())
    final_fit = None
    if passed:
        final_fit = fit_full_model(
            config=config,
            train=train,
            updates=selected,
            seed=SEED,
            model_path=model_path,
        )
        passed &= bool(
            final_fit["final_centered_mse"] < final_fit["initial_centered_mse"]
            and final_fit["outputs_finite"]
            and final_fit["gradients_finite"]
            and final_fit["actor_maximum_parameter_change"] == 0.0
        )

    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "centered_critic_training_only_grouped_model_selection",
        "contract": str(CONTRACT.resolve()),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "paired_advantage_profile": PAIRED_ADVANTAGE_PROFILE,
        "seed": SEED,
        "candidate_checkpoints": list(REGISTERED_CHECKPOINTS),
        "selection_rule": "maximum pooled OOF measured gain; earliest exact tie",
        "fold_axis": "complete physical root group held out by trajectory phase",
        "root_group_count": int(len(np.unique(group_ids))),
        "fold_reports": fold_reports,
        "checkpoint_oof_summaries": {
            str(key): value for key, value in checkpoint_summaries.items()
        },
        "fold_gain_by_checkpoint": {
            str(key): value for key, value in fold_gain_by_checkpoint.items()
        },
        "selected_checkpoint": selected,
        "selected_oof_summary": selected_summary,
        "final_full_training_fit": final_fit,
        "optimizer_steps": 4 * max(REGISTERED_CHECKPOINTS)
        + (selected if final_fit is not None else 0),
        "environment_steps": 0,
        "actor_updates": 0,
        "joint_sac_updates": 0,
        "online_sac_steps": 0,
        "forbidden_consumed_validation_inputs": [
            "E1_PAIRED_BLOCK_ADVANTAGE_VALIDATION_DATASET.npz",
            "E1_CENTERED_ACTION_ADVANTAGE_CRITIC_SEED4701.json",
        ],
        "gates": gates,
        "all_gates_passed": passed,
        "decision": (
            "authorize one untouched confirmation dataset and evaluation"
            if passed
            else "stop before full-data fitting and confirmation generation"
        ),
        "source_hashes": {
            str(config_path.resolve()): sha256(config_path),
            str(train_path.resolve()): sha256(train_path),
            str(train_path.with_suffix(".manifest.json").resolve()): sha256(
                train_path.with_suffix(".manifest.json")
            ),
            str(train_source_path.resolve()): sha256(train_source_path),
            str(CONTRACT.resolve()): sha256(CONTRACT),
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "reports" / "E1_PAIRED_BLOCK_ADVANTAGE_TRAIN_DATASET.npz",
    )
    parser.add_argument(
        "--train-source",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_CENTERED_CRITIC_TRAINING_ONLY_MODEL_SELECTION.json"
        ),
    )
    args = parser.parse_args()
    report = audit(
        config_path=args.config,
        train_path=args.train,
        train_source_path=args.train_source,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "selected_checkpoint": report["selected_checkpoint"],
                "selected_oof_summary": report["selected_oof_summary"],
                "gates": report["gates"],
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
