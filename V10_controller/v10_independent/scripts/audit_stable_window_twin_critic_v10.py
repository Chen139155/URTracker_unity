"""Training-only folds and one held-out audit for the stable-window Critic."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import rankdata
from stable_baselines3 import SAC
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.stable_window_critic import (
    STABLE_WINDOW_CRITIC_PROFILE,
    StableWindowCriticDataset,
    load_stable_window_critic_dataset,
    sha256,
)


SEED = 4701
LEARNING_RATE = 3e-4
BATCH_SIZE = 128
NETWORK_ARCHITECTURE = (64, 64)
CONTRACT = ROOT / "docs" / "V10_STABLE_WINDOW_TWIN_CRITIC_CONTRACT.md"


def _normalized_weights(dataset: StableWindowCriticDataset, indices: np.ndarray) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    arrays = dataset.arrays
    strata = arrays["collection_stratum_codes"][selected].astype(np.int64)
    episodes = arrays["episode_ids"][selected].astype(np.int64)
    runs = arrays["action_run_ids"][selected].astype(np.int64)
    weights = np.zeros(len(selected), dtype=np.float64)
    for stratum in (0, 1):
        stratum_mask = strata == stratum
        run_keys = np.stack((episodes[stratum_mask], runs[stratum_mask]), axis=1)
        unique_runs, inverse = np.unique(run_keys, axis=0, return_inverse=True)
        if len(unique_runs) == 0:
            raise ValueError(f"subset has no action run in stratum {stratum}")
        for run_index in range(len(unique_runs)):
            local = np.flatnonzero(stratum_mask)[inverse == run_index]
            weights[local] = 0.5 / len(unique_runs) / len(local)
    if not np.isclose(np.sum(weights), 1.0):
        raise ValueError("subset weights do not sum to one")
    return weights


def _weighted_correlation(left: np.ndarray, right: np.ndarray, weights: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    left_centered = left - np.sum(weights * left)
    right_centered = right - np.sum(weights * right)
    denominator = np.sqrt(
        np.sum(weights * left_centered**2)
        * np.sum(weights * right_centered**2)
    )
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(weights * left_centered * right_centered) / denominator)


def _metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    weights: np.ndarray,
    *,
    baseline_value: float,
) -> dict[str, float]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    mse = float(np.sum(weights * (predictions - targets) ** 2))
    baseline_mse = float(np.sum(weights * (baseline_value - targets) ** 2))
    return {
        "mse": mse,
        "training_mean_baseline_mse": baseline_mse,
        "mse_improvement_over_baseline": baseline_mse - mse,
        "weighted_pearson_correlation": _weighted_correlation(
            targets, predictions, weights
        ),
        "weighted_spearman_correlation": _weighted_correlation(
            rankdata(targets), rankdata(predictions), weights
        ),
    }


def _make_model(config: V10EnvConfig, *, seed: int) -> tuple[V10AssistEnv, SAC]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = V10AssistEnv(config, seed=seed)
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=LEARNING_RATE,
        buffer_size=1_000,
        learning_starts=0,
        batch_size=BATCH_SIZE,
        tau=0.005,
        gamma=float(config.reward_discount_gamma),
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        target_entropy="auto",
        policy_kwargs={"net_arch": list(NETWORK_ARCHITECTURE)},
        seed=seed,
        device="cpu",
        verbose=0,
    )
    return env, model


def _predict(
    model: SAC,
    dataset: StableWindowCriticDataset,
    indices: np.ndarray,
    *,
    target_mean: float,
    target_std: float,
    actions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(indices, dtype=np.int64)
    observations = dataset.arrays["observations"][selected]
    selected_actions = (
        dataset.arrays["actions"][selected] if actions is None else actions
    )
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(selected), 8192):
            stop = min(start + 8192, len(selected))
            observation_tensor = torch.as_tensor(
                observations[start:stop], dtype=torch.float32, device=model.device
            )
            action_tensor = torch.as_tensor(
                selected_actions[start:stop], dtype=torch.float32, device=model.device
            )
            first, second = model.critic(observation_tensor, action_tensor)
            first_parts.append(first.detach().cpu().numpy().reshape(-1))
            second_parts.append(second.detach().cpu().numpy().reshape(-1))
    first_values = np.concatenate(first_parts) * target_std + target_mean
    second_values = np.concatenate(second_parts) * target_std + target_mean
    return first_values.astype(np.float64), second_values.astype(np.float64)


def _evaluate(
    model: SAC,
    dataset: StableWindowCriticDataset,
    indices: np.ndarray,
    *,
    target_mean: float,
    target_std: float,
    permutation_seed: int,
) -> dict[str, Any]:
    selected = np.asarray(indices, dtype=np.int64)
    weights = _normalized_weights(dataset, selected)
    targets = dataset.arrays["targets"][selected].astype(np.float64)
    first, second = _predict(
        model,
        dataset,
        selected,
        target_mean=target_mean,
        target_std=target_std,
    )
    minimum = np.minimum(first, second)
    permutation = np.random.default_rng(permutation_seed).permutation(len(selected))
    permuted_actions = dataset.arrays["actions"][selected][permutation]
    permuted_first, permuted_second = _predict(
        model,
        dataset,
        selected,
        target_mean=target_mean,
        target_std=target_std,
        actions=permuted_actions,
    )
    predictors = {
        "first_critic": (first, permuted_first),
        "second_critic": (second, permuted_second),
        "conservative_minimum": (
            minimum,
            np.minimum(permuted_first, permuted_second),
        ),
    }
    result: dict[str, Any] = {}
    for name, (prediction, permuted_prediction) in predictors.items():
        correct = _metrics(
            targets, prediction, weights, baseline_value=target_mean
        )
        permuted = _metrics(
            targets, permuted_prediction, weights, baseline_value=target_mean
        )
        result[name] = {
            **correct,
            "permuted_action_mse": permuted["mse"],
            "permuted_action_mse_increase": permuted["mse"] - correct["mse"],
        }
    result["sample_count"] = int(len(selected))
    result["weight_sum"] = float(np.sum(weights))
    return result


def _fit_once(
    config: V10EnvConfig,
    dataset: StableWindowCriticDataset,
    fit_indices: np.ndarray,
    *,
    seed: int,
) -> tuple[V10AssistEnv, SAC, dict[str, Any]]:
    selected = np.asarray(fit_indices, dtype=np.int64)
    weights = _normalized_weights(dataset, selected)
    targets = dataset.arrays["targets"][selected].astype(np.float64)
    target_mean = float(np.sum(weights * targets))
    target_variance = float(np.sum(weights * (targets - target_mean) ** 2))
    target_std = float(np.sqrt(target_variance))
    if target_std <= 1e-8:
        raise ValueError("stable-window targets require nonzero weighted variance")

    env, model = _make_model(config, seed=seed)
    actor_before = [parameter.detach().cpu().clone() for parameter in model.actor.parameters()]
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=LEARNING_RATE)
    order = np.random.default_rng(seed).permutation(len(selected))
    outputs_finite = True
    gradients_finite = True
    optimizer_steps = 0
    for start in range(0, len(order), BATCH_SIZE):
        local = order[start : start + BATCH_SIZE]
        global_indices = selected[local]
        observation_tensor = torch.as_tensor(
            dataset.arrays["observations"][global_indices],
            dtype=torch.float32,
            device=model.device,
        )
        action_tensor = torch.as_tensor(
            dataset.arrays["actions"][global_indices],
            dtype=torch.float32,
            device=model.device,
        )
        target_tensor = torch.as_tensor(
            (targets[local] - target_mean) / target_std,
            dtype=torch.float32,
            device=model.device,
        )
        weight_tensor = torch.as_tensor(
            weights[local] * len(selected),
            dtype=torch.float32,
            device=model.device,
        )
        first, second = model.critic(observation_tensor, action_tensor)
        first = first.reshape(-1)
        second = second.reshape(-1)
        loss = 0.5 * torch.mean(
            weight_tensor * ((first - target_tensor) ** 2 + (second - target_tensor) ** 2)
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
        optimizer_steps += 1

    actor_change = max(
        float(torch.max(torch.abs(before - after.detach().cpu())).item())
        for before, after in zip(actor_before, model.actor.parameters(), strict=True)
    )
    fit_summary = {
        "sample_count": int(len(selected)),
        "one_pass_completed": bool(outputs_finite and gradients_finite),
        "samples_seen": int(len(selected) if outputs_finite and gradients_finite else optimizer_steps * BATCH_SIZE),
        "optimizer_steps": optimizer_steps,
        "target_weighted_mean": target_mean,
        "target_weighted_standard_deviation": target_std,
        "actor_maximum_parameter_change": actor_change,
        "critic_outputs_finite": outputs_finite,
        "critic_gradients_finite": gradients_finite,
    }
    return env, model, fit_summary


def _fold_ids(dataset: StableWindowCriticDataset) -> tuple[np.ndarray, list[float]]:
    phases = np.round(dataset.arrays["initial_phases_rad"].astype(np.float64), 6)
    values = sorted(float(value) for value in np.unique(phases))
    if len(values) != 4:
        raise ValueError(f"expected four trajectory phases, received {values}")
    fold_ids = np.asarray([values.index(float(value)) for value in phases], dtype=np.int8)
    for root_seed in np.unique(dataset.arrays["root_seeds"]):
        root_folds = np.unique(fold_ids[dataset.arrays["root_seeds"] == root_seed])
        if len(root_folds) != 1:
            raise ValueError("one root seed was split across trajectory folds")
    return fold_ids, values


def _prediction_gate(metrics: dict[str, float]) -> bool:
    return bool(
        metrics["mse_improvement_over_baseline"] > 0.0
        and metrics["weighted_pearson_correlation"] > 0.0
        and metrics["weighted_spearman_correlation"] > 0.0
        and metrics["permuted_action_mse_increase"] > 0.0
    )


def audit(
    *,
    config_path: Path,
    train_path: Path,
    validation_path: Path,
    output_path: Path,
    model_path: Path,
) -> dict[str, Any]:
    if output_path.exists() or model_path.exists():
        raise FileExistsError("stable-window Critic output artifact already exists")
    config = V10EnvConfig.from_yaml(config_path)
    train = load_stable_window_critic_dataset(train_path)
    validation = load_stable_window_critic_dataset(validation_path)
    expected = {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_data_profile": STABLE_WINDOW_CRITIC_PROFILE,
    }
    for dataset in (train, validation):
        mismatches = {
            name: (dataset.manifest.get(name), value)
            for name, value in expected.items()
            if dataset.manifest.get(name) != value
        }
        if mismatches:
            raise ValueError(f"stable-window manifest mismatch: {mismatches}")

    fold_ids, fold_phases = _fold_ids(train)
    folds: list[dict[str, Any]] = []
    all_folds_passed = True
    for fold_id, phase in enumerate(fold_phases):
        fit_indices = np.flatnonzero(fold_ids != fold_id)
        holdout_indices = np.flatnonzero(fold_ids == fold_id)
        env, model, fit_summary = _fit_once(
            config, train, fit_indices, seed=SEED + fold_id
        )
        try:
            holdout = _evaluate(
                model,
                train,
                holdout_indices,
                target_mean=fit_summary["target_weighted_mean"],
                target_std=fit_summary["target_weighted_standard_deviation"],
                permutation_seed=SEED + 10_000 + fold_id,
            )
        finally:
            env.close()
        conservative_passed = _prediction_gate(holdout["conservative_minimum"])
        fold_passed = bool(
            fit_summary["one_pass_completed"]
            and fit_summary["actor_maximum_parameter_change"] == 0.0
            and conservative_passed
        )
        folds.append({
            "fold_id": fold_id,
            "held_out_initial_phase_rad": phase,
            "fit": fit_summary,
            "holdout": holdout,
            "gates": {
                "one_pass_completed": fit_summary["one_pass_completed"],
                "actor_parameters_unchanged": fit_summary["actor_maximum_parameter_change"] == 0.0,
                "conservative_minimum_beats_baseline": holdout["conservative_minimum"]["mse_improvement_over_baseline"] > 0.0,
                "conservative_minimum_pearson_positive": holdout["conservative_minimum"]["weighted_pearson_correlation"] > 0.0,
                "conservative_minimum_spearman_positive": holdout["conservative_minimum"]["weighted_spearman_correlation"] > 0.0,
                "permuted_action_increases_conservative_mse": holdout["conservative_minimum"]["permuted_action_mse_increase"] > 0.0,
            },
            "all_gates_passed": fold_passed,
        })
        all_folds_passed &= fold_passed

    final_fit: dict[str, Any] | None = None
    final_validation: dict[str, Any] | None = None
    validation_gates: dict[str, bool] | None = None
    model_sha256: str | None = None
    if all_folds_passed:
        full_indices = np.arange(train.size, dtype=np.int64)
        env, model, final_fit = _fit_once(config, train, full_indices, seed=SEED)
        try:
            final_validation = _evaluate(
                model,
                validation,
                np.arange(validation.size, dtype=np.int64),
                target_mean=final_fit["target_weighted_mean"],
                target_std=final_fit["target_weighted_standard_deviation"],
                permutation_seed=SEED + 20_000,
            )
            validation_gates = {
                name: _prediction_gate(final_validation[name])
                for name in (
                    "first_critic", "second_critic", "conservative_minimum"
                )
            }
            validation_gates["one_pass_completed"] = final_fit["one_pass_completed"]
            validation_gates["actor_parameters_unchanged"] = final_fit["actor_maximum_parameter_change"] == 0.0
            model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "critic_state_dict": model.critic.state_dict(),
                    "target_weighted_mean": final_fit["target_weighted_mean"],
                    "target_weighted_standard_deviation": final_fit["target_weighted_standard_deviation"],
                    "network_architecture": NETWORK_ARCHITECTURE,
                    "observation_dimension": 14,
                    "action_dimension": 1,
                    "configuration_revision": CONFIGURATION_REVISION,
                    "observation_contract": OBSERVATION_CONTRACT_VERSION,
                    "action_contract": ACTION_CONTRACT_VERSION,
                },
                model_path,
            )
            model_sha256 = sha256(model_path)
        finally:
            env.close()

    all_validation_gates_passed = bool(
        validation_gates is not None and all(validation_gates.values())
    )
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "stable-window twin Critic training-only folds and held-out audit",
        "contract": str(CONTRACT.resolve()),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "critic_data_profile": STABLE_WINDOW_CRITIC_PROFILE,
        "seed": SEED,
        "training_contract": {
            "network_architecture": list(NETWORK_ARCHITECTURE),
            "twin_critics": True,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "passes_per_fit": 1,
            "sampling_without_replacement": True,
            "stratum_weight_each": 0.5,
            "actor_updates": 0,
            "sac_updates": 0,
            "simulator_steps": 0,
        },
        "fold_phases_rad": fold_phases,
        "training_folds": folds,
        "all_training_folds_passed": all_folds_passed,
        "full_training_fit": final_fit,
        "untouched_validation": final_validation,
        "validation_gates": validation_gates,
        "all_validation_gates_passed": all_validation_gates_passed,
        "critic_model": str(model_path.resolve()) if model_path.exists() else None,
        "critic_model_sha256": model_sha256,
        "optimizer_steps": int(
            sum(row["fit"]["optimizer_steps"] for row in folds)
            + (0 if final_fit is None else final_fit["optimizer_steps"])
        ),
        "actor_updates": 0,
        "joint_sac_updates": 0,
        "online_sac_steps": 0,
        "simulator_steps": 0,
        "decision": (
            "stop before full fit because at least one training fold failed"
            if not all_folds_passed
            else (
                "eligible for a separate same-state counterfactual audit"
                if all_validation_gates_passed
                else "stop before same-state audit, Actor, and SAC"
            )
        ),
        "source_hashes": {
            str(path.resolve()): sha256(path)
            for path in (
                config_path,
                train_path,
                train_path.with_suffix(".manifest.json"),
                validation_path,
                validation_path.with_suffix(".manifest.json"),
                CONTRACT,
                Path(__file__),
            )
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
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
        default=ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_TRAIN_DATASET.npz",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_VALIDATION_DATASET.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_TWIN_CRITIC_AUDIT.json",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_TWIN_CRITIC.critic.pt",
    )
    args = parser.parse_args()
    report = audit(
        config_path=args.config,
        train_path=args.train,
        validation_path=args.validation,
        output_path=args.output,
        model_path=args.model,
    )
    print(json.dumps({
        "output": str(args.output),
        "all_training_folds_passed": report["all_training_folds_passed"],
        "fold_gates": [row["gates"] for row in report["training_folds"]],
        "validation_gates": report["validation_gates"],
        "decision": report["decision"],
    }, indent=2))
    raise SystemExit(0 if report["all_validation_gates_passed"] else 2)


if __name__ == "__main__":
    main()
