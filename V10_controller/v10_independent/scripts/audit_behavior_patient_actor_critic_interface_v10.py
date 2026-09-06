"""Audit the untrained SAC network and V10 replay interface.

This audit performs no optimizer step and retains no model checkpoint. It
checks the current configuration, replay tensors, action mapping, network
forward/gradient paths, target-critic initialization, and save/load parity.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import torch
from stable_baselines3 import SAC
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.training import SACTrainingConfig


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def linear_layers(module: torch.nn.Module) -> list[dict[str, int]]:
    return [
        {"in_features": layer.in_features, "out_features": layer.out_features}
        for layer in module.modules()
        if isinstance(layer, torch.nn.Linear)
    ]


def gradient_summary(module: torch.nn.Module) -> dict[str, Any]:
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    present = [gradient for gradient in gradients if gradient is not None]
    finite = all(bool(torch.isfinite(gradient).all()) for gradient in present)
    squared_norm = sum(
        float(torch.sum(gradient.detach() ** 2).cpu().item())
        for gradient in present
    )
    return {
        "trainable_parameter_tensors": len(gradients),
        "gradient_parameter_tensors": len(present),
        "all_trainable_parameters_received_gradients": len(present) == len(gradients),
        "all_gradients_finite": finite,
        "gradient_l2_norm": float(np.sqrt(squared_norm)),
    }


def dataset_summary(
    path: Path,
    *,
    expected_observation_dimension: int,
    expected_action_dimension: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {
            name: np.asarray(archive[name])
            for name in (
                "observations",
                "commanded_actions",
                "actions",
                "residual_actions",
                "rewards",
                "next_observations",
                "dones",
                "episode_ids",
                "step_indices",
                "sampling_weights",
            )
        }

    observations = arrays["observations"]
    commanded = arrays["commanded_actions"]
    executed = arrays["actions"]
    residual = arrays["residual_actions"]
    expected_residual = np.where(executed >= 0.0, executed, 0.8 * executed)
    same_episode = arrays["episode_ids"][1:] == arrays["episode_ids"][:-1]
    residual_step_changes = np.abs(np.diff(residual[:, 0]))[same_episode]
    command_execution_difference = np.abs(commanded - executed)
    required = (
        observations,
        commanded,
        executed,
        residual,
        arrays["rewards"],
        arrays["next_observations"],
        arrays["sampling_weights"],
    )
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "transition_count": int(len(observations)),
        "observation_shape": list(observations.shape),
        "next_observation_shape": list(arrays["next_observations"].shape),
        "commanded_action_shape": list(commanded.shape),
        "executed_action_shape": list(executed.shape),
        "residual_action_shape": list(residual.shape),
        "observation_dimension_matches": observations.shape[1:] == (
            expected_observation_dimension,
        ),
        "action_dimension_matches": executed.shape[1:] == (
            expected_action_dimension,
        ),
        "all_required_values_finite": all(bool(np.isfinite(value).all()) for value in required),
        "normalized_actions_inside_contract": bool(
            np.all(commanded >= -1.0)
            and np.all(commanded <= 1.0)
            and np.all(executed >= -1.0)
            and np.all(executed <= 1.0)
        ),
        "maximum_executed_to_residual_mapping_error": float(
            np.max(np.abs(residual - expected_residual))
        ),
        "commanded_executed_difference_fraction": float(
            np.mean(command_execution_difference > 1e-6)
        ),
        "commanded_executed_mean_absolute_difference": float(
            np.mean(command_execution_difference)
        ),
        "commanded_executed_maximum_absolute_difference": float(
            np.max(command_execution_difference)
        ),
        "maximum_within_episode_residual_step_change": float(
            np.max(residual_step_changes)
        ),
        "sampling_weight_minimum": float(np.min(arrays["sampling_weights"])),
        "sampling_weight_maximum": float(np.max(arrays["sampling_weights"])),
        "complete_episode_transition_order": bool(
            np.all(
                np.logical_or(
                    ~same_episode,
                    np.diff(arrays["step_indices"]) == 1,
                )
            )
        ),
    }, arrays


def audit(config_path: Path, train_path: Path, validation_path: Path) -> dict[str, Any]:
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = V10EnvConfig.from_yaml(config_path)
    env = V10AssistEnv(config, seed=2026080401)
    train_cfg = SACTrainingConfig()

    train_summary, train_arrays = dataset_summary(
        train_path,
        expected_observation_dimension=env.observation_space.shape[0],
        expected_action_dimension=env.action_space.shape[0],
    )
    validation_summary, validation_arrays = dataset_summary(
        validation_path,
        expected_observation_dimension=env.observation_space.shape[0],
        expected_action_dimension=env.action_space.shape[0],
    )

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=train_cfg.learning_rate,
        buffer_size=1_000,
        learning_starts=100,
        batch_size=train_cfg.batch_size,
        tau=train_cfg.tau,
        gamma=train_cfg.gamma,
        train_freq=train_cfg.train_freq,
        gradient_steps=train_cfg.gradient_steps,
        ent_coef=train_cfg.ent_coef,
        target_entropy=train_cfg.target_entropy,
        policy_kwargs={"net_arch": list(train_cfg.net_arch)},
        seed=2026080401,
        device="cpu",
        verbose=0,
    )

    sample_indices = np.linspace(
        0,
        len(validation_arrays["observations"]) - 1,
        256,
        dtype=np.int64,
    )
    sample_observations = validation_arrays["observations"][sample_indices]
    sample_actions = validation_arrays["actions"][sample_indices]
    observation_tensor = torch.as_tensor(sample_observations, dtype=torch.float32)
    action_tensor = torch.as_tensor(sample_actions, dtype=torch.float32)

    deterministic_actions, _ = model.predict(
        sample_observations,
        deterministic=True,
    )
    with torch.no_grad():
        stochastic_actions, log_probability = model.actor.action_log_prob(
            observation_tensor
        )
        initial_q_values = model.critic(observation_tensor, action_tensor)

    model.actor.zero_grad(set_to_none=True)
    actor_actions, actor_log_probability = model.actor.action_log_prob(
        observation_tensor
    )
    actor_probe_loss = (
        actor_actions.square().mean()
        + 0.01 * actor_log_probability.square().mean()
    )
    actor_probe_loss.backward()
    actor_gradients = gradient_summary(model.actor)

    model.critic.zero_grad(set_to_none=True)
    critic_q_values = model.critic(observation_tensor, action_tensor)
    critic_probe_loss = sum(value.square().mean() for value in critic_q_values)
    critic_probe_loss.backward()
    critic_gradients = gradient_summary(model.critic)

    critic_target_equal = all(
        torch.equal(parameter, target_parameter)
        for parameter, target_parameter in zip(
            model.critic.parameters(),
            model.critic_target.parameters(),
            strict=True,
        )
    )
    optimized_parameter_ids = {
        id(parameter)
        for optimizer in (model.actor.optimizer, model.critic.optimizer)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    critic_target_excluded_from_optimizers = all(
        id(parameter) not in optimized_parameter_ids
        for parameter in model.critic_target.parameters()
    )

    with tempfile.TemporaryDirectory(prefix="v10_interface_audit_") as directory:
        model_path = Path(directory) / "untrained_sac"
        model.save(model_path)
        loaded = SAC.load(model_path, env=env, device="cpu")
        loaded_actions, _ = loaded.predict(
            sample_observations,
            deterministic=True,
        )
        with torch.no_grad():
            loaded_q_values = loaded.critic(observation_tensor, action_tensor)
        save_load_action_error = float(
            np.max(np.abs(deterministic_actions - loaded_actions))
        )
        save_load_q_error = float(
            max(
                torch.max(torch.abs(before - after)).cpu().item()
                for before, after in zip(
                    initial_q_values,
                    loaded_q_values,
                    strict=True,
                )
            )
        )

    contract = env.action_contract
    normalized_endpoints = np.asarray([-1.0, 0.0, 1.0])
    residual_endpoints = np.asarray(
        [contract.normalized_to_residual([value])[0] for value in normalized_endpoints]
    )
    round_trip = np.asarray(
        [contract.residual_to_normalized([value])[0] for value in residual_endpoints]
    )
    observation_fields = list(env.observation_contract.order)
    previous_action_visible = any(
        field in observation_fields
        for field in (
            "delta_k",
            "previous_delta_k",
            "applied_delta_k",
            "normalized_policy_action",
            "current_delta_k_norm",
        )
    )
    action_semantics_consistent = (
        train_summary["commanded_executed_difference_fraction"] == 0.0
        or previous_action_visible
    )

    actor_forward_pass = (
        deterministic_actions.shape == (len(sample_indices), 1)
        and bool(np.isfinite(deterministic_actions).all())
        and bool(np.all(deterministic_actions >= -1.0))
        and bool(np.all(deterministic_actions <= 1.0))
        and tuple(stochastic_actions.shape) == (len(sample_indices), 1)
        and bool(torch.isfinite(stochastic_actions).all())
        and bool(torch.isfinite(log_probability).all())
    )
    critic_forward_pass = (
        len(initial_q_values) == 2
        and all(tuple(value.shape) == (len(sample_indices), 1) for value in initial_q_values)
        and all(bool(torch.isfinite(value).all()) for value in initial_q_values)
        and not torch.equal(initial_q_values[0], initial_q_values[1])
    )

    gates = {
        "configuration_identity": (
            raw_config["version"] == "V10-R20260804-02"
            and raw_config["observation"]["contract_version"]
            == "0.7-compact-observable"
            and raw_config["action"]["contract_version"] == "0.4-range-calibrated"
        ),
        "replay_tensor_contract": all(
            (
                summary["observation_dimension_matches"],
                summary["action_dimension_matches"],
                summary["all_required_values_finite"],
                summary["normalized_actions_inside_contract"],
                summary["complete_episode_transition_order"],
                summary["maximum_executed_to_residual_mapping_error"] <= 1e-6,
            )
            for summary in (train_summary, validation_summary)
        ),
        "action_endpoint_mapping": bool(
            np.allclose(residual_endpoints, [-0.8, 0.0, 1.0], rtol=0.0, atol=1e-12)
            and np.allclose(round_trip, normalized_endpoints, rtol=0.0, atol=1e-12)
        ),
        "actor_forward_interface": actor_forward_pass,
        "actor_gradient_path": (
            actor_gradients["all_trainable_parameters_received_gradients"]
            and actor_gradients["all_gradients_finite"]
            and actor_gradients["gradient_l2_norm"] > 0.0
        ),
        "twin_critic_forward_interface": critic_forward_pass,
        "critic_gradient_path": (
            critic_gradients["all_trainable_parameters_received_gradients"]
            and critic_gradients["all_gradients_finite"]
            and critic_gradients["gradient_l2_norm"] > 0.0
        ),
        "critic_target_initialization": (
            critic_target_equal and critic_target_excluded_from_optimizers
        ),
        "save_load_parity": (
            save_load_action_error <= 1e-7 and save_load_q_error <= 1e-7
        ),
        "commanded_executed_action_semantics": action_semantics_consistent,
    }

    env.close()
    return {
        "project": "V10",
        "configuration_revision": raw_config["version"],
        "observation_contract": raw_config["observation"]["contract_version"],
        "observation_profile": raw_config["observation"]["profile"],
        "action_contract": raw_config["action"]["contract_version"],
        "action_profile": raw_config["action"]["profile"],
        "created_at": datetime.now().astimezone().isoformat(),
        "audit_scope": "untrained actor/critic structure and interface only",
        "optimizer_steps": 0,
        "online_environment_steps": 0,
        "retained_model_checkpoint": False,
        "probe_network_settings": {
            "source": "existing SACTrainingConfig defaults; not an approved training protocol",
            "net_arch": list(train_cfg.net_arch),
            "learning_rate": train_cfg.learning_rate,
            "batch_size": train_cfg.batch_size,
            "gamma": train_cfg.gamma,
            "tau": train_cfg.tau,
            "entropy_coefficient": train_cfg.ent_coef,
            "target_entropy": train_cfg.target_entropy,
        },
        "environment_interface": {
            "observation_shape": list(env.observation_space.shape),
            "action_shape": list(env.action_space.shape),
            "observation_fields": observation_fields,
            "previous_executed_action_visible": previous_action_visible,
            "action_rate_limit_per_second": contract.rate_limits_per_second["delta_k"],
            "maximum_residual_change_per_outer_step": (
                contract.rate_limits_per_second["delta_k"] * config.outer_dt
            ),
            "normalized_endpoints": normalized_endpoints.tolist(),
            "residual_endpoints": residual_endpoints.tolist(),
            "round_trip_normalized_endpoints": round_trip.tolist(),
        },
        "datasets": {
            "train": train_summary,
            "validation": validation_summary,
        },
        "actor": {
            "parameter_count": sum(parameter.numel() for parameter in model.actor.parameters()),
            "latent_and_output_linear_layers": linear_layers(model.actor),
            "deterministic_output_minimum": float(np.min(deterministic_actions)),
            "deterministic_output_maximum": float(np.max(deterministic_actions)),
            "stochastic_output_minimum": float(stochastic_actions.min().cpu().item()),
            "stochastic_output_maximum": float(stochastic_actions.max().cpu().item()),
            "probe_loss": float(actor_probe_loss.detach().cpu().item()),
            "gradients": actor_gradients,
        },
        "critic": {
            "parameter_count": sum(parameter.numel() for parameter in model.critic.parameters()),
            "q_network_count": len(model.critic.q_networks),
            "q_network_linear_layers": [
                linear_layers(network) for network in model.critic.q_networks
            ],
            "q1_q2_initial_mean_absolute_difference": float(
                torch.mean(torch.abs(initial_q_values[0] - initial_q_values[1])).cpu().item()
            ),
            "probe_loss": float(critic_probe_loss.detach().cpu().item()),
            "gradients": critic_gradients,
            "target_exact_copy_at_initialization": critic_target_equal,
            "target_parameters_require_grad": all(
                parameter.requires_grad
                for parameter in model.critic_target.parameters()
            ),
            "target_parameters_excluded_from_optimizers": (
                critic_target_excluded_from_optimizers
            ),
        },
        "serialization": {
            "maximum_deterministic_action_error": save_load_action_error,
            "maximum_critic_value_error": save_load_q_error,
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "structural_finding": {
            "present": not action_semantics_consistent,
            "summary": (
                "Replay transitions are produced by rate-limited executed actions, "
                "while the actor emits commanded actions and the policy observation "
                "does not expose the previous executed action required by the limiter."
                if not action_semantics_consistent
                else "No commanded/executed action-state mismatch detected."
            ),
            "training_authorized": False,
        },
        "source_hashes": {
            str(config_path.resolve()): sha256(config_path),
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "v10_default.yaml")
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
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_COMPACT_BEHAVIOR_PATIENT_ACTOR_CRITIC_INTERFACE_AUDIT.json"
        ),
    )
    args = parser.parse_args()
    report = audit(args.config, args.train, args.validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "all_gates_passed": report["all_gates_passed"], "gates": report["gates"]}, indent=2))
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
