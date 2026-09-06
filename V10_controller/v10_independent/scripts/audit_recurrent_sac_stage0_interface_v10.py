"""Run the zero-update recurrent SAC Stage 0 interface audit."""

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
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.observation_contract import ObservationContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.recurrent_sac import (
    EpisodeSequenceReplay,
    RecurrentGaussianActor,
    RecurrentTwinCritic,
    frozen_target_copy,
    gradient_summary,
    trainable_parameter_count,
)
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import (
    decision_repeat_steps,
    decisions_per_episode,
)


BURN_IN_STEPS = 4
UNROLL_STEPS = 8
AUDIT_SEED = 2026080501


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _synthetic_episode(
    *,
    observation_dim: int,
    action_dim: int,
    steps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    observations = rng.uniform(-0.8, 0.8, size=(steps + 1, observation_dim)).astype(np.float32)
    actions = rng.uniform(-0.9, 0.9, size=(steps, action_dim)).astype(np.float32)
    observations[0, -1] = 0.0
    observations[1:, -1] = actions[:, 0]
    components = -rng.uniform(0.0, 1.0, size=(steps, 3)).astype(np.float32)
    terminated = np.zeros(steps, dtype=bool)
    truncated = np.zeros(steps, dtype=bool)
    truncated[-1] = True
    return {
        "observations": observations,
        "commanded_actions": actions,
        "executed_actions": actions.copy(),
        "rewards": np.sum(components, axis=1, dtype=np.float32),
        "reward_components": components,
        "terminated": terminated,
        "truncated": truncated,
    }


def _maximum_state_dict_error(left: torch.nn.Module, right: torch.nn.Module) -> float:
    errors = [
        torch.max(torch.abs(left_value - right.state_dict()[name])).item()
        for name, left_value in left.state_dict().items()
    ]
    return float(max(errors, default=0.0))


def audit(config_path: Path) -> dict[str, Any]:
    torch.manual_seed(AUDIT_SEED)
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = V10EnvConfig.from_yaml(config_path)
    observation_contract = ObservationContract(config.observation_profile)
    action_contract = ActionContract(config.action_profile)
    observation_dim = observation_contract.dimension
    action_dim = action_contract.dimension
    episode_steps = decisions_per_episode(config)
    repeat_steps = decision_repeat_steps(config)
    macro_gamma = config.reward_discount_gamma**repeat_steps

    replay = EpisodeSequenceReplay(
        observation_dim,
        action_dim,
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=episode_steps,
        seed=AUDIT_SEED,
    )
    for index in range(3):
        replay.add_episode(
            session_id=f"stage0-session-{index}",
            scenario_group_id=f"stage0-group-{index}",
            **_synthetic_episode(
                observation_dim=observation_dim,
                action_dim=action_dim,
                steps=episode_steps,
                seed=AUDIT_SEED + index,
            ),
        )
    batch = replay.sample(batch_size=24)
    tensors = batch.tensors()

    actor = RecurrentGaussianActor(observation_dim, action_dim)
    critics = RecurrentTwinCritic(observation_dim, action_dim)
    target_critics = frozen_target_copy(critics)

    observations = tensors["observations"]
    previous_actions = tensors["previous_actions"]
    commanded_actions = tensors["commanded_actions"]
    state_observations = observations[:, :-1]
    state_previous_actions = previous_actions[:, :-1]

    deterministic_actions, _ = actor.deterministic(
        state_observations,
        state_previous_actions,
    )
    sampled_actions, log_probabilities, _ = actor.sample(
        state_observations,
        state_previous_actions,
    )
    q_first, q_second = critics(
        state_observations,
        state_previous_actions,
        commanded_actions,
    )

    actor.zero_grad(set_to_none=True)
    sampled_for_gradient, log_probability_for_gradient, _ = actor.sample(
        state_observations,
        state_previous_actions,
    )
    actor_probe_loss = (
        sampled_for_gradient.square().mean()
        + 0.01 * log_probability_for_gradient.square().mean()
    )
    actor_probe_loss.backward()
    actor_gradients = gradient_summary(actor)

    critics.zero_grad(set_to_none=True)
    q_gradient_first, q_gradient_second = critics(
        state_observations,
        state_previous_actions,
        commanded_actions,
    )
    critic_probe_loss = q_gradient_first.square().mean() + q_gradient_second.square().mean()
    critic_probe_loss.backward()
    critic_gradients = gradient_summary(critics)

    with torch.no_grad():
        full_encoded, _ = actor.encode(observations, previous_actions)
        _, burn_hidden = actor.encode(
            observations[:, :BURN_IN_STEPS],
            previous_actions[:, :BURN_IN_STEPS],
        )
        unroll_encoded, _ = actor.encode(
            observations[:, BURN_IN_STEPS:],
            previous_actions[:, BURN_IN_STEPS:],
            burn_hidden,
        )
        burn_in_error = float(
            torch.max(
                torch.abs(full_encoded[:, BURN_IN_STEPS:] - unroll_encoded)
            ).item()
        )

        hidden = None
        stepped_actions = []
        for index in range(observations.shape[1]):
            step_action, hidden = actor.step(
                observations[:, index],
                previous_actions[:, index],
                hidden,
            )
            stepped_actions.append(step_action)
        stepped_action_tensor = torch.stack(stepped_actions, dim=1)
        full_actions, _ = actor.deterministic(observations, previous_actions)
        deployment_parity_error = float(
            torch.max(torch.abs(stepped_action_tensor - full_actions)).item()
        )

    target_initial_error = _maximum_state_dict_error(critics, target_critics)
    target_frozen = all(not parameter.requires_grad for parameter in target_critics.parameters())

    with tempfile.TemporaryDirectory(prefix="v10_recurrent_stage0_") as directory:
        path = Path(directory) / "interface_state.pt"
        torch.save(
            {"actor": actor.state_dict(), "critics": critics.state_dict()},
            path,
        )
        loaded_actor = RecurrentGaussianActor(observation_dim, action_dim)
        loaded_critics = RecurrentTwinCritic(observation_dim, action_dim)
        state = torch.load(path, map_location="cpu", weights_only=True)
        loaded_actor.load_state_dict(state["actor"])
        loaded_critics.load_state_dict(state["critics"])
        with torch.no_grad():
            loaded_actions, _ = loaded_actor.deterministic(
                state_observations,
                state_previous_actions,
            )
            loaded_q_first, loaded_q_second = loaded_critics(
                state_observations,
                state_previous_actions,
                commanded_actions,
            )
        save_load_action_error = float(
            torch.max(torch.abs(deterministic_actions - loaded_actions)).item()
        )
        save_load_q_error = float(
            max(
                torch.max(torch.abs(q_first - loaded_q_first)).item(),
                torch.max(torch.abs(q_second - loaded_q_second)).item(),
            )
        )

    decision_continuity = bool(np.all(np.diff(batch.decision_indices, axis=1) == 1))
    sequence_inside_episode = bool(
        np.all(batch.decision_indices >= 0)
        and np.all(batch.decision_indices < episode_steps)
    )
    expected_loss_mask = np.zeros_like(batch.loss_mask)
    expected_loss_mask[:, BURN_IN_STEPS:] = True
    previous_action_alignment = bool(
        np.allclose(
            batch.previous_actions[:, 1:],
            batch.commanded_actions,
            rtol=0.0,
            atol=0.0,
        )
    )
    reward_decomposition_exact = bool(
        np.allclose(
            batch.rewards,
            np.sum(batch.reward_components, axis=-1),
            rtol=0.0,
            atol=1e-5,
        )
    )
    endpoint_residuals = np.asarray(
        [
            action_contract.normalized_to_residual([value])[0]
            for value in (-1.0, 0.0, 1.0)
        ]
    )

    actor_forward = (
        deterministic_actions.shape == (24, BURN_IN_STEPS + UNROLL_STEPS, action_dim)
        and sampled_actions.shape == deterministic_actions.shape
        and log_probabilities.shape == (24, BURN_IN_STEPS + UNROLL_STEPS, 1)
        and bool(torch.isfinite(deterministic_actions).all())
        and bool(torch.isfinite(sampled_actions).all())
        and bool(torch.isfinite(log_probabilities).all())
        and bool(torch.all(torch.abs(deterministic_actions) <= 1.0))
        and bool(torch.all(torch.abs(sampled_actions) <= 1.0))
    )
    critic_forward = (
        q_first.shape == (24, BURN_IN_STEPS + UNROLL_STEPS, 1)
        and q_second.shape == q_first.shape
        and bool(torch.isfinite(q_first).all())
        and bool(torch.isfinite(q_second).all())
        and not torch.equal(q_first, q_second)
    )
    gates = {
        "configuration_identity": (
            raw_config["version"] == CONFIGURATION_REVISION
            and raw_config["observation"]["contract_version"]
            == OBSERVATION_CONTRACT_VERSION
            and raw_config["action"]["contract_version"]
            == ACTION_CONTRACT_VERSION
        ),
        "active_interface_dimensions": observation_dim == 13 and action_dim == 1,
        "complete_session_clock": episode_steps == 50 and repeat_steps == 25,
        "macro_discount_once": bool(
            np.isclose(macro_gamma, 0.99**25, rtol=0.0, atol=1e-15)
        ),
        "sequence_replay_boundaries": (
            replay.episode_count == 3
            and decision_continuity
            and sequence_inside_episode
            and len(set(batch.session_ids)) <= replay.episode_count
        ),
        "burn_in_and_unroll_mask": bool(np.array_equal(batch.loss_mask, expected_loss_mask)),
        "previous_command_alignment": previous_action_alignment,
        "reward_component_alignment": reward_decomposition_exact,
        "time_limit_bootstrap_semantics": bool(
            np.all(batch.bootstrap_mask == (~batch.terminated).astype(np.float32))
        ),
        "actor_forward_interface": actor_forward,
        "actor_gradient_path": (
            actor_gradients["all_trainable_parameters_received_gradients"]
            and actor_gradients["all_gradients_finite"]
            and actor_gradients["gradient_l2_norm"] > 0.0
        ),
        "twin_critic_forward_interface": critic_forward,
        "critic_gradient_path": (
            critic_gradients["all_trainable_parameters_received_gradients"]
            and critic_gradients["all_gradients_finite"]
            and critic_gradients["gradient_l2_norm"] > 0.0
        ),
        "target_critic_initialization": target_initial_error == 0.0 and target_frozen,
        "burn_in_hidden_state_reconstruction": burn_in_error <= 1e-7,
        "deployment_step_sequence_parity": deployment_parity_error <= 1e-7,
        "action_endpoint_mapping": bool(
            np.allclose(endpoint_residuals, [-0.8, 0.0, 1.0], rtol=0.0, atol=1e-12)
        ),
        "temporary_save_load_parity": (
            save_load_action_error <= 1e-7 and save_load_q_error <= 1e-7
        ),
    }

    module_path = ROOT / "src" / "v10_candidates" / "recurrent_sac.py"
    script_path = Path(__file__).resolve()
    return {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "audit_scope": "untrained recurrent SAC Stage 0 interfaces only",
        "optimizer_steps": 0,
        "simulator_training_steps": 0,
        "environment_step_calls": 0,
        "retained_model_checkpoint": False,
        "active_interface": {
            "observation_dimension": observation_dim,
            "action_dimension": action_dim,
            "decision_interval_seconds": 0.5,
            "physical_steps_per_decision": repeat_steps,
            "decisions_per_episode": episode_steps,
            "micro_discount_gamma": config.reward_discount_gamma,
            "macro_discount_gamma": macro_gamma,
            "normalized_action_endpoints": [-1.0, 0.0, 1.0],
            "residual_action_endpoints": endpoint_residuals.tolist(),
        },
        "probe_only_network": {
            "training_protocol_selected": False,
            "recurrent_hidden_dimension": 32,
            "head_dimension": 32,
            "actor_trainable_parameters": trainable_parameter_count(actor),
            "twin_critic_trainable_parameters": trainable_parameter_count(critics),
            "target_trainable_parameters": trainable_parameter_count(target_critics),
            "actor_gradients": actor_gradients,
            "critic_gradients": critic_gradients,
            "q1_q2_mean_absolute_difference": float(
                torch.mean(torch.abs(q_first - q_second)).detach().cpu().item()
            ),
        },
        "sequence_replay": {
            "source": "deterministic synthetic interface records; not training data",
            "episode_count": replay.episode_count,
            "episode_steps": episode_steps,
            "burn_in_steps": BURN_IN_STEPS,
            "burn_in_seconds": 0.5 * BURN_IN_STEPS,
            "unroll_steps": UNROLL_STEPS,
            "unroll_seconds": 0.5 * UNROLL_STEPS,
            "batch_size": len(batch.session_ids),
            "observation_shape": list(batch.observations.shape),
            "previous_action_shape": list(batch.previous_actions.shape),
            "action_shape": list(batch.commanded_actions.shape),
            "reward_component_order": [
                "r_tracking",
                "r_robot_contribution",
                "r_action_smoothness",
            ],
            "loss_transition_count": int(np.sum(batch.loss_mask)),
            "burn_in_transition_count": int(np.sum(~batch.loss_mask)),
        },
        "numerical_parity": {
            "burn_in_reconstruction_max_error": burn_in_error,
            "deployment_step_max_action_error": deployment_parity_error,
            "target_initial_max_parameter_error": target_initial_error,
            "save_load_max_action_error": save_load_action_error,
            "save_load_max_q_error": save_load_q_error,
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "training_authorized": False,
        "source_hashes": {
            str(config_path.resolve()): sha256(config_path),
            str(module_path.resolve()): sha256(module_path),
            str(script_path): sha256(script_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_RECURRENT_SAC_STAGE0_INTERFACE_AUDIT.json",
    )
    args = parser.parse_args()
    report = audit(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
