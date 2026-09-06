"""Read-only mechanism audit for the continuing-segment recurrent SAC model."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.observation_contract import ObservationContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
MODEL = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.model.pt"
REPLAY = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.replay.npz"
RESUME = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.resume.pt"
SOURCE_REPORT = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.json"
REPORT = ROOT / "reports" / "E1_DK120_CONTINUING_SEGMENT_ACTOR_CRITIC_MECHANISM_AUDIT.json"

RESIDUAL_GRID = np.asarray(
    [-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.0, 1.20],
    dtype=np.float64,
)
DENSE_NORMALIZED_GRID = np.linspace(-1.0, 1.0, 101, dtype=np.float32)
CHECKPOINT_DECISIONS = (10, 30, 50, 70, 90)
REWARD_NAMES = (
    "tracking",
    "robot_contribution",
    "action_smoothness",
)
ERROR_BANDS = (
    ("below_10mm", 0.0, 0.010),
    ("10_to_20mm", 0.010, 0.020),
    ("20_to_30mm", 0.020, 0.030),
    ("at_least_30mm", 0.030, np.inf),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_state_sha256(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for section in ("actor", "critics", "target_critics"):
        for name, value in sorted(state[section].items()):
            digest.update(section.encode("ascii"))
            digest.update(name.encode("utf-8"))
            digest.update(value.detach().cpu().numpy().tobytes())
    digest.update(state["log_alpha"].detach().cpu().numpy().tobytes())
    digest.update(str(int(state["update_count"])).encode("ascii"))
    return digest.hexdigest()


def _residuals(contract: ActionContract, normalized: np.ndarray) -> np.ndarray:
    flat = np.asarray(normalized, dtype=np.float64).reshape(-1)
    return np.asarray(
        [contract.normalized_to_residual([value])[0] for value in flat],
        dtype=np.float64,
    ).reshape(np.asarray(normalized).shape)


def _nearest_action_indices(residuals: np.ndarray) -> np.ndarray:
    return np.argmin(
        np.abs(np.asarray(residuals)[..., None] - RESIDUAL_GRID),
        axis=-1,
    )


def _error_band_indices(errors: np.ndarray) -> np.ndarray:
    result = np.empty(np.asarray(errors).shape, dtype=np.int64)
    for index, (_, lower, upper) in enumerate(ERROR_BANDS):
        selected = (errors >= lower) & (errors < upper)
        result[selected] = index
    return result


def _distribution(values: np.ndarray) -> dict[str, int]:
    return {
        f"{residual:+.2f}": int(np.sum(values == index))
        for index, residual in enumerate(RESIDUAL_GRID)
    }


def _reward_summary(
    mask: np.ndarray,
    *,
    rewards: np.ndarray,
    components: np.ndarray,
    errors: np.ndarray,
    residuals: np.ndarray,
) -> dict[str, Any]:
    count = int(np.sum(mask))
    if count == 0:
        return {"count": 0}
    selected_components = components[mask]
    return {
        "count": count,
        "mean_total_reward": float(np.mean(rewards[mask])),
        "mean_reward_components": {
            name: float(np.mean(selected_components[:, index]))
            for index, name in enumerate(REWARD_NAMES)
        },
        "mean_tracking_error_mm": float(1_000.0 * np.mean(errors[mask])),
        "time_above_20mm_fraction": float(np.mean(errors[mask] > 0.020)),
        "mean_residual": float(np.mean(residuals[mask])),
        "residual_boundary_fraction": float(
            np.mean((residuals[mask] <= -0.78) | (residuals[mask] >= 1.18))
        ),
    }


def _coverage_audit(
    arrays: dict[str, np.ndarray], contract: ActionContract
) -> dict[str, Any]:
    normalized = arrays["commanded_actions"][..., 0].astype(np.float64)
    residuals = _residuals(contract, normalized)
    nearest = _nearest_action_indices(residuals)
    errors = arrays["tracking_errors_m"].astype(np.float64)
    error_bands = _error_band_indices(errors)
    rewards = arrays["rewards"].astype(np.float64)
    components = arrays["reward_components"].astype(np.float64)
    collection = arrays["collection_policies"].astype(str)
    scenarios = arrays["scenario_ids"].astype(np.int64)
    decision_indices = np.broadcast_to(
        np.arange(normalized.shape[1], dtype=np.int64), normalized.shape
    )
    episode_phase = np.broadcast_to(
        np.where(collection == "balanced_2s_action_blocks", "coverage", "sac")[:, None],
        normalized.shape,
    )
    chunks = np.where(decision_indices < 50, "first_25s", "second_25s")
    scenario_matrix = np.broadcast_to(scenarios[:, None], normalized.shape)

    phase_rows: dict[str, Any] = {}
    for phase in ("coverage", "sac"):
        phase_mask = episode_phase == phase
        phase_rows[phase] = {
            "action_bin_counts": _distribution(nearest[phase_mask]),
            "reward_summary": _reward_summary(
                phase_mask,
                rewards=rewards,
                components=components,
                errors=errors,
                residuals=residuals,
            ),
        }

    chunk_rows: dict[str, Any] = {}
    for chunk in ("first_25s", "second_25s"):
        chunk_mask = chunks == chunk
        chunk_rows[chunk] = {
            "action_bin_counts": _distribution(nearest[chunk_mask]),
            "reward_summary": _reward_summary(
                chunk_mask,
                rewards=rewards,
                components=components,
                errors=errors,
                residuals=residuals,
            ),
        }

    action_rows: dict[str, Any] = {}
    for index, action in enumerate(RESIDUAL_GRID):
        action_mask = nearest == index
        action_rows[f"{action:+.2f}"] = _reward_summary(
            action_mask,
            rewards=rewards,
            components=components,
            errors=errors,
            residuals=residuals,
        )

    error_rows: dict[str, Any] = {}
    for index, (name, _, _) in enumerate(ERROR_BANDS):
        band_mask = error_bands == index
        error_rows[name] = {
            "count": int(np.sum(band_mask)),
            "action_bin_counts": _distribution(nearest[band_mask]),
            "reward_summary": _reward_summary(
                band_mask,
                rewards=rewards,
                components=components,
                errors=errors,
                residuals=residuals,
            ),
        }

    cell_bin_counts: list[int] = []
    cell_minimum_counts: list[int] = []
    cell_rows: list[dict[str, Any]] = []
    for phase in ("coverage", "sac"):
        for chunk in ("first_25s", "second_25s"):
            for scenario in sorted(np.unique(scenarios)):
                for band_index, (band_name, _, _) in enumerate(ERROR_BANDS):
                    mask = (
                        (episode_phase == phase)
                        & (chunks == chunk)
                        & (scenario_matrix == scenario)
                        & (error_bands == band_index)
                    )
                    counts = np.asarray(
                        [np.sum(nearest[mask] == index) for index in range(len(RESIDUAL_GRID))],
                        dtype=np.int64,
                    )
                    if not np.any(counts):
                        continue
                    occupied = int(np.sum(counts > 0))
                    minimum = int(np.min(counts[counts > 0]))
                    cell_bin_counts.append(occupied)
                    cell_minimum_counts.append(minimum)
                    cell_rows.append(
                        {
                            "phase": phase,
                            "chunk": chunk,
                            "scenario_id": int(scenario),
                            "error_band": band_name,
                            "count": int(np.sum(counts)),
                            "occupied_action_bins": occupied,
                            "action_bin_counts": {
                                f"{action:+.2f}": int(counts[index])
                                for index, action in enumerate(RESIDUAL_GRID)
                            },
                        }
                    )

    observed_previous = arrays["observations"][:, 1:, -1].astype(np.float64)
    executed = arrays["executed_actions"][..., 0].astype(np.float64)
    return {
        "transition_count": int(normalized.size),
        "phase": phase_rows,
        "chunk": chunk_rows,
        "error_band": error_rows,
        "action_bin": action_rows,
        "conditional_cell_coverage": {
            "nonempty_cell_count": len(cell_rows),
            "mean_occupied_action_bins": float(np.mean(cell_bin_counts)),
            "all_eight_bins_fraction": float(
                np.mean(np.asarray(cell_bin_counts) == len(RESIDUAL_GRID))
            ),
            "cells_with_one_action_bin_fraction": float(
                np.mean(np.asarray(cell_bin_counts) == 1)
            ),
            "median_minimum_nonzero_bin_count": float(np.median(cell_minimum_counts)),
            "cells": cell_rows,
        },
        "sequence_integrity": {
            "all_finite": bool(
                all(np.all(np.isfinite(arrays[name])) for name in (
                    "observations",
                    "commanded_actions",
                    "executed_actions",
                    "rewards",
                    "reward_components",
                    "tracking_errors_m",
                ))
            ),
            "maximum_reward_component_sum_error": float(
                np.max(np.abs(rewards - np.sum(components, axis=-1)))
            ),
            "maximum_commanded_executed_action_difference": float(
                np.max(np.abs(normalized - executed))
            ),
            "maximum_observation_executed_previous_action_difference": float(
                np.max(np.abs(observed_previous - executed))
            ),
            "intermediate_termination_count": int(np.sum(arrays["terminated"][:, :-1])),
            "intermediate_truncation_count": int(np.sum(arrays["truncated"][:, :-1])),
            "final_truncation_count": int(np.sum(arrays["truncated"][:, -1])),
        },
    }


def _load_learner(
    config: V10EnvConfig, observation_dim: int, action_dim: int
) -> tuple[Stage1SACLearner, dict[str, Any]]:
    payload = torch.load(MODEL, map_location="cpu", weights_only=False)
    state = payload["learner"]
    learner = Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=2026080731,
        macro_gamma=config.reward_discount_gamma_per_decision,
        critic_head_activation=state["critic_head_activation"],
        critic_value_mean=state["critic_value_mean"],
        critic_value_scale=state["critic_value_scale"],
    )
    learner.actor.load_state_dict(state["actor"])
    learner.critics.load_state_dict(state["critics"])
    learner.target_critics.load_state_dict(state["target_critics"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    return learner, state


def _critic_curves(
    learner: Stage1SACLearner,
    observations: np.ndarray,
    previous_actions: np.ndarray,
    normalized_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    observation_tensor = torch.as_tensor(observations).unsqueeze(0)
    previous_tensor = torch.as_tensor(previous_actions).unsqueeze(0)
    actions = torch.as_tensor(normalized_grid).reshape(1, -1, 1)
    first_encoded, _ = learner.critics.first.encode(observation_tensor, previous_tensor)
    second_encoded, _ = learner.critics.second.encode(observation_tensor, previous_tensor)
    first_final = first_encoded[:, -1:].expand(-1, len(normalized_grid), -1)
    second_final = second_encoded[:, -1:].expand(-1, len(normalized_grid), -1)
    with torch.no_grad():
        first = learner._critic_to_actual(
            learner.critics.first.values_from_encoded(first_final, actions)
        ).reshape(-1)
        second = learner._critic_to_actual(
            learner.critics.second.values_from_encoded(second_final, actions)
        ).reshape(-1)
        minimum = torch.minimum(first, second)
    return (
        first.numpy().astype(np.float64),
        second.numpy().astype(np.float64),
        minimum.numpy().astype(np.float64),
        first_encoded[:, -1:].detach(),
        second_encoded[:, -1:].detach(),
    )


def _action_gradients(
    learner: Stage1SACLearner,
    actor_mean: torch.Tensor,
    actor_log_std: torch.Tensor,
    actor_action: float,
    first_encoded: torch.Tensor,
    second_encoded: torch.Tensor,
    epsilon_samples: torch.Tensor,
) -> dict[str, float]:
    action_leaf = torch.tensor([[[actor_action]]], dtype=torch.float32, requires_grad=True)
    first = learner._critic_to_actual(
        learner.critics.first.values_from_encoded(first_encoded, action_leaf)
    )
    second = learner._critic_to_actual(
        learner.critics.second.values_from_encoded(second_encoded, action_leaf)
    )
    minimum = torch.minimum(first, second)
    q_gradient = torch.autograd.grad(minimum.sum(), action_leaf)[0]

    mean_leaf = actor_mean.detach().clone().requires_grad_(True)
    log_std = actor_log_std.detach()
    sample_count = len(epsilon_samples)
    pre_tanh = mean_leaf.expand(sample_count, -1, -1) + log_std.exp().expand(
        sample_count, -1, -1
    ) * epsilon_samples.reshape(sample_count, 1, 1)
    sampled_actions = torch.tanh(pre_tanh)
    distribution = torch.distributions.Normal(
        mean_leaf.expand_as(pre_tanh), log_std.exp().expand_as(pre_tanh)
    )
    log_probability = (
        distribution.log_prob(pre_tanh)
        - torch.log(1.0 - sampled_actions.square() + 1e-6)
    ).sum(dim=-1, keepdim=True)
    first_samples = learner._critic_to_actual(
        learner.critics.first.values_from_encoded(
            first_encoded.expand(sample_count, -1, -1), sampled_actions
        )
    )
    second_samples = learner._critic_to_actual(
        learner.critics.second.values_from_encoded(
            second_encoded.expand(sample_count, -1, -1), sampled_actions
        )
    )
    actor_loss = torch.mean(
        learner.alpha.detach() * log_probability
        - torch.minimum(first_samples, second_samples)
    )
    mean_gradient = torch.autograd.grad(actor_loss, mean_leaf)[0]
    return {
        "critic_q_gradient_at_actor_action": float(q_gradient.item()),
        "actor_objective_gradient_wrt_mean": float(mean_gradient.item()),
        "actor_descent_direction_wrt_mean": float(-mean_gradient.item()),
        "estimated_actor_objective": float(actor_loss.detach().item()),
    }


def _mechanism_audit(
    arrays: dict[str, np.ndarray],
    learner: Stage1SACLearner,
    contract: ActionContract,
) -> dict[str, Any]:
    dense_residuals = _residuals(contract, DENSE_NORMALIZED_GRID)
    rng = np.random.default_rng(2026080741)
    epsilon_samples = torch.as_tensor(
        rng.standard_normal(64).astype(np.float32)
    )
    rows: list[dict[str, Any]] = []
    for episode in range(arrays["observations"].shape[0]):
        commanded = arrays["commanded_actions"][episode].astype(np.float32)
        previous = np.concatenate(
            (
                np.zeros((1, commanded.shape[1]), dtype=np.float32),
                commanded,
            ),
            axis=0,
        )
        phase = (
            "coverage"
            if str(arrays["collection_policies"][episode])
            == "balanced_2s_action_blocks"
            else "sac"
        )
        for decision in CHECKPOINT_DECISIONS:
            observations = arrays["observations"][episode, : decision + 1].astype(
                np.float32
            )
            previous_actions = previous[: decision + 1]
            observation_tensor = torch.as_tensor(observations).unsqueeze(0)
            previous_tensor = torch.as_tensor(previous_actions).unsqueeze(0)
            with torch.no_grad():
                mean, log_std, _ = learner.actor.distribution_parameters(
                    observation_tensor, previous_tensor
                )
                final_mean = mean[:, -1:]
                final_log_std = log_std[:, -1:]
                actor_action = float(torch.tanh(final_mean).item())
            first, second, minimum, first_encoded, second_encoded = _critic_curves(
                learner,
                observations,
                previous_actions,
                DENSE_NORMALIZED_GRID,
            )
            best_index = int(np.argmax(minimum))
            actor_first, actor_second, actor_minimum, _, _ = _critic_curves(
                learner,
                observations,
                previous_actions,
                np.asarray([actor_action], dtype=np.float32),
            )
            gradients = _action_gradients(
                learner,
                final_mean,
                final_log_std,
                actor_action,
                first_encoded,
                second_encoded,
                epsilon_samples,
            )
            best_normalized = float(DENSE_NORMALIZED_GRID[best_index])
            direction_to_best = float(np.sign(best_normalized - actor_action))
            rows.append(
                {
                    "episode_index": int(episode),
                    "scenario_id": int(arrays["scenario_ids"][episode]),
                    "collection_phase": phase,
                    "decision_index": int(decision),
                    "chunk": "first_25s" if decision < 50 else "second_25s",
                    "tracking_error_mm": float(
                        1_000.0 * arrays["tracking_errors_m"][episode, decision - 1]
                    ),
                    "gaze_normalized": float(observations[-1, 0]),
                    "recorded_previous_residual": float(
                        _residuals(contract, previous_actions[-1:, 0])[0]
                    ),
                    "actor_mean_pre_tanh": float(final_mean.item()),
                    "actor_log_std": float(final_log_std.item()),
                    "actor_normalized_action": actor_action,
                    "actor_residual": float(
                        contract.normalized_to_residual([actor_action])[0]
                    ),
                    "critic_best_normalized_action": best_normalized,
                    "critic_best_residual": float(dense_residuals[best_index]),
                    "direction_from_actor_to_critic_best": direction_to_best,
                    "critic_min_q_at_actor": float(actor_minimum[0]),
                    "critic_q_advantage_over_actor": float(
                        minimum[best_index] - actor_minimum[0]
                    ),
                    "critic_min_q_range": float(np.ptp(minimum)),
                    "critic_q1_q2_mean_absolute_gap": float(
                        np.mean(np.abs(first - second))
                    ),
                    "critic_q1_values": first.tolist(),
                    "critic_q2_values": second.tolist(),
                    "critic_min_values": minimum.tolist(),
                    **gradients,
                    "critic_gradient_points_toward_grid_best": bool(
                        direction_to_best == 0.0
                        or np.sign(gradients["critic_q_gradient_at_actor_action"])
                        == direction_to_best
                    ),
                    "actor_descent_points_toward_grid_best": bool(
                        direction_to_best == 0.0
                        or np.sign(gradients["actor_descent_direction_wrt_mean"])
                        == direction_to_best
                    ),
                }
            )

    actor = np.asarray([row["actor_residual"] for row in rows])
    critic = np.asarray([row["critic_best_residual"] for row in rows])
    return {
        "history_count": len(rows),
        "checkpoint_decisions": list(CHECKPOINT_DECISIONS),
        "dense_normalized_action_grid": DENSE_NORMALIZED_GRID.tolist(),
        "dense_residual_action_grid": dense_residuals.tolist(),
        "summary": {
            "alpha": float(learner.alpha.detach().item()),
            "mean_actor_residual": float(np.mean(actor)),
            "std_actor_residual": float(np.std(actor)),
            "actor_positive_one_or_higher_fraction": float(np.mean(actor >= 1.0)),
            "mean_critic_best_residual": float(np.mean(critic)),
            "critic_best_lower_than_actor_fraction": float(np.mean(critic < actor)),
            "actor_critic_same_0p05_normalized_action_fraction": float(
                np.mean(
                    np.abs(
                        np.asarray([row["actor_normalized_action"] for row in rows])
                        - np.asarray(
                            [row["critic_best_normalized_action"] for row in rows]
                        )
                    )
                    <= 0.05
                )
            ),
            "critic_gradient_points_toward_grid_best_fraction": float(
                np.mean([row["critic_gradient_points_toward_grid_best"] for row in rows])
            ),
            "actor_descent_points_toward_grid_best_fraction": float(
                np.mean([row["actor_descent_points_toward_grid_best"] for row in rows])
            ),
            "mean_critic_q_advantage_over_actor": float(
                np.mean([row["critic_q_advantage_over_actor"] for row in rows])
            ),
            "mean_critic_min_q_range": float(
                np.mean([row["critic_min_q_range"] for row in rows])
            ),
            "mean_critic_q1_q2_absolute_gap": float(
                np.mean([row["critic_q1_q2_mean_absolute_gap"] for row in rows])
            ),
            "mean_actor_log_std": float(
                np.mean([row["actor_log_std"] for row in rows])
            ),
        },
        "rows": rows,
    }


def _window_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        name: float(np.mean([float(row[name]) for row in rows]))
        for name in (
            "critic_loss",
            "actor_loss",
            "alpha_loss",
            "alpha",
            "q_target_mean",
            "log_probability_mean",
        )
    }


def _training_trace(resume: dict[str, Any]) -> dict[str, Any]:
    updates = list(resume["updates"])
    return {
        "completed_episode_count": int(resume["completed_episode_count"]),
        "joint_update_count": len(updates),
        "all_updates_finite": bool(all(bool(row["all_finite"]) for row in updates)),
        "first_100_mean": _window_summary(updates[:100]),
        "middle_100_mean": _window_summary(updates[550:650]),
        "last_100_mean": _window_summary(updates[-100:]),
        "final_update": updates[-1],
    }


def run() -> dict[str, Any]:
    required = (CONFIG, MODEL, REPLAY, RESUME, SOURCE_REPORT)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if REPORT.exists():
        raise FileExistsError("mechanism audit report already exists")

    config = V10EnvConfig.from_yaml(CONFIG)
    contract = ActionContract(config.action_profile)
    with np.load(REPLAY, allow_pickle=False) as stored:
        arrays = {name: stored[name].copy() for name in stored.files}
    resume = torch.load(RESUME, map_location="cpu", weights_only=False)
    learner, source_state = _load_learner(
        config,
        int(arrays["observations"].shape[-1]),
        int(arrays["commanded_actions"].shape[-1]),
    )
    before_hash = _tensor_state_sha256(learner.state_dict())
    coverage = _coverage_audit(arrays, contract)
    mechanism = _mechanism_audit(arrays, learner, contract)
    trace = _training_trace(resume)
    after_hash = _tensor_state_sha256(learner.state_dict())

    gates = {
        "patient_specific_histories_recorded": bool(mechanism["history_count"] == 160),
        "patient_specific_actor_critic_curves_complete": bool(
            all(
                len(row["critic_min_values"]) == len(DENSE_NORMALIZED_GRID)
                for row in mechanism["rows"]
            )
        ),
        "patient_specific_no_parameter_updates": bool(
            before_hash == after_hash
            and learner.update_count == int(source_state["update_count"])
        ),
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "observation_order": list(
            ObservationContract.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K_ORDER
        ),
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "read-only continuing-segment replay and Actor-Critic mechanism audit",
        "network_updates": 0,
        "coverage_and_reward": coverage,
        "actor_critic_mechanism": mechanism,
        "training_trace": trace,
        "integrity_gates": gates,
        "source_state_sha256_before": before_hash,
        "source_state_sha256_after": after_hash,
        "source_hashes": {str(path): _sha256(path) for path in required},
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "network_updates": 0,
                "conditional_coverage": coverage["conditional_cell_coverage"],
                "actor_critic_summary": mechanism["summary"],
                "training_trace": trace,
                "integrity_gates": gates,
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    run()
