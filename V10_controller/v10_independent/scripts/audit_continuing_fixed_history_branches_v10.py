"""Small read-only current-model action-branch audit.

Four fixed validation histories are evaluated. At each history the next action
is replaced by each registered residual candidate for one decision, after which
the same frozen deterministic policy continues to the stream endpoint.
"""

from __future__ import annotations

import copy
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
sys.path.insert(0, str(ROOT / "scripts"))

import audit_frozen_policy_one_step_closed_loop_v10 as branch_audit  # noqa: E402
import train_single_low_ability_continuing_segment_sac_v10 as current_run  # noqa: E402
import train_single_low_ability_finite_episode_sac_v10 as finite  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
MODEL = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.model.pt"
REPLAY = ROOT / "reports" / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.replay.npz"
REPORT = ROOT / "reports" / "E1_DK120_CONTINUING_FIXED_HISTORY_BRANCH_AUDIT.json"
CHECKPOINTS = (30, 70)
RESIDUAL_GRID = branch_audit.RESIDUAL_GRID.copy()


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


def _load_learner(config: V10EnvConfig, observation_dim: int, action_dim: int):
    payload = torch.load(MODEL, map_location="cpu", weights_only=False)
    state = payload["learner"]
    learner = Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=current_run.TRAIN_SEED,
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
    learner.actor.eval()
    learner.critics.eval()
    learner.target_critics.eval()
    return learner, payload


def _replay_support(
    observations: np.ndarray,
    previous_actions: np.ndarray,
    replay: dict[str, np.ndarray],
    decision_index: int,
    action_contract: Any,
    *,
    k: int = 8,
) -> dict[str, Any]:
    replay_observations = replay["observations"][:, : decision_index + 1]
    replay_previous = np.concatenate(
        (
            np.zeros((replay["commanded_actions"].shape[0], 1, 1), dtype=np.float32),
            replay["commanded_actions"],
        ),
        axis=1,
    )[:, : decision_index + 1]
    target = np.concatenate((observations, previous_actions), axis=-1)
    candidates = np.concatenate((replay_observations, replay_previous), axis=-1)
    distances = np.sqrt(np.mean((candidates - target[None, ...]) ** 2, axis=(1, 2)))
    nearest = np.argsort(distances)[:k]
    residuals = np.asarray(
        [
            action_contract.normalized_to_residual(action)[0]
            for action in replay["commanded_actions"][nearest, decision_index]
        ],
        dtype=np.float64,
    )
    nearest_bins = np.argmin(np.abs(residuals[:, None] - RESIDUAL_GRID), axis=1)
    return {
        "k": int(k),
        "distance_definition": "RMS over ordered observations and previous actions through this checkpoint",
        "nearest_episode_indices": [int(index) for index in nearest],
        "nearest_distances": [float(distances[index]) for index in nearest],
        "nearest_action_residuals": [float(value) for value in residuals],
        "nearest_action_bin_counts": {
            f"{RESIDUAL_GRID[index]:+.2f}": int(np.sum(nearest_bins == index))
            for index in range(len(RESIDUAL_GRID))
        },
    }


def _curve_metrics(predicted: np.ndarray, measured: np.ndarray) -> dict[str, Any]:
    predicted_centered = predicted - np.mean(predicted)
    measured_centered = measured - np.mean(measured)
    correlation = None
    if np.std(predicted) > 0.0 and np.std(measured) > 0.0:
        correlation = float(np.corrcoef(predicted, measured)[0, 1])
    return {
        "true_return_span": float(np.ptp(measured)),
        "critic_predicted_span": float(np.ptp(predicted)),
        "centered_curve_rmse": float(
            np.sqrt(np.mean((predicted_centered - measured_centered) ** 2))
        ),
        "action_curve_correlation": correlation,
        "true_best_residual": float(RESIDUAL_GRID[int(np.argmax(measured))]),
        "critic_best_residual": float(RESIDUAL_GRID[int(np.argmax(predicted))]),
        "critic_selects_true_best": bool(np.argmax(predicted) == np.argmax(measured)),
    }


def run() -> dict[str, Any]:
    required = (CONFIG, MODEL, REPLAY)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if REPORT.exists():
        raise FileExistsError("fixed-history branch audit already exists")

    config = V10EnvConfig.from_yaml(CONFIG)
    validation_scenarios = finite.prior._validation_scenarios()
    with np.load(REPLAY, allow_pickle=False) as stored:
        replay = {name: stored[name].copy() for name in stored.files}
    session = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=current_run.VALIDATION_SEED,
        scenarios=validation_scenarios,
        allowed_gaze_trials=current_run.VALIDATION_GAZE_SOURCES,
    )
    # Match the saved continuing-segment run: only the bookkeeping boundary is masked.
    session.env = current_run.MaskArtificialTimeLimit(
        session.env,
        total_outer_steps=current_run.STREAM_DECISIONS
        * config.max_steps
        // current_run.CHUNK_DECISIONS,
    )
    learner, payload = _load_learner(
        config,
        int(session.observation_space.shape[0]),
        int(session.action_space.shape[0]),
    )
    before_hash = _tensor_state_sha256(payload["learner"])
    grid = np.stack(
        [
            session.action_contract.residual_to_normalized([residual]).astype(np.float32)
            for residual in RESIDUAL_GRID
        ]
    )
    rows: list[dict[str, Any]] = []
    episodes_seen = 0
    try:
        for episode_index in range(len(validation_scenarios)):
            observation, reset_info = session.reset(
                seed=current_run.VALIDATION_SEED if episode_index == 0 else None
            )
            observations = [np.asarray(observation, dtype=np.float32)]
            previous_actions = [np.zeros(learner.action_dim, dtype=np.float32)]
            previous_action = np.zeros(learner.action_dim, dtype=np.float32)
            hidden = None
            for decision in range(current_run.STREAM_DECISIONS):
                history_observations = np.stack(observations)
                history_previous = np.stack(previous_actions)
                action, next_hidden = learner.deterministic_action(
                    observation, previous_action, hidden
                )
                if decision in CHECKPOINTS:
                    critic_values = learner.critic_action_values(
                        history_observations, history_previous, grid
                    )
                    branches = [
                        branch_audit._run_branch(
                            learner,
                            session,
                            next_hidden,
                            candidate,
                            remaining_decisions=current_run.STREAM_DECISIONS - decision,
                            config=config,
                        )
                        for candidate in grid
                    ]
                    measured = np.asarray(
                        [branch["discounted_return"] for branch in branches],
                        dtype=np.float64,
                    )
                    actor_branch = branch_audit._run_branch(
                        learner,
                        session,
                        next_hidden,
                        action,
                        remaining_decisions=current_run.STREAM_DECISIONS - decision,
                        config=config,
                    )
                    rows.append(
                        {
                            "episode_index": int(episode_index),
                            "scenario_id": int(validation_scenarios[episode_index].scenario_id),
                            "decision_index": int(decision),
                            "time_seconds": float(0.5 * decision),
                            "tracking_error_m": float(
                                reset_info["raw_observation"]["e_current_m"]
                                if decision == 0
                                else info["raw_observation"]["e_current_m"]
                            ),
                            "actor_residual": float(
                                session.action_contract.normalized_to_residual(action)[0]
                            ),
                            "critic_values": critic_values.tolist(),
                            "measured_returns": measured.tolist(),
                            "actor_branch_return": float(actor_branch["discounted_return"]),
                            "actor_branch_regret": float(
                                np.max(measured) - actor_branch["discounted_return"]
                            ),
                            "curve_metrics": _curve_metrics(critic_values, measured),
                            "replay_support": {
                                "nearest_8": _replay_support(
                                    history_observations,
                                    history_previous,
                                    replay,
                                    decision,
                                    session.action_contract,
                                    k=8,
                                ),
                                "nearest_16": _replay_support(
                                    history_observations,
                                    history_previous,
                                    replay,
                                    decision,
                                    session.action_contract,
                                    k=16,
                                ),
                                "nearest_32": _replay_support(
                                    history_observations,
                                    history_previous,
                                    replay,
                                    decision,
                                    session.action_contract,
                                    k=32,
                                ),
                            },
                            "branches_complete": bool(all(branch["complete"] for branch in branches)),
                            "branches_finite": bool(all(branch["all_finite"] for branch in branches)),
                            "actor_branch_complete": bool(actor_branch["complete"]),
                            "actor_branch_finite": bool(actor_branch["all_finite"]),
                            "robot_force_limit_count": int(
                                sum(branch["robot_force_limit_count"] for branch in branches)
                                + actor_branch["robot_force_limit_count"]
                            ),
                        }
                    )
                next_observation, _, terminated, truncated, info = session.step(action)
                observations.append(np.asarray(next_observation, dtype=np.float32))
                previous_actions.append(action.copy())
                previous_action = action.copy()
                observation = next_observation
                hidden = next_hidden
                if terminated or truncated:
                    break
            episodes_seen += 1
    finally:
        session.close()

    after_hash = _tensor_state_sha256(learner.state_dict())
    gates = {
        "exactly_four_histories": len(rows) == 4,
        "exactly_eight_branches_per_history": all(
            len(row["measured_returns"]) == len(RESIDUAL_GRID) for row in rows
        ),
        "all_branches_complete_and_finite": all(
            row["branches_complete"]
            and row["branches_finite"]
            and row["actor_branch_complete"]
            and row["actor_branch_finite"]
            for row in rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in rows
        ),
        "zero_network_updates": before_hash == after_hash
        and learner.update_count == int(payload["learner"]["update_count"]),
    }
    report = {
        "project": "V10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "read-only four-history continuing-segment action branch audit",
        "checkpoint_decisions": list(CHECKPOINTS),
        "history_count": len(rows),
        "branch_count": len(rows) * len(RESIDUAL_GRID),
        "environment_steps": int(episodes_seen * current_run.STREAM_DECISIONS),
        "network_updates": 0,
        "integrity_gates": gates,
        "rows": rows,
        "source_hashes": {str(path): _sha256(path) for path in required},
        "source_model_hash_before": before_hash,
        "source_model_hash_after": after_hash,
        "interpretation": {
            "branch_uses_current_model": True,
            "measured_curve_horizon": "finite tail ending at the original 50 s stream boundary",
            "critic_objective_horizon": "continuing bootstrapped value",
            "horizons_are_aligned": False,
            "replay_support_is_exact_history": False,
            "purpose": (
                "Record a finite-tail warning and local replay support. The "
                "finite-tail curve must not be treated as the current Critic's "
                "continuing-value target, and this report is not a training dataset."
            ),
        },
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "history_count": len(rows),
                "branch_count": len(rows) * len(RESIDUAL_GRID),
                "integrity_gates": gates,
                "mean_true_return_span": float(
                    np.mean([row["curve_metrics"]["true_return_span"] for row in rows])
                ),
                "mean_critic_curve_correlation": float(
                    np.mean(
                        [
                            row["curve_metrics"]["action_curve_correlation"]
                            for row in rows
                            if row["curve_metrics"]["action_curve_correlation"] is not None
                        ]
                    )
                ),
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    run()
