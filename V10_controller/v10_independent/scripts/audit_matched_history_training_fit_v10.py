"""Artifact-only fit check at the two matched training branch histories."""

from __future__ import annotations

from datetime import datetime, timezone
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
import train_matched_history_branch_sac_v10 as matched  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


REPORT = ROOT / "reports" / "E1_DK120_MATCHED_HISTORY_TRAINING_FIT_AUDIT.json"


def _load(config: V10EnvConfig, observation_dim: int, action_dim: int):
    payload = torch.load(matched.MODEL, map_location="cpu", weights_only=False)
    state = payload["learner"]
    learner = Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=matched.TRAIN_SEED,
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
    return learner


def _discounted_tail(rewards: np.ndarray, start: int, gamma: float) -> float:
    values = rewards[start:].astype(np.float64)
    return float(np.sum(values * gamma ** np.arange(len(values), dtype=np.float64)))


def run() -> dict[str, Any]:
    required = (matched.CONFIG, matched.MODEL, matched.REPLAY, matched.REPORT)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if REPORT.exists():
        raise FileExistsError("training-fit audit already exists")
    config = V10EnvConfig.from_yaml(matched.CONFIG)
    with np.load(matched.REPLAY, allow_pickle=False) as stored:
        arrays = {name: stored[name].copy() for name in stored.files}
    learner = _load(
        config,
        int(arrays["observations"].shape[-1]),
        int(arrays["commanded_actions"].shape[-1]),
    )
    action_grid = np.stack(
        [
            matched.ActionContract(config.action_profile)
            .residual_to_normalized([value])
            .astype(np.float32)
            for value in matched.RESIDUAL_GRID
        ]
    )
    rows: list[dict[str, Any]] = []
    for group_index, (start_episode, checkpoint) in enumerate(((0, 30), (8, 70))):
        stop_episode = start_episode + 8
        observations = arrays["observations"][start_episode:stop_episode]
        commanded = arrays["commanded_actions"][start_episode:stop_episode]
        previous = np.concatenate(
            (
                np.zeros((8, 1, commanded.shape[-1]), dtype=np.float32),
                commanded,
            ),
            axis=1,
        )
        predicted = learner.critic_action_values(
            observations[0, : checkpoint + 1],
            previous[0, : checkpoint + 1],
            action_grid,
        )
        measured = np.asarray(
            [
                _discounted_tail(
                    arrays["rewards"][episode],
                    checkpoint,
                    learner.macro_gamma,
                )
                for episode in range(start_episode, stop_episode)
            ],
            dtype=np.float64,
        )
        predicted_centered = predicted - np.mean(predicted)
        measured_centered = measured - np.mean(measured)
        critic_index = int(np.argmax(predicted))
        measured_index = int(np.argmax(measured))
        rows.append(
            {
                "group_index": int(group_index),
                "checkpoint_decision": int(checkpoint),
                "history_observation_max_difference": float(
                    np.max(np.abs(observations[:, : checkpoint + 1] - observations[0:1, : checkpoint + 1]))
                ),
                "history_action_max_difference": float(
                    np.max(np.abs(commanded[:, :checkpoint] - commanded[0:1, :checkpoint]))
                ),
                "branch_actions": commanded[:, checkpoint, 0].tolist(),
                "critic_values": predicted.tolist(),
                "observed_finite_tail_returns": measured.tolist(),
                "curve_correlation": float(np.corrcoef(predicted, measured)[0, 1]),
                "centered_curve_rmse": float(
                    np.sqrt(np.mean((predicted_centered - measured_centered) ** 2))
                ),
                "critic_best_residual": float(matched.RESIDUAL_GRID[critic_index]),
                "observed_best_residual": float(matched.RESIDUAL_GRID[measured_index]),
                "critic_selected_observed_regret": float(
                    np.max(measured) - measured[critic_index]
                ),
            }
        )
    report = {
        "project": "V10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "artifact-only observed branch fit at two matched training histories",
        "environment_steps": 0,
        "network_updates": 0,
        "rows": rows,
        "summary": {
            "mean_curve_correlation": float(
                np.mean([row["curve_correlation"] for row in rows])
            ),
            "mean_critic_selected_observed_regret": float(
                np.mean([row["critic_selected_observed_regret"] for row in rows])
            ),
            "all_prefix_histories_exactly_matched": bool(
                all(
                    row["history_observation_max_difference"] == 0.0
                    and row["history_action_max_difference"] == 0.0
                    for row in rows
                )
            ),
        },
        "interpretation": {
            "observed_tail_is_exact_continuing_q": False,
            "purpose": (
                "Determine whether the trained Critic preserves the ordering of "
                "the complete branch trajectories it actually received."
            ),
        },
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(REPORT), **report["summary"], "rows": rows}, indent=2))
    return report


if __name__ == "__main__":
    run()
