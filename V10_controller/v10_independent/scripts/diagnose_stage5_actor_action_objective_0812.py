"""Read-only check of the frozen Actor against its own twin Critics."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import torch

from v10_candidates.continuous_task_first_sac import (
    ContinuousOrderedHistory,
    _critic_last_values,
)
from v10_policy.real_robot_outer_bridge_0811 import RealRobotOuterBridge0811


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data_records"
CHECKPOINT = (
    ROOT / "models" / "real_robot_abcd_comparison_set"
    / "A_full_multimodal_policy" / "final_policy.checkpoint.pt"
)
E3B = (
    ROOT / "reports" / "E3B_V10_FROZEN_FINAL_POLICY_CONFIRMATION"
    / "confirmation_shards" / "policy" / "decision.jsonl.gz"
)
OUTPUT = ROOT / "reports" / "STAGE5_ACTOR_ACTION_OBJECTIVE_DIAGNOSIS_0812.json"
GRID = np.linspace(-1.0, 1.0, 81, dtype=np.float32)


def histories() -> list[tuple[np.ndarray, np.ndarray, np.ndarray, dict]]:
    with gzip.open(E3B, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    result = []
    by_episode: dict[int, list[dict]] = {}
    for row in rows:
        by_episode.setdefault(int(row["episode_index"]), []).append(row)
    for episode in by_episode.values():
        episode.sort(key=lambda row: int(row["decision_index"]))
        history = ContinuousOrderedHistory(13, 8)
        for index, row in enumerate(episode):
            previous = None if index == 0 else float(
                episode[index - 1]["selected_normalized_target"]
            )
            history.append(np.asarray(row["start_observation"], dtype=np.float32), previous)
            if (
                int(row["decision_index"]) >= 30
                and str(row["mode"]) == "therapy"
                and float(row["block_median_tracking_error_m"]) <= 0.020
            ):
                result.append((*history.snapshot(), row))
    return result


def main() -> None:
    bridge = RealRobotOuterBridge0811(
        condition="A", task_center_xy_m=[0.32, -0.20], a_checkpoint=CHECKPOINT
    )
    learner = bridge.learner
    assert learner is not None
    records = histories()
    actor_residuals = []
    critic_best_residuals = []
    q_regrets = []
    feasible_grid_fractions = []
    actor_feasible = []
    for observations, previous, valid, row in records:
        obs = torch.as_tensor(observations).unsqueeze(0).repeat(len(GRID), 1, 1)
        prev = torch.as_tensor(previous).unsqueeze(0).repeat(len(GRID), 1, 1)
        mask = torch.as_tensor(valid).unsqueeze(0).repeat(len(GRID), 1)
        actions = torch.as_tensor(GRID).reshape(-1, 1)
        with torch.no_grad():
            t1, t2 = _critic_last_values(
                learner.tracking_critics, obs, prev, mask, actions
            )
            q1, q2 = _critic_last_values(
                learner.therapeutic_critics, obs, prev, mask, actions
            )
        feasible = torch.maximum(t1, t2).cpu().numpy() <= 0.0
        q = torch.minimum(q1, q2).cpu().numpy()
        feasible_grid_fractions.append(float(np.mean(feasible)))
        if not np.any(feasible):
            continue
        masked_q = np.where(feasible, q, -np.inf)
        best_index = int(np.argmax(masked_q))
        actor_norm = float(row["actor_normalized_target"])
        actor_index = int(np.argmin(np.abs(GRID - actor_norm)))
        actor_residuals.append(float(row["actor_residual_target"]))
        critic_best_residuals.append(float(
            bridge.action_contract.normalized_to_residual([float(GRID[best_index])])[0]
        ))
        q_regrets.append(float(masked_q[best_index] - q[actor_index]))
        actor_feasible.append(bool(feasible[actor_index]))

    payload = {
        "analysis_id": "stage5-actor-action-objective-diagnosis-0812",
        "artifact_role": "read-only frozen-network diagnostic",
        "no_environment_or_training": True,
        "alpha": float(learner.alpha.detach()),
        "states": int(len(records)),
        "states_with_feasible_grid_action": int(len(actor_residuals)),
        "actor_residual": {
            "median": float(np.median(actor_residuals)),
            "p10": float(np.quantile(actor_residuals, 0.10)),
            "p90": float(np.quantile(actor_residuals, 0.90)),
        },
        "therapeutic_twin_critic_best_feasible_residual": {
            "median": float(np.median(critic_best_residuals)),
            "p10": float(np.quantile(critic_best_residuals, 0.10)),
            "p90": float(np.quantile(critic_best_residuals, 0.90)),
            "fraction_below_zero": float(np.mean(np.asarray(critic_best_residuals) < 0.0)),
            "fraction_at_upper": float(np.mean(np.isclose(critic_best_residuals, 1.20))),
        },
        "actor_nearest_grid_feasible_fraction": float(np.mean(actor_feasible)),
        "feasible_grid_fraction_median": float(np.median(feasible_grid_fractions)),
        "critic_value_advantage_best_over_actor": {
            "median": float(np.median(q_regrets)),
            "positive_fraction": float(np.mean(np.asarray(q_regrets) > 1e-6)),
        },
        "interpretation_boundary": (
            "Critic grid argmax is a diagnostic of the objective learned by the frozen "
            "network, not an action label or a deployment controller."
        ),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
