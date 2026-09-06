"""Equal-budget four-history matched-branch recurrent SAC pilot."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_frozen_policy_one_step_closed_loop_v10 as branch_audit  # noqa: E402
import train_matched_history_branch_sac_v10 as matched  # noqa: E402
import train_single_low_ability_continuing_segment_sac_v10 as current_run  # noqa: E402
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import SACUpdateResult  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


REPORT = ROOT / "reports" / "E1_DK120_DIVERSE_MATCHED_HISTORY_BRANCH_SAC.json"
MODEL = ROOT / "reports" / "E1_DK120_DIVERSE_MATCHED_HISTORY_BRANCH_SAC.model.pt"
REPLAY = ROOT / "reports" / "E1_DK120_DIVERSE_MATCHED_HISTORY_BRANCH_SAC.replay.npz"
RESUME = ROOT / "reports" / "E1_DK120_DIVERSE_MATCHED_HISTORY_BRANCH_SAC.resume.pt"

SCENARIO_GROUPS = ((0, 5), (2, 7))
GROUP_CHECKPOINTS = (30, 70, 30, 70)
UPDATES = 1200


def _baseline_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    actor_regrets: list[float] = []
    critic_regrets: list[float] = []
    for row in payload["rows"]:
        prefix = row["prefixes"]["30"]
        measured = np.asarray(prefix["measured_returns"], dtype=np.float64)
        critic_index = int(np.argmax(row["critic_values"]))
        actor_regrets.append(float(prefix["actor_regret"]))
        critic_regrets.append(float(np.max(measured) - measured[critic_index]))
    return {
        "mean_actor_regret": float(np.mean(actor_regrets)),
        "maximum_actor_regret": float(np.max(actor_regrets)),
        "mean_critic_selected_regret": float(np.mean(critic_regrets)),
        "maximum_critic_selected_regret": float(np.max(critic_regrets)),
        "mean_curve_correlation": float(
            payload["summary_by_horizon"]["30"]["mean_action_curve_correlation"]
        ),
    }


def _training_fit(
    learner: Any,
    episodes: list[dict[str, np.ndarray]],
) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(matched.CONFIG)
    grid = np.stack(
        [
            matched.ActionContract(config.action_profile)
            .residual_to_normalized([value])
            .astype(np.float32)
            for value in matched.RESIDUAL_GRID
        ]
    )
    rows: list[dict[str, Any]] = []
    for group_index, checkpoint in enumerate(GROUP_CHECKPOINTS):
        start = group_index * 8
        group = episodes[start : start + 8]
        observations = np.stack([episode["observations"] for episode in group])
        commanded = np.stack([episode["commanded_actions"] for episode in group])
        rewards = np.stack([episode["rewards"] for episode in group])
        previous = np.concatenate(
            (
                np.zeros((8, 1, learner.action_dim), dtype=np.float32),
                commanded,
            ),
            axis=1,
        )
        predicted = learner.critic_action_values(
            observations[0, : checkpoint + 1],
            previous[0, : checkpoint + 1],
            grid,
        )
        measured = np.asarray(
            [
                np.sum(
                    reward[checkpoint:]
                    * learner.macro_gamma
                    ** np.arange(len(reward) - checkpoint, dtype=np.float64)
                )
                for reward in rewards
            ],
            dtype=np.float64,
        )
        predicted_centered = predicted - np.mean(predicted)
        measured_centered = measured - np.mean(measured)
        critic_index = int(np.argmax(predicted))
        rows.append(
            {
                "group_index": int(group_index),
                "checkpoint_decision": int(checkpoint),
                "history_observation_max_difference": float(
                    np.max(
                        np.abs(
                            observations[:, : checkpoint + 1]
                            - observations[0:1, : checkpoint + 1]
                        )
                    )
                ),
                "history_action_max_difference": float(
                    np.max(
                        np.abs(
                            commanded[:, :checkpoint]
                            - commanded[0:1, :checkpoint]
                        )
                    )
                ),
                "curve_correlation": float(np.corrcoef(predicted, measured)[0, 1]),
                "centered_curve_rmse": float(
                    np.sqrt(
                        np.mean((predicted_centered - measured_centered) ** 2)
                    )
                ),
                "critic_selected_observed_regret": float(
                    np.max(measured) - measured[critic_index]
                ),
                "critic_best_residual": float(
                    matched.RESIDUAL_GRID[critic_index]
                ),
                "observed_best_residual": float(
                    matched.RESIDUAL_GRID[int(np.argmax(measured))]
                ),
            }
        )
    return {
        "rows": rows,
        "all_prefix_histories_exactly_matched": bool(
            all(
                row["history_observation_max_difference"] == 0.0
                and row["history_action_max_difference"] == 0.0
                for row in rows
            )
        ),
        "mean_curve_correlation": float(
            np.mean([row["curve_correlation"] for row in rows])
        ),
        "mean_critic_selected_observed_regret": float(
            np.mean([row["critic_selected_observed_regret"] for row in rows])
        ),
        "interpretation": {
            "observed_tails_share_one_horizon_across_groups": False,
            "checkpoint_30_tail_seconds": 35.0,
            "checkpoint_70_tail_seconds": 15.0,
            "note": (
                "The fit rows verify exact matched prefixes, but their finite "
                "observed tails are not a common continuing-value target. The "
                "checkpoint-70 rows must not be used alone to declare training fit failure."
            ),
        },
    }


def run() -> dict[str, Any]:
    required = (matched.CONFIG, matched.SOURCE_REPORT, matched.BASELINE_EVALUATION)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if any(path.exists() for path in (REPORT, MODEL, REPLAY, RESUME)):
        raise FileExistsError("diverse matched-history artifact already exists")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(matched.CONFIG)
    source = json.loads(matched.SOURCE_REPORT.read_text(encoding="utf-8"))
    baseline_payload = json.loads(
        matched.BASELINE_EVALUATION.read_text(encoding="utf-8")
    )
    value_mean = float(source["training"]["value_mean"])
    value_scale = float(source["training"]["value_scale"])
    all_scenarios = current_run._training_scenarios()
    selected = tuple(all_scenarios[index] for index in (0, 5, 2, 7))
    probe = matched._new_env(
        config,
        selected[0],
        scheduler_seed=matched.TRAIN_SCHEDULER_SEED,
    )
    learner = matched._new_learner(
        config,
        int(probe.observation_space.shape[0]),
        int(probe.action_space.shape[0]),
        value_mean=value_mean,
        value_scale=value_scale,
    )
    probe.close()

    first_episodes, first_provenance = matched._collect_matched_history_branches(
        config, learner, selected[:2]
    )
    second_episodes, second_provenance = matched._collect_matched_history_branches(
        config, learner, selected[2:]
    )
    episodes = first_episodes + second_episodes
    provenance = first_provenance + second_provenance
    if len(episodes) != 32:
        raise RuntimeError("diverse matched collection did not produce 32 episodes")

    replay = EpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=current_run.BURN_IN_STEPS,
        unroll_steps=current_run.UNROLL_STEPS,
        expected_episode_steps=matched.STREAM_DECISIONS,
        bootstrap_time_limits=True,
        seed=matched.TRAIN_SEED,
    )
    for index, episode in enumerate(episodes):
        replay.add_episode(
            session_id=f"diverse-matched-history-{index}",
            scenario_group_id=f"scenario-{provenance[index]['source_scenario_id']}",
            **episode,
        )
    updates: list[SACUpdateResult] = []
    for _ in range(UPDATES):
        result = learner.update(replay.sample(matched.BATCH_SIZE))
        if not result.all_finite:
            raise RuntimeError("diverse matched SAC update became non-finite")
        updates.append(result)

    evaluation = matched._evaluate_candidate(config, learner)
    fit = _training_fit(learner, episodes)
    baseline = _baseline_metrics(baseline_payload)
    candidate_actor_regrets = [
        float(row["actor_regret_15s"]) for row in evaluation["rows"]
    ]
    candidate_critic_regrets = [
        float(row["critic_selected_regret_15s"])
        for row in evaluation["rows"]
    ]
    candidate = {
        "mean_actor_regret": float(np.mean(candidate_actor_regrets)),
        "maximum_actor_regret": float(np.max(candidate_actor_regrets)),
        "mean_critic_selected_regret": float(
            np.mean(candidate_critic_regrets)
        ),
        "maximum_critic_selected_regret": float(
            np.max(candidate_critic_regrets)
        ),
        "mean_curve_correlation": float(evaluation["mean_curve_correlation"]),
        "mean_actor_tracking_error_m": float(
            np.mean(
                [row["actor_mean_tracking_error_m"] for row in evaluation["rows"]]
            )
        ),
        "mean_actor_robot_force_n": float(
            np.mean([row["actor_mean_robot_force_n"] for row in evaluation["rows"]])
        ),
    }
    gates = {
        "mean_actor_regret_improved": candidate["mean_actor_regret"]
        < baseline["mean_actor_regret"],
        "maximum_actor_regret_improved": candidate["maximum_actor_regret"]
        < baseline["maximum_actor_regret"],
        "mean_critic_selected_regret_improved": candidate[
            "mean_critic_selected_regret"
        ]
        < baseline["mean_critic_selected_regret"],
        "maximum_critic_selected_regret_improved": candidate[
            "maximum_critic_selected_regret"
        ]
        < baseline["maximum_critic_selected_regret"],
        "all_prefix_histories_exactly_matched": fit[
            "all_prefix_histories_exactly_matched"
        ],
        "all_collection_values_finite": bool(
            all(
                np.all(np.isfinite(episode[name]))
                for episode in episodes
                for name in (
                    "observations",
                    "commanded_actions",
                    "executed_actions",
                    "rewards",
                    "reward_components",
                )
            )
        ),
        "zero_collection_numerical_failures": all(
            row["numerical_failure_count"] == 0 for row in provenance
        ),
        "zero_collection_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in provenance
        ),
        "all_evaluation_branches_complete_and_finite": all(
            row["all_branches_complete_and_finite"] for row in evaluation["rows"]
        ),
        "zero_evaluation_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in evaluation["rows"]
        ),
        "all_updates_finite": bool(all(item.all_finite for item in updates)),
    }
    report = {
        "project": "V10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "equal-budget four-history matched-branch recurrent SAC pilot",
        "collection": {
            "scenario_checkpoint_pairs": [
                {"scenario_id": int(scenario.scenario_id), "checkpoint_decision": int(checkpoint)}
                for scenario, checkpoint in zip(selected, GROUP_CHECKPOINTS, strict=True)
            ],
            "branch_actions_per_history": 8,
            "complete_episode_count": len(episodes),
            "provenance": provenance,
        },
        "training": {
            "joint_update_count": len(updates),
            "batch_size": matched.BATCH_SIZE,
            "value_mean_reused_from_source": value_mean,
            "value_scale_reused_from_source": value_scale,
            "last_100_mean_critic_loss": float(
                np.mean([item.critic_loss for item in updates[-100:]])
            ),
            "last_100_mean_actor_loss": float(
                np.mean([item.actor_loss for item in updates[-100:]])
            ),
        },
        "training_history_fit": fit,
        "held_out_evaluation": evaluation,
        "baseline": baseline,
        "candidate": candidate,
        "primary_gates": gates,
        "all_primary_gates_passed": bool(all(gates.values())),
        "artifacts": {
            "model": str(MODEL),
            "replay": str(REPLAY),
            "resume": str(RESUME),
        },
    }
    torch.save({"learner": learner.state_dict()}, MODEL)
    torch.save(
        {
            "learner": learner.state_dict(),
            "actor_optimizer": learner.actor_optimizer.state_dict(),
            "critic_optimizer": learner.critic_optimizer.state_dict(),
            "alpha_optimizer": learner.alpha_optimizer.state_dict(),
            "completed_episode_count": len(episodes),
            "updates": [asdict(item) for item in updates],
        },
        RESUME,
    )
    matched._save_replay(REPLAY, episodes)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "runtime_seconds": report["runtime_seconds"],
                "baseline": baseline,
                "candidate": candidate,
                "training_history_fit": {
                    key: fit[key]
                    for key in (
                        "mean_curve_correlation",
                        "mean_critic_selected_observed_regret",
                    )
                },
                "primary_gates": gates,
                "all_primary_gates_passed": report["all_primary_gates_passed"],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    run()
