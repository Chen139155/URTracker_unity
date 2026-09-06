"""Compare one fixed training-only reward normalization with the baseline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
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

import diagnose_action_conditioned_recurrent_learner_v10 as baseline_diag  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import EpisodeSequenceReplay  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402


CONTRACT = (
    ROOT
    / "docs"
    / "V10_ACTION_CONDITIONED_FIXED_REWARD_SCALE_COMPARISON_CONTRACT.md"
)
BASELINE_REPORT = (
    ROOT
    / "reports"
    / "E1_ACTION_CONDITIONED_RECURRENT_LEARNER_DIAGNOSTIC.json"
)
REPORT = (
    ROOT
    / "reports"
    / "E1_ACTION_CONDITIONED_FIXED_REWARD_SCALE_COMPARISON.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fixed_scale_training(
    config: V10EnvConfig,
) -> tuple[Stage1SACLearner, dict[str, Any]]:
    scenarios = pilot._training_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    learner = Stage1SACLearner(
        "recurrent",
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=pilot.TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
    )
    replay = EpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        burn_in_steps=pilot.BURN_IN_STEPS,
        unroll_steps=pilot.UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=pilot.TRAIN_SEED,
    )
    rows = []
    updates = []
    trace = []
    warmup_rewards: list[np.ndarray] = []
    reward_mean = None
    reward_std = None
    probe_observations = None
    probe_previous_actions = None
    try:
        for episode_index in range(pilot.TRAIN_EPISODES):
            arrays, row = pilot._collect_training_episode(
                env, learner, episode_index=episode_index
            )
            if probe_observations is None:
                probe_observations = arrays["observations"][:12].copy()
                probe_previous_actions = baseline_diag._aligned_previous_actions(
                    probe_observations, arrays["commanded_actions"]
                )
            replay.add_episode(
                session_id=f"train-{episode_index}",
                scenario_group_id=f"group-{row['scenario_group_id']}",
                **arrays,
            )
            rows.append(row)
            if replay.episode_count <= pilot.WARMUP_EPISODES:
                warmup_rewards.append(arrays["rewards"].copy())
            if replay.episode_count == pilot.WARMUP_EPISODES:
                values = np.concatenate(warmup_rewards).astype(np.float64)
                reward_mean = float(np.mean(values))
                reward_std = float(np.std(values))
                if not np.isfinite(reward_std) or reward_std <= 0.0:
                    raise RuntimeError("frozen warmup reward scale is invalid")
            if replay.episode_count >= pilot.WARMUP_EPISODES:
                assert reward_mean is not None and reward_std is not None
                for _ in range(pilot.UPDATES_PER_EPISODE):
                    raw_batch = replay.sample(pilot.BATCH_SIZE)
                    normalized_batch = replace(
                        raw_batch,
                        rewards=(raw_batch.rewards - reward_mean) / reward_std,
                    )
                    result = learner.update(normalized_batch)
                    updates.append(result)
                    if not result.all_finite:
                        raise RuntimeError("fixed-scale SAC update became non-finite")
                    if learner.update_count in baseline_diag.TRACE_UPDATES:
                        assert probe_observations is not None
                        assert probe_previous_actions is not None
                        trace.append(
                            {
                                "update": learner.update_count,
                                "actor_gradient_norm": (
                                    baseline_diag._actor_gradient_norm(learner)
                                ),
                                "critic_loss": result.critic_loss,
                                "actor_loss": result.actor_loss,
                                "alpha": result.alpha,
                                "probe_actor": baseline_diag._trace_actor(
                                    learner,
                                    probe_observations,
                                    probe_previous_actions,
                                ),
                            }
                        )
    finally:
        env.close()
    assert reward_mean is not None and reward_std is not None
    baseline_training = json.loads(
        (ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.json").read_text(
            encoding="utf-8"
        )
    )["training"]
    baseline_first_eight = baseline_training["episodes"][:8]
    provenance_fields = (
        "scenario_id",
        "scenario_group_id",
        "schedule_epoch",
        "declared_scenario_seed",
        "episode_seed",
        "gaze_source_sequence_index",
        "gaze_source_start_index",
        "ability",
        "response_branch",
        "initial_phase_rad",
        "trajectory_period_seconds",
    )
    numeric_fields = (
        "episode_return",
        "mean_commanded_action",
        "mean_executed_residual",
        "mean_tracking_error_m",
        "mean_robot_force_n",
    )
    warmup_provenance_exact = all(
        current[field] == old[field]
        for current, old in zip(rows[:8], baseline_first_eight, strict=True)
        for field in provenance_fields
    )
    warmup_maximum_difference = float(
        max(
            abs(float(current[field]) - float(old[field]))
            for current, old in zip(rows[:8], baseline_first_eight, strict=True)
            for field in numeric_fields
        )
    )
    return learner, {
        "episode_count": len(rows),
        "joint_update_count": learner.update_count,
        "normalization_sample_count": int(sum(len(values) for values in warmup_rewards)),
        "frozen_raw_reward_mean": reward_mean,
        "frozen_raw_reward_std": reward_std,
        "warmup_provenance_exact": warmup_provenance_exact,
        "warmup_maximum_row_absolute_difference": warmup_maximum_difference,
        "optimization_trace": trace,
        "last_100_mean_critic_loss_normalized_units": float(
            np.mean([result.critic_loss for result in updates[-100:]])
        ),
        "last_100_mean_actor_loss_normalized_units": float(
            np.mean([result.actor_loss for result in updates[-100:]])
        ),
        "final_alpha": float(learner.alpha.detach().cpu().item()),
        "all_updates_finite": bool(all(result.all_finite for result in updates)),
        "all_training_rows_finite": bool(all(row["finite"] for row in rows)),
        "numerical_failure_count": int(
            sum(bool(row["numerical_failure"]) for row in rows)
        ),
        "robot_force_limit_count": int(
            sum(int(row["robot_force_limit_count"]) for row in rows)
        ),
    }


def _comparison(
    fixed_summary: dict[str, Any], reward_std: float
) -> dict[str, Any]:
    baseline = json.loads(BASELINE_REPORT.read_text(encoding="utf-8"))[
        "action_value_summary"
    ]
    fixed_raw_equivalent_span = float(
        fixed_summary["mean_critic_action_span"] * reward_std
    )
    baseline_span = float(baseline["mean_critic_action_span"])
    return {
        "baseline_report": str(BASELINE_REPORT.resolve()),
        "baseline": {
            "mean_rank_correlation": baseline["mean_rank_correlation"],
            "critic_selected_mean_gain_over_shared": baseline[
                "critic_selected_mean_gain_over_shared"
            ],
            "actor_nearest_mean_gain_over_shared": baseline[
                "actor_nearest_mean_gain_over_shared"
            ],
            "mean_critic_action_span_raw_units": baseline_span,
            "mean_measured_return_span": baseline["mean_measured_return_span"],
            "actor_residual_span": baseline["actor_residual_span"],
        },
        "fixed_scale": {
            "mean_rank_correlation": fixed_summary["mean_rank_correlation"],
            "critic_selected_mean_gain_over_shared": fixed_summary[
                "critic_selected_mean_gain_over_shared"
            ],
            "actor_nearest_mean_gain_over_shared": fixed_summary[
                "actor_nearest_mean_gain_over_shared"
            ],
            "mean_critic_action_span_normalized_units": fixed_summary[
                "mean_critic_action_span"
            ],
            "mean_critic_action_span_raw_equivalent": fixed_raw_equivalent_span,
            "mean_measured_return_span": fixed_summary[
                "mean_measured_return_span"
            ],
            "actor_residual_span": fixed_summary["actor_residual_span"],
        },
        "fixed_minus_baseline": {
            "mean_rank_correlation": float(
                fixed_summary["mean_rank_correlation"]
                - baseline["mean_rank_correlation"]
            ),
            "critic_selected_mean_gain_over_shared": float(
                fixed_summary["critic_selected_mean_gain_over_shared"]
                - baseline["critic_selected_mean_gain_over_shared"]
            ),
            "actor_nearest_mean_gain_over_shared": float(
                fixed_summary["actor_nearest_mean_gain_over_shared"]
                - baseline["actor_nearest_mean_gain_over_shared"]
            ),
            "mean_critic_action_span_raw_equivalent": float(
                fixed_raw_equivalent_span - baseline_span
            ),
            "actor_residual_span": float(
                fixed_summary["actor_residual_span"]
                - baseline["actor_residual_span"]
            ),
        },
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"fixed-scale report already exists: {REPORT}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, training = _fixed_scale_training(config)
    rows, branch_integrity = baseline_diag._collect_action_value_rows(
        learner, config
    )
    summary = baseline_diag._summarize_action_values(rows)
    comparison = _comparison(summary, training["frozen_raw_reward_std"])
    integrity_gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "budget_exact": (
            training["episode_count"] == 72
            and training["joint_update_count"] == 3250
        ),
        "normalization_frozen_from_exact_first_eight_episodes": (
            training["normalization_sample_count"] == 400
            and training["warmup_provenance_exact"]
            and training["warmup_maximum_row_absolute_difference"] == 0.0
            and np.isfinite(training["frozen_raw_reward_mean"])
            and training["frozen_raw_reward_std"] > 0.0
        ),
        "optimization_trace_complete_and_finite": (
            [row["update"] for row in training["optimization_trace"]]
            == list(baseline_diag.TRACE_UPDATES)
            and all(
                np.all(
                    np.isfinite(
                        [
                            row["actor_gradient_norm"],
                            row["critic_loss"],
                            row["actor_loss"],
                            row["alpha"],
                            *row["probe_actor"]["actions"],
                        ]
                    )
                )
                for row in training["optimization_trace"]
            )
        ),
        "all_updates_and_training_rows_finite": (
            training["all_updates_finite"]
            and training["all_training_rows_finite"]
        ),
        "all_18_histories_and_126_branches_present": (
            len(rows) == 18 and branch_integrity["branch_count"] == 126
        ),
        "all_branches_complete_and_finite": (
            branch_integrity["complete_branch_count"] == 126
            and branch_integrity["finite_branch_count"] == 126
        ),
        "zero_numerical_failures": (
            training["numerical_failure_count"] == 0
            and branch_integrity["numerical_failure_count"] == 0
        ),
        "zero_robot_force_limits": (
            training["robot_force_limit_count"] == 0
            and branch_integrity["robot_force_limit_count"] == 0
        ),
        "all_comparison_metrics_finite": bool(
            np.all(
                np.isfinite(
                    [
                        *comparison["fixed_scale"].values(),
                        *comparison["fixed_minus_baseline"].values(),
                    ]
                )
            )
        ),
    }
    pilot_report = ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.json"
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "fixed training-only reward-scale comparison",
        "contract": str(CONTRACT.resolve()),
        "retained_model": False,
        "validation_or_test_evaluation_steps": 0,
        "training": training,
        "fixed_scale_action_value_summary": summary,
        "comparison": comparison,
        "action_value_histories": rows,
        "branch_integrity": branch_integrity,
        "integrity_gates": integrity_gates,
        "all_integrity_gates_passed": bool(all(integrity_gates.values())),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                BASELINE_REPORT,
                pilot_report,
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                ROOT / "scripts" / "train_action_conditioned_small_recurrent_sac_v10.py",
                ROOT / "scripts" / "diagnose_action_conditioned_recurrent_learner_v10.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_integrity_gates_passed": report[
                    "all_integrity_gates_passed"
                ],
                "frozen_raw_reward_mean": training["frozen_raw_reward_mean"],
                "frozen_raw_reward_std": training["frozen_raw_reward_std"],
                "comparison": comparison["fixed_minus_baseline"],
                "fixed_scale": comparison["fixed_scale"],
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    args = parser.parse_args()
    report = run(args.config.resolve())
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
