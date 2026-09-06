"""Run the approved single-point reduced-entropy recurrent SAC diagnostic."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_action_conditioned_recurrent_learner_v10 as learner_diag  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
import train_balanced_complete_episode_recurrent_sac_v10 as balanced_sac  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import PatientResponseBranch  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_BALANCED_REDUCED_ENTROPY_SAC_DIAGNOSTIC_CONTRACT.md"
HISTORICAL_PILOT = ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.json"
REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_REDUCED_ENTROPY_SAC_DIAGNOSTIC.json"
MODEL = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_REDUCED_ENTROPY_SAC_DIAGNOSTIC.model.pt"
INITIAL_ALPHA = 0.20
UPDATES = 3250
BATCH_SIZE = 32


def _train(config: V10EnvConfig) -> tuple[Any, dict[str, Any]]:
    learner, replay, phase0, arrays = balanced_sac._load_phase0(config)
    with torch.no_grad():
        learner.log_alpha.fill_(math.log(INITIAL_ALPHA))
    reward_mean = float(phase0["frozen_raw_reward_mean"])
    reward_std = float(phase0["frozen_raw_reward_std"])
    probe_observations = arrays["observations"][0, :12].astype(np.float32)
    probe_previous = learner_diag._aligned_previous_actions(
        probe_observations, arrays["commanded_actions"][0]
    )
    action_contract = ActionContract(config.action_profile)
    normalized_grid = np.stack(
        [
            action_contract.residual_to_normalized([value]).astype(np.float32)
            for value in pilot.FIXED_RESIDUAL_GRID
        ]
    )
    actor_before = pilot._parameter_snapshot(learner.actor)
    critics_before = pilot._parameter_snapshot(learner.critics)
    targets_before = pilot._parameter_snapshot(learner.target_critics)
    traces = [
        balanced_sac._trace(
            learner,
            probe_observations,
            probe_previous,
            normalized_grid,
            update_result=None,
            replay=replay,
            arrays=arrays,
        )
    ]
    updates = []
    for _ in range(UPDATES):
        raw_batch = replay.sample(BATCH_SIZE)
        batch = replace(
            raw_batch, rewards=(raw_batch.rewards - reward_mean) / reward_std
        )
        result = learner.update(batch)
        updates.append(result)
        if not result.all_finite:
            raise RuntimeError("reduced-entropy SAC update became non-finite")
        if learner.update_count in balanced_sac.TRACE_UPDATES[1:]:
            traces.append(
                balanced_sac._trace(
                    learner,
                    probe_observations,
                    probe_previous,
                    normalized_grid,
                    update_result=result,
                    replay=replay,
                    arrays=arrays,
                )
            )
    sampling = replay.sampling_audit()
    return learner, {
        "episode_count": 72,
        "joint_update_count": learner.update_count,
        "batch_size": BATCH_SIZE,
        "sequence_draw_count": sampling["total_draw_count"],
        "normalization_source": "all_72_complete_phase0_episodes",
        "frozen_raw_reward_sample_count": phase0["frozen_raw_reward_sample_count"],
        "frozen_raw_reward_mean": reward_mean,
        "frozen_raw_reward_std": reward_std,
        "target_entropy": learner.target_entropy,
        "alpha_initial": INITIAL_ALPHA,
        "alpha_final": float(learner.alpha.detach().cpu().item()),
        "actor_max_parameter_change": pilot._maximum_parameter_change(
            actor_before, learner.actor
        ),
        "critics_max_parameter_change": pilot._maximum_parameter_change(
            critics_before, learner.critics
        ),
        "target_critics_max_parameter_change": pilot._maximum_parameter_change(
            targets_before, learner.target_critics
        ),
        "last_100_mean_critic_loss": float(
            np.mean([result.critic_loss for result in updates[-100:]])
        ),
        "last_100_mean_actor_loss": float(
            np.mean([result.actor_loss for result in updates[-100:]])
        ),
        "all_updates_finite": bool(all(result.all_finite for result in updates)),
        "sampling": sampling,
        "optimization_trace": traces,
    }


def _training_side_gates(
    training: dict[str, Any],
    summary: dict[str, Any],
    integrity: dict[str, Any],
) -> dict[str, bool]:
    sampling = training["sampling"]
    return {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "initial_alpha_exact": math.isclose(
            training["alpha_initial"], INITIAL_ALPHA, rel_tol=0.0, abs_tol=0.0
        ),
        "exact_budget_and_balanced_sampling": (
            training["joint_update_count"] == UPDATES
            and training["sequence_draw_count"] == UPDATES * BATCH_SIZE
            and sampling["episode_draw_count_span"] <= 1
            and sampling["maximum_within_episode_start_count_span"] <= 1
        ),
        "normalization_frozen_from_all_phase0_rewards": (
            training["frozen_raw_reward_sample_count"] == 3600
            and training["normalization_source"]
            == "all_72_complete_phase0_episodes"
        ),
        "all_updates_finite_and_all_networks_changed": (
            training["all_updates_finite"]
            and training["actor_max_parameter_change"] > 0.0
            and training["critics_max_parameter_change"] > 0.0
            and training["target_critics_max_parameter_change"] > 0.0
            and np.isfinite(training["alpha_final"])
            and training["alpha_final"] > 0.0
        ),
        "training_branches_complete_finite_without_limits": (
            integrity["branch_count"] == 126
            and integrity["complete_branch_count"] == 126
            and integrity["finite_branch_count"] == 126
            and integrity["numerical_failure_count"] == 0
            and integrity["robot_force_limit_count"] == 0
        ),
        "training_critic_ordering_positive": summary["mean_rank_correlation"] > 0.0,
        "training_critic_selection_beats_shared": (
            summary["critic_selected_mean_gain_over_shared"] > 0.0
        ),
        "training_actor_selection_beats_shared": (
            summary["actor_nearest_mean_gain_over_shared"] > 0.0
        ),
        "training_actor_not_collapsed": summary["actor_residual_span"] > 0.10,
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists() or MODEL.exists():
        raise FileExistsError("reduced-entropy diagnostic artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, training = _train(config)
    training_rows, training_integrity = learner_diag._collect_action_value_rows(
        learner, config
    )
    training_summary = learner_diag._summarize_action_values(training_rows)
    training_gates = _training_side_gates(
        training, training_summary, training_integrity
    )
    training_passed = bool(all(training_gates.values()))

    heldout: dict[str, Any] | None = None
    heldout_gates: dict[str, bool] = {}
    if training_passed:
        learned = pilot._evaluate(
            config,
            learner,
            name="balanced_reduced_entropy_recurrent_sac",
            selector_factory=lambda _env: pilot._LearnedSelector(learner),
        )
        historical = json.loads(HISTORICAL_PILOT.read_text(encoding="utf-8"))
        fixed_results = historical["evaluation"]["fixed_residuals"]
        rule = historical["evaluation"]["rule"]
        provenance_exact = all(
            pilot._provenance(result["episodes"])
            == pilot._provenance(learned["episodes"])
            for result in (*fixed_results, rule)
        )
        patient_metrics = balanced_sac._heldout_patient_metrics(
            learned, fixed_results
        )
        common_probe = balanced_sac._common_probe_policy_check(learner, config)
        critic_summary, critic_rows = balanced_sac._heldout_critic_check(
            learner, config
        )
        critic_integrity = critic_summary["branch_integrity"]
        persistent_rows = [
            row
            for row in learned["episodes"]
            if row["response_branch"]
            == PatientResponseBranch.PERSISTENT_LOW.value
        ]
        heldout_gates = {
            "heldout_policy_provenance_exact": provenance_exact,
            "heldout_policy_complete_finite_without_limits": (
                learned["summary"]["episode_count"] == 18
                and learned["summary"]["numerical_failure_count"] == 0
                and learned["summary"]["robot_force_limit_count"] == 0
            ),
            "learned_mean_patient_gap_below_shared_fixed": (
                patient_metrics["learned_equal_weight_mean_patient_gap"]
                < patient_metrics["shared_fixed_equal_weight_mean_patient_gap"]
            ),
            "learned_worst_patient_gap_not_above_shared_fixed": (
                patient_metrics["learned_worst_patient_gap"]
                <= patient_metrics["shared_fixed_worst_patient_gap"]
            ),
            "persistent_patients_never_recover": not any(
                row["response_triggered"] for row in persistent_rows
            ),
            "critic_branches_complete_finite_without_limits": (
                critic_integrity["branch_count"] == 252
                and critic_integrity["complete_branch_count"] == 252
                and critic_integrity["finite_branch_count"] == 252
                and critic_integrity["numerical_failure_count"] == 0
                and critic_integrity["robot_force_limit_count"] == 0
            ),
            "critic_mean_ordering_positive": (
                critic_summary["mean_rank_correlation"] > 0.0
            ),
            "critic_selection_beats_uniform_random": (
                critic_summary["mean_critic_selected_regret"]
                < critic_summary["mean_uniform_random_expected_regret"]
            ),
        }
        heldout = {
            "learned": learned,
            "reused_historical_rule": rule,
            "reused_historical_fixed_residuals": fixed_results,
            "policy_provenance_exact": provenance_exact,
            "patient_specific_metrics": patient_metrics,
            "common_probe_policy_check": common_probe,
            "policy_consistent_critic_summary": critic_summary,
            "policy_consistent_critic_rows": critic_rows,
        }

    all_gates = {**training_gates, **heldout_gates}
    passed = training_passed and bool(all(heldout_gates.values()))
    source_paths = (
        config_path,
        CONTRACT,
        balanced_sac.PHASE0_REPORT,
        balanced_sac.PHASE0_DATASET,
        balanced_sac.PHASE0_STATE,
        HISTORICAL_PILOT,
        ROOT / "src" / "v10_candidates" / "balanced_recurrent_replay.py",
        ROOT / "src" / "v10_candidates" / "stage1_sac.py",
        Path(__file__),
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "balanced recurrent SAC with initial alpha 0.20",
        "contract": str(CONTRACT.resolve()),
        "training": training,
        "training_side_action_value_summary": training_summary,
        "training_side_action_value_rows": training_rows,
        "training_side_branch_integrity": training_integrity,
        "training_side_gates": training_gates,
        "training_side_passed": training_passed,
        "heldout_evaluation_executed": heldout is not None,
        "heldout_evaluation": heldout,
        "heldout_gates": heldout_gates,
        "all_gates_passed": passed,
        "model_retained": passed,
        "next_stage_authorized": passed,
        "source_hashes": {
            str(path.resolve()): balanced_sac._sha256(path)
            for path in source_paths
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    if passed:
        torch.save(
            {
                "project": "V10",
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "action_contract": ACTION_CONTRACT_VERSION,
                "learner": learner.state_dict(),
            },
            MODEL,
        )
    output = {
        "report": str(REPORT),
        "training_side_passed": training_passed,
        "heldout_evaluation_executed": heldout is not None,
        "all_gates_passed": passed,
        "model_retained": passed,
        "alpha_initial": training["alpha_initial"],
        "alpha_final": training["alpha_final"],
        "training_mean_rank_correlation": training_summary[
            "mean_rank_correlation"
        ],
        "training_critic_gain_over_shared": training_summary[
            "critic_selected_mean_gain_over_shared"
        ],
        "training_actor_gain_over_shared": training_summary[
            "actor_nearest_mean_gain_over_shared"
        ],
        "training_actor_residual_span": training_summary[
            "actor_residual_span"
        ],
        "failed_gates": [name for name, value in all_gates.items() if not value],
    }
    if heldout is not None:
        metrics = heldout["patient_specific_metrics"]
        output.update(
            {
                "learned_mean_patient_gap": metrics[
                    "learned_equal_weight_mean_patient_gap"
                ],
                "shared_fixed_mean_patient_gap": metrics[
                    "shared_fixed_equal_weight_mean_patient_gap"
                ],
                "learned_worst_patient_gap": metrics[
                    "learned_worst_patient_gap"
                ],
                "shared_fixed_worst_patient_gap": metrics[
                    "shared_fixed_worst_patient_gap"
                ],
            }
        )
    print(json.dumps(output, indent=2))
    return report


def main() -> int:
    report = run((ROOT / "configs" / "v10_default.yaml").resolve())
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

