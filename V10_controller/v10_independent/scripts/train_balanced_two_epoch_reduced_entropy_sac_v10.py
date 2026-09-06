"""Run the approved two-epoch balanced reduced-entropy SAC diagnostic."""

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
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.balanced_recurrent_replay import (  # noqa: E402
    BalancedEpisodeSequenceReplay,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_BALANCED_TWO_EPOCH_REDUCED_ENTROPY_SAC_CONTRACT.md"
PHASE0_REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.json"
HISTORICAL_PILOT = ROOT / "reports" / "E1_ACTION_CONDITIONED_SMALL_RECURRENT_SAC.json"
EPOCH1_DATASET = ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_REDUCED_ENTROPY_SAC_EPOCH1.npz"
REPORT = ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_REDUCED_ENTROPY_SAC.json"
MODEL = ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_REDUCED_ENTROPY_SAC.model.pt"
INITIAL_ALPHA = 0.20
UPDATES_PER_PHASE = 1625
BATCH_SIZE = 32
TOTAL_UPDATES = 2 * UPDATES_PER_PHASE


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return pilot._parameter_snapshot(module)


def _parameters_exact(
    before: list[torch.Tensor], module: torch.nn.Module
) -> bool:
    return all(
        torch.equal(old, new.detach().cpu())
        for old, new in zip(before, module.parameters(), strict=True)
    )


def _add_episode(
    replay: BalancedEpisodeSequenceReplay,
    arrays: dict[str, np.ndarray],
    episode_index: int,
    *,
    session_prefix: str,
) -> None:
    replay.add_episode(
        session_id=f"{session_prefix}-{episode_index}",
        scenario_group_id=str(arrays["scenario_group_ids"][episode_index]),
        observations=arrays["observations"][episode_index],
        commanded_actions=arrays["commanded_actions"][episode_index],
        executed_actions=arrays["executed_actions"][episode_index],
        rewards=arrays["rewards"][episode_index],
        reward_components=arrays["reward_components"][episode_index],
        terminated=arrays["terminated"][episode_index],
        truncated=arrays["truncated"][episode_index],
    )


def _new_replay(
    learner: Any,
    config: V10EnvConfig,
    *,
    expected_episode_count: int,
) -> BalancedEpisodeSequenceReplay:
    return BalancedEpisodeSequenceReplay(
        learner.observation_dim,
        learner.action_dim,
        expected_episode_count=expected_episode_count,
        burn_in_steps=pilot.BURN_IN_STEPS,
        unroll_steps=pilot.UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=pilot.TRAIN_SEED,
    )


def _update_phase(
    learner: Any,
    replay: BalancedEpisodeSequenceReplay,
    *,
    reward_mean: float,
    reward_std: float,
    update_count: int,
) -> tuple[list[Any], dict[str, Any]]:
    results = []
    for _ in range(update_count):
        raw_batch = replay.sample(BATCH_SIZE)
        batch = replace(
            raw_batch, rewards=(raw_batch.rewards - reward_mean) / reward_std
        )
        result = learner.update(batch)
        results.append(result)
        if not result.all_finite:
            raise RuntimeError("two-epoch SAC update became non-finite")
    sampling = replay.sampling_audit()
    return results, {
        "update_count": update_count,
        "sequence_draw_count": sampling["total_draw_count"],
        "episode_count": replay.episode_count,
        "last_100_mean_critic_loss": float(
            np.mean([result.critic_loss for result in results[-100:]])
        ),
        "last_100_mean_actor_loss": float(
            np.mean([result.actor_loss for result in results[-100:]])
        ),
        "sampling": sampling,
    }


def _advance_to_epoch_one(env: Any, scenario_count: int) -> None:
    for index in range(scenario_count):
        env.reset(seed=pilot.TRAIN_SCHEDULER_SEED if index == 0 else None)


def _collect_epoch_one(
    learner: Any, config: V10EnvConfig
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    scenarios = pilot._training_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    actor_before = _snapshot(learner.actor)
    critics_before = _snapshot(learner.critics)
    targets_before = _snapshot(learner.target_critics)
    alpha_before = learner.log_alpha.detach().clone()
    rows = []
    episodes = []
    try:
        _advance_to_epoch_one(env, len(scenarios))
        for index in range(len(scenarios)):
            arrays, row = pilot._collect_training_episode(
                env, learner, episode_index=72 + index
            )
            rows.append(row)
            episodes.append(arrays)
    finally:
        env.close()
    payload = {
        name: np.stack([episode[name] for episode in episodes])
        for name in (
            "observations",
            "commanded_actions",
            "executed_actions",
            "rewards",
            "reward_components",
            "terminated",
            "truncated",
        )
    }
    payload.update(
        {
            "session_ids": np.asarray(
                [f"epoch1-train-{index}" for index in range(len(rows))]
            ),
            "scenario_group_ids": np.asarray(
                [f"epoch1-group-{row['scenario_group_id']}" for row in rows]
            ),
            "abilities": np.asarray([row["ability"] for row in rows]),
            "response_branches": np.asarray(
                [row["response_branch"] for row in rows]
            ),
            "task_group_ids": np.asarray(
                [row["scenario_group_id"] for row in rows], dtype=np.int64
            ),
            "scenario_ids": np.asarray(
                [row["scenario_id"] for row in rows], dtype=np.int64
            ),
            "schedule_epochs": np.asarray(
                [row["schedule_epoch"] for row in rows], dtype=np.int64
            ),
            "episode_seeds": np.asarray(
                [row["episode_seed"] for row in rows], dtype=np.int64
            ),
            "gaze_source_sequence_indices": np.asarray(
                [row["gaze_source_sequence_index"] for row in rows], dtype=np.int64
            ),
            "gaze_source_start_indices": np.asarray(
                [row["gaze_source_start_index"] for row in rows], dtype=np.int64
            ),
        }
    )
    np.savez_compressed(EPOCH1_DATASET, **payload)
    pairing = pilot._training_group_audit(rows)
    phase0 = json.loads(PHASE0_REPORT.read_text(encoding="utf-8"))
    phase0_by_scenario = {
        int(row["scenario_id"]): row for row in phase0["episodes"]
    }
    roots_changed = all(
        int(row["episode_seed"])
        != int(phase0_by_scenario[int(row["scenario_id"])]["episode_seed"])
        for row in rows
    )
    integrity = {
        "episode_count": len(rows),
        "all_schedule_epoch_one": all(row["schedule_epoch"] == 1 for row in rows),
        "all_complete": all(
            row["decision_count"] == 50
            and row["physical_step_count"] == config.max_steps
            for row in rows
        ),
        "all_finite_without_numerical_failure": all(
            row["finite"] and not row["numerical_failure"] for row in rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in rows
        ),
        "all_nine_case_groups_exact": bool(pairing["all_nine_case_groups_exact"]),
        "episode_roots_changed_from_phase0": roots_changed,
        "zero_updates_during_collection": (
            _parameters_exact(actor_before, learner.actor)
            and _parameters_exact(critics_before, learner.critics)
            and _parameters_exact(targets_before, learner.target_critics)
            and torch.equal(alpha_before, learner.log_alpha.detach())
        ),
        "pairing": pairing,
        "rows": rows,
    }
    return payload, rows, integrity


def _training_gates(
    training: dict[str, Any],
    summary: dict[str, Any],
    branch_integrity: dict[str, Any],
) -> dict[str, bool]:
    first_sampling = training["phase0_update_phase"]["sampling"]
    second_sampling = training["combined_update_phase"]["sampling"]
    collection = training["epoch1_collection"]
    return {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "initial_alpha_exact": math.isclose(
            training["alpha_initial"], INITIAL_ALPHA, rel_tol=0.0, abs_tol=0.0
        ),
        "exact_two_phase_update_budget": (
            training["joint_update_count"] == TOTAL_UPDATES
            and training["phase0_update_phase"]["update_count"]
            == UPDATES_PER_PHASE
            and training["combined_update_phase"]["update_count"]
            == UPDATES_PER_PHASE
        ),
        "phase0_sampling_balanced": (
            first_sampling["total_draw_count"] == UPDATES_PER_PHASE * BATCH_SIZE
            and first_sampling["episode_draw_count_span"] <= 1
            and first_sampling["maximum_within_episode_start_count_span"] <= 1
        ),
        "combined_144_episode_sampling_balanced": (
            training["combined_update_phase"]["episode_count"] == 144
            and second_sampling["total_draw_count"] == UPDATES_PER_PHASE * BATCH_SIZE
            and second_sampling["episode_draw_count_span"] <= 1
            and second_sampling["maximum_within_episode_start_count_span"] <= 1
        ),
        "normalization_frozen_from_phase0": (
            training["frozen_raw_reward_sample_count"] == 3600
            and training["normalization_source"]
            == "all_72_complete_phase0_episodes"
        ),
        "epoch1_collection_integrity": all(
            bool(collection[name])
            for name in (
                "all_schedule_epoch_one",
                "all_complete",
                "all_finite_without_numerical_failure",
                "zero_robot_force_limits",
                "all_nine_case_groups_exact",
                "episode_roots_changed_from_phase0",
                "zero_updates_during_collection",
            )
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
            branch_integrity["branch_count"] == 126
            and branch_integrity["complete_branch_count"] == 126
            and branch_integrity["finite_branch_count"] == 126
            and branch_integrity["numerical_failure_count"] == 0
            and branch_integrity["robot_force_limit_count"] == 0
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


def _train(config: V10EnvConfig) -> tuple[Any, dict[str, Any]]:
    learner, phase0_replay, phase0, phase0_arrays = balanced_sac._load_phase0(config)
    with torch.no_grad():
        learner.log_alpha.fill_(math.log(INITIAL_ALPHA))
    actor_before = _snapshot(learner.actor)
    critics_before = _snapshot(learner.critics)
    targets_before = _snapshot(learner.target_critics)
    reward_mean = float(phase0["frozen_raw_reward_mean"])
    reward_std = float(phase0["frozen_raw_reward_std"])

    first_results, first_phase = _update_phase(
        learner,
        phase0_replay,
        reward_mean=reward_mean,
        reward_std=reward_std,
        update_count=UPDATES_PER_PHASE,
    )
    epoch1_arrays, _rows, collection = _collect_epoch_one(learner, config)
    if not all(
        bool(collection[name])
        for name in (
            "all_schedule_epoch_one",
            "all_complete",
            "all_finite_without_numerical_failure",
            "zero_robot_force_limits",
            "all_nine_case_groups_exact",
            "episode_roots_changed_from_phase0",
            "zero_updates_during_collection",
        )
    ):
        raise RuntimeError("epoch-one collection integrity failed")

    combined = _new_replay(learner, config, expected_episode_count=144)
    for index in range(72):
        _add_episode(combined, phase0_arrays, index, session_prefix="phase0")
    for index in range(72):
        _add_episode(combined, epoch1_arrays, index, session_prefix="epoch1")
    second_results, second_phase = _update_phase(
        learner,
        combined,
        reward_mean=reward_mean,
        reward_std=reward_std,
        update_count=UPDATES_PER_PHASE,
    )
    all_results = [*first_results, *second_results]
    return learner, {
        "episode_count": 144,
        "joint_update_count": learner.update_count,
        "alpha_initial": INITIAL_ALPHA,
        "alpha_after_phase0_updates": first_results[-1].alpha,
        "alpha_final": float(learner.alpha.detach().cpu().item()),
        "normalization_source": "all_72_complete_phase0_episodes",
        "frozen_raw_reward_sample_count": phase0["frozen_raw_reward_sample_count"],
        "frozen_raw_reward_mean": reward_mean,
        "frozen_raw_reward_std": reward_std,
        "phase0_update_phase": first_phase,
        "epoch1_collection": collection,
        "epoch1_dataset": str(EPOCH1_DATASET.resolve()),
        "combined_update_phase": second_phase,
        "actor_max_parameter_change": pilot._maximum_parameter_change(
            actor_before, learner.actor
        ),
        "critics_max_parameter_change": pilot._maximum_parameter_change(
            critics_before, learner.critics
        ),
        "target_critics_max_parameter_change": pilot._maximum_parameter_change(
            targets_before, learner.target_critics
        ),
        "all_updates_finite": bool(all(result.all_finite for result in all_results)),
    }


def run(config_path: Path) -> dict[str, Any]:
    for path in (EPOCH1_DATASET, REPORT, MODEL):
        if path.exists():
            raise FileExistsError(f"two-epoch artifact already exists: {path}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, training = _train(config)
    training_rows, branch_integrity = learner_diag._collect_action_value_rows(
        learner, config
    )
    training_summary = learner_diag._summarize_action_values(training_rows)
    training_gates = _training_gates(training, training_summary, branch_integrity)
    training_passed = bool(all(training_gates.values()))

    heldout: dict[str, Any] | None = None
    heldout_gates: dict[str, bool] = {}
    if training_passed:
        learned = pilot._evaluate(
            config,
            learner,
            name="balanced_two_epoch_reduced_entropy_sac",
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
        ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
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
        "scope": "two-epoch balanced reduced-entropy recurrent SAC",
        "contract": str(CONTRACT.resolve()),
        "training": training,
        "training_side_action_value_summary": training_summary,
        "training_side_action_value_rows": training_rows,
        "training_side_branch_integrity": branch_integrity,
        "training_side_gates": training_gates,
        "training_side_passed": training_passed,
        "heldout_evaluation_executed": heldout is not None,
        "heldout_evaluation": heldout,
        "heldout_gates": heldout_gates,
        "all_gates_passed": passed,
        "model_retained": passed,
        "next_stage_authorized": passed,
        "artifact_hashes": {
            str(EPOCH1_DATASET.resolve()): balanced_sac._sha256(EPOCH1_DATASET)
        },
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
        "epoch1_dataset": str(EPOCH1_DATASET),
        "training_side_passed": training_passed,
        "heldout_evaluation_executed": heldout is not None,
        "all_gates_passed": passed,
        "model_retained": passed,
        "alpha_after_phase0_updates": training["alpha_after_phase0_updates"],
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

