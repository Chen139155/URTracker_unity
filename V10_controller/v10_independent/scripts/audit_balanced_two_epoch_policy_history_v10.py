"""Recover the two-epoch SAC learner and audit policy-generated histories."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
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
import train_balanced_two_epoch_reduced_entropy_sac_v10 as historical_run  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import PatientResponseBranch  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONTRACT = (
    ROOT
    / "docs"
    / "V10_TWO_EPOCH_POLICY_HISTORY_CORRECTED_AUDIT_CONTRACT.md"
)
HISTORICAL_REPORT = (
    ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_REDUCED_ENTROPY_SAC.json"
)
EPOCH1_DATASET = (
    ROOT
    / "reports"
    / "E1_BALANCED_TWO_EPOCH_REDUCED_ENTROPY_SAC_EPOCH1.npz"
)
REPORT = (
    ROOT
    / "reports"
    / "E1_BALANCED_TWO_EPOCH_POLICY_HISTORY_CORRECTED_AUDIT.json"
)
MODEL = (
    ROOT
    / "reports"
    / "E1_BALANCED_TWO_EPOCH_POLICY_HISTORY_CORRECTED_AUDIT.model.pt"
)
CONFIG = ROOT / "configs" / "v10_default.yaml"
CHECKPOINT_DECISIONS = (10, 30)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_hash(learner: Any) -> str:
    digest = hashlib.sha256()
    state = learner.state_dict()
    for section in ("actor", "critics", "target_critics"):
        digest.update(section.encode("ascii"))
        for name, tensor in sorted(state[section].items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            digest.update(value.numpy().tobytes())
    digest.update(state["log_alpha"].detach().cpu().numpy().tobytes())
    digest.update(np.asarray([state["update_count"]], dtype=np.int64).tobytes())
    return digest.hexdigest()


def _verify_historical_sources(historical: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for raw_path, expected in historical["source_hashes"].items():
        path = Path(raw_path)
        actual = _sha256(path) if path.exists() else None
        rows.append(
            {
                "path": str(path),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "exact": actual == expected,
            }
        )
    expected_epoch1 = historical["artifact_hashes"][str(EPOCH1_DATASET.resolve())]
    actual_epoch1 = _sha256(EPOCH1_DATASET)
    return {
        "source_rows": rows,
        "all_source_hashes_exact": all(row["exact"] for row in rows),
        "epoch1_expected_sha256": expected_epoch1,
        "epoch1_actual_sha256": actual_epoch1,
        "epoch1_hash_exact": actual_epoch1 == expected_epoch1,
    }


def _dataset_integrity(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    required = {
        "observations": (72, 51, 13),
        "commanded_actions": (72, 50, 1),
        "executed_actions": (72, 50, 1),
        "rewards": (72, 50),
        "reward_components": (72, 50, 3),
        "terminated": (72, 50),
        "truncated": (72, 50),
    }
    shapes = {name: list(arrays[name].shape) for name in required if name in arrays}
    return {
        "required_shapes": {name: list(shape) for name, shape in required.items()},
        "actual_shapes": shapes,
        "all_required_shapes_exact": all(
            name in arrays and arrays[name].shape == shape
            for name, shape in required.items()
        ),
        "all_numeric_arrays_finite": all(
            np.all(np.isfinite(arrays[name]))
            for name in (
                "observations",
                "commanded_actions",
                "executed_actions",
                "rewards",
                "reward_components",
            )
        ),
    }


def _replay_epoch1_actor_random_stream(
    learner: Any, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    mismatch: dict[str, Any] | None = None
    maximum_absolute_difference = 0.0
    generated_count = 0
    for episode in range(72):
        hidden = None
        previous = np.zeros(learner.action_dim, dtype=np.float32)
        for decision in range(50):
            generated, hidden = learner.stochastic_action(
                arrays["observations"][episode, decision], previous, hidden
            )
            expected = arrays["commanded_actions"][episode, decision]
            difference = float(np.max(np.abs(generated - expected)))
            maximum_absolute_difference = max(maximum_absolute_difference, difference)
            generated_count += 1
            if not np.array_equal(generated, expected):
                mismatch = {
                    "episode": episode,
                    "decision": decision,
                    "generated": generated.tolist(),
                    "expected": expected.tolist(),
                    "absolute_difference": difference,
                }
                break
            previous = generated
        if mismatch is not None:
            break
    return {
        "expected_action_count": 3600,
        "generated_action_count": generated_count,
        "all_actions_bitwise_exact": mismatch is None and generated_count == 3600,
        "maximum_absolute_difference": maximum_absolute_difference,
        "first_mismatch": mismatch,
    }


def _exact_reproduction_comparison(
    recovered: dict[str, Any], historical: dict[str, Any]
) -> dict[str, Any]:
    old = historical["training"]
    fields = {
        "alpha_after_phase0_updates": (
            recovered["alpha_after_phase0_updates"],
            old["alpha_after_phase0_updates"],
        ),
        "alpha_final": (recovered["alpha_final"], old["alpha_final"]),
        "phase0_last_100_mean_critic_loss": (
            recovered["phase0_update_phase"]["last_100_mean_critic_loss"],
            old["phase0_update_phase"]["last_100_mean_critic_loss"],
        ),
        "phase0_last_100_mean_actor_loss": (
            recovered["phase0_update_phase"]["last_100_mean_actor_loss"],
            old["phase0_update_phase"]["last_100_mean_actor_loss"],
        ),
        "combined_last_100_mean_critic_loss": (
            recovered["combined_update_phase"]["last_100_mean_critic_loss"],
            old["combined_update_phase"]["last_100_mean_critic_loss"],
        ),
        "combined_last_100_mean_actor_loss": (
            recovered["combined_update_phase"]["last_100_mean_actor_loss"],
            old["combined_update_phase"]["last_100_mean_actor_loss"],
        ),
        "actor_max_parameter_change": (
            recovered["actor_max_parameter_change"],
            old["actor_max_parameter_change"],
        ),
        "critics_max_parameter_change": (
            recovered["critics_max_parameter_change"],
            old["critics_max_parameter_change"],
        ),
        "target_critics_max_parameter_change": (
            recovered["target_critics_max_parameter_change"],
            old["target_critics_max_parameter_change"],
        ),
    }
    rows = {
        name: {
            "recovered": float(values[0]),
            "historical": float(values[1]),
            "exact": float(values[0]) == float(values[1]),
        }
        for name, values in fields.items()
    }
    sampling_exact = {
        "phase0": recovered["phase0_update_phase"]["sampling"]
        == old["phase0_update_phase"]["sampling"],
        "combined": recovered["combined_update_phase"]["sampling"]
        == old["combined_update_phase"]["sampling"],
    }
    return {
        "scalar_rows": rows,
        "all_scalars_exact": all(row["exact"] for row in rows.values()),
        "sampling_exact": sampling_exact,
        "all_sampling_exact": all(sampling_exact.values()),
    }


def _recover(
    config: V10EnvConfig,
    epoch1_arrays: dict[str, np.ndarray],
    historical: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    learner, phase0_replay, phase0, phase0_arrays = balanced_sac._load_phase0(config)
    with torch.no_grad():
        learner.log_alpha.fill_(math.log(historical_run.INITIAL_ALPHA))
    actor_before = pilot._parameter_snapshot(learner.actor)
    critics_before = pilot._parameter_snapshot(learner.critics)
    targets_before = pilot._parameter_snapshot(learner.target_critics)
    reward_mean = float(phase0["frozen_raw_reward_mean"])
    reward_std = float(phase0["frozen_raw_reward_std"])

    first_results, first_phase = historical_run._update_phase(
        learner,
        phase0_replay,
        reward_mean=reward_mean,
        reward_std=reward_std,
        update_count=historical_run.UPDATES_PER_PHASE,
    )
    action_replay = _replay_epoch1_actor_random_stream(learner, epoch1_arrays)
    if not action_replay["all_actions_bitwise_exact"]:
        return learner, {
            "recovery_stopped_after_phase0": True,
            "epoch1_action_replay": action_replay,
            "phase0_update_phase": first_phase,
            "alpha_after_phase0_updates": first_results[-1].alpha,
        }

    combined = historical_run._new_replay(
        learner, config, expected_episode_count=144
    )
    for index in range(72):
        historical_run._add_episode(
            combined, phase0_arrays, index, session_prefix="phase0"
        )
    for index in range(72):
        historical_run._add_episode(
            combined, epoch1_arrays, index, session_prefix="epoch1"
        )
    second_results, second_phase = historical_run._update_phase(
        learner,
        combined,
        reward_mean=reward_mean,
        reward_std=reward_std,
        update_count=historical_run.UPDATES_PER_PHASE,
    )
    recovered = {
        "recovery_stopped_after_phase0": False,
        "joint_update_count": learner.update_count,
        "alpha_after_phase0_updates": first_results[-1].alpha,
        "alpha_final": float(learner.alpha.detach().cpu().item()),
        "phase0_update_phase": first_phase,
        "combined_update_phase": second_phase,
        "epoch1_action_replay": action_replay,
        "actor_max_parameter_change": pilot._maximum_parameter_change(
            actor_before, learner.actor
        ),
        "critics_max_parameter_change": pilot._maximum_parameter_change(
            critics_before, learner.critics
        ),
        "target_critics_max_parameter_change": pilot._maximum_parameter_change(
            targets_before, learner.target_critics
        ),
        "all_updates_finite": bool(
            all(result.all_finite for result in (*first_results, *second_results))
        ),
        "recovered_learner_state_sha256": _state_hash(learner),
    }
    recovered["historical_reproduction"] = _exact_reproduction_comparison(
        recovered, historical
    )
    return learner, recovered


def _branch_integrity_total() -> dict[str, int]:
    return {
        "branch_count": 0,
        "complete_branch_count": 0,
        "finite_branch_count": 0,
        "numerical_failure_count": 0,
        "robot_force_limit_count": 0,
    }


def _add_integrity(total: dict[str, int], value: dict[str, Any]) -> None:
    total["branch_count"] += 1
    total["complete_branch_count"] += int(value["complete"])
    total["finite_branch_count"] += int(value["all_finite"])
    total["numerical_failure_count"] += int(value["numerical_failure_count"])
    total["robot_force_limit_count"] += int(value["robot_force_limit_count"])


def _collect_policy_history_rows(
    learner: Any, config: V10EnvConfig
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    residuals = np.asarray(pilot.FIXED_RESIDUAL_GRID, dtype=np.float64)
    rows = []
    totals = _branch_integrity_total()
    for scenario in learner_diag._diagnostic_scenarios():
        for checkpoint in CHECKPOINT_DECISIONS:
            env = make_action_conditioned_complete_session_env(
                config,
                scheduler_seed=learner_diag.DIAGNOSTIC_SCHEDULER_SEED,
                scenarios=(scenario,),
                allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
            )
            try:
                observation, reset_info = env.reset(
                    seed=learner_diag.DIAGNOSTIC_SCHEDULER_SEED
                )
                observations = [np.asarray(observation, dtype=np.float32)]
                commands = []
                hidden = None
                previous = np.zeros(learner.action_dim, dtype=np.float32)
                for _ in range(checkpoint):
                    action, hidden = learner.deterministic_action(
                        observation, previous, hidden
                    )
                    observation, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        raise RuntimeError("policy-history prefix ended early")
                    commands.append(action.copy())
                    observations.append(np.asarray(observation, dtype=np.float32))
                    previous = action

                observation_array = np.stack(observations)
                command_array = np.stack(commands)
                previous_array = learner_diag._aligned_previous_actions(
                    observation_array, command_array
                )
                history_actions, actor_hidden = learner_diag._actor_history_actions(
                    learner, observation_array, previous_array
                )
                actor_action = history_actions[-1].astype(np.float32)
                normalized_grid = np.stack(
                    [
                        env.action_contract.residual_to_normalized([value]).astype(
                            np.float32
                        )
                        for value in residuals
                    ]
                )
                critic_values = learner.critic_action_values(
                    observation_array, previous_array, normalized_grid
                )
                grid_returns = []
                branch_rows = []
                for candidate in normalized_grid:
                    measured, integrity = learner_diag._run_policy_branch(
                        learner,
                        env,
                        actor_hidden,
                        candidate,
                        remaining_decisions=50 - checkpoint,
                    )
                    grid_returns.append(measured)
                    branch_rows.append(integrity)
                    _add_integrity(totals, integrity)
                actor_return, actor_integrity = learner_diag._run_policy_branch(
                    learner,
                    env,
                    actor_hidden,
                    actor_action,
                    remaining_decisions=50 - checkpoint,
                )
                _add_integrity(totals, actor_integrity)
                measured = np.asarray(grid_returns, dtype=np.float64)
                critic_index = int(np.argmax(critic_values))
                best_index = int(np.argmax(measured))
                actor_residual = float(
                    env.action_contract.normalized_to_residual(actor_action)[0]
                )
                rows.append(
                    {
                        "scenario_id": int(scenario.scenario_id),
                        "ability": float(scenario.ability),
                        "response_branch": str(scenario.response_branch),
                        "checkpoint_decision": checkpoint,
                        "checkpoint_time_seconds": 0.5 * checkpoint,
                        "episode_seed": int(reset_info["training_episode_seed"]),
                        "gaze_source_sequence_index": int(
                            reset_info["training_gaze_source_sequence_index"]
                        ),
                        "gaze_source_start_index": int(
                            reset_info["training_gaze_source_start_index"]
                        ),
                        "policy_prefix_normalized_actions": command_array[:, 0].tolist(),
                        "candidate_residuals": residuals.tolist(),
                        "critic_values": critic_values.tolist(),
                        "measured_grid_returns": measured.tolist(),
                        "rank_correlation": learner_diag._spearman(
                            critic_values, measured
                        ),
                        "critic_selected_index": critic_index,
                        "critic_selected_residual": float(residuals[critic_index]),
                        "critic_selected_return": float(measured[critic_index]),
                        "empirical_best_index": best_index,
                        "empirical_best_residual": float(residuals[best_index]),
                        "empirical_best_return": float(measured[best_index]),
                        "actor_normalized_action": float(actor_action[0]),
                        "actor_residual": actor_residual,
                        "actor_continuous_return": float(actor_return),
                        "grid_branch_integrity": branch_rows,
                        "actor_branch_integrity": actor_integrity,
                    }
                )
            finally:
                env.close()
    return rows, totals


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    residuals = np.asarray(rows[0]["candidate_residuals"], dtype=np.float64)
    measured = np.asarray([row["measured_grid_returns"] for row in rows])
    critic_indices = np.asarray(
        [row["critic_selected_index"] for row in rows], dtype=np.int64
    )
    actor_returns = np.asarray(
        [row["actor_continuous_return"] for row in rows], dtype=np.float64
    )
    actor_residuals = np.asarray(
        [row["actor_residual"] for row in rows], dtype=np.float64
    )
    row_indices = np.arange(len(rows))
    best_indices = np.argmax(measured, axis=1)
    best_returns = measured[row_indices, best_indices]
    shared_index = int(np.argmax(np.mean(measured, axis=0)))
    shared_returns = measured[:, shared_index]
    critic_returns = measured[row_indices, critic_indices]
    random_returns = np.mean(measured, axis=1)

    patient_rows = []
    for ability in pilot.ABILITIES:
        for branch in pilot.BRANCHES:
            indices = np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if np.isclose(row["ability"], ability)
                    and row["response_branch"] == branch
                ],
                dtype=np.int64,
            )
            patient_rows.append(
                {
                    "patient_type": f"ability_{ability:.2f}__{branch}",
                    "history_count": int(len(indices)),
                    "best_shared_mean_return": float(np.mean(shared_returns[indices])),
                    "critic_selected_mean_return": float(
                        np.mean(critic_returns[indices])
                    ),
                    "actor_continuous_mean_return": float(
                        np.mean(actor_returns[indices])
                    ),
                    "uniform_random_expected_mean_return": float(
                        np.mean(random_returns[indices])
                    ),
                    "critic_mean_regret": float(
                        np.mean(best_returns[indices] - critic_returns[indices])
                    ),
                    "actor_mean_regret": float(
                        np.mean(best_returns[indices] - actor_returns[indices])
                    ),
                }
            )

    return {
        "history_count": len(rows),
        "best_shared_residual": float(residuals[shared_index]),
        "best_shared_mean_return": float(np.mean(shared_returns)),
        "empirical_individualized_mean_return": float(np.mean(best_returns)),
        "empirical_individualized_mean_gain_over_shared": float(
            np.mean(best_returns - shared_returns)
        ),
        "mean_rank_correlation": float(
            np.mean([row["rank_correlation"] for row in rows])
        ),
        "critic_selected_mean_return": float(np.mean(critic_returns)),
        "critic_selected_mean_gain_over_shared": float(
            np.mean(critic_returns - shared_returns)
        ),
        "critic_selected_mean_regret": float(
            np.mean(best_returns - critic_returns)
        ),
        "actor_continuous_mean_return": float(np.mean(actor_returns)),
        "actor_continuous_mean_gain_over_shared": float(
            np.mean(actor_returns - shared_returns)
        ),
        "actor_continuous_mean_regret": float(
            np.mean(best_returns - actor_returns)
        ),
        "uniform_random_expected_mean_return": float(np.mean(random_returns)),
        "uniform_random_expected_mean_regret": float(
            np.mean(best_returns - random_returns)
        ),
        "actor_residual_minimum": float(np.min(actor_residuals)),
        "actor_residual_maximum": float(np.max(actor_residuals)),
        "actor_residual_span": float(np.ptp(actor_residuals)),
        "critic_selected_residual_counts": {
            f"{value:+.2f}": int(np.sum(critic_indices == index))
            for index, value in enumerate(residuals)
        },
        "empirical_best_residual_counts": {
            f"{value:+.2f}": int(np.sum(best_indices == index))
            for index, value in enumerate(residuals)
        },
        "patient_type_rows": patient_rows,
    }


def _training_gates(
    summary: dict[str, Any], integrity: dict[str, int]
) -> dict[str, bool]:
    return {
        "policy_histories_and_branches_complete": (
            summary["history_count"] == 18
            and integrity["branch_count"] == 144
            and integrity["complete_branch_count"] == 144
        ),
        "all_policy_branches_finite": integrity["finite_branch_count"] == 144,
        "zero_numerical_failures": integrity["numerical_failure_count"] == 0,
        "zero_robot_force_limits": integrity["robot_force_limit_count"] == 0,
        "critic_mean_ordering_positive": summary["mean_rank_correlation"] > 0.0,
        "critic_selection_beats_shared": (
            summary["critic_selected_mean_gain_over_shared"] > 0.0
        ),
        "actor_continuous_selection_beats_shared": (
            summary["actor_continuous_mean_gain_over_shared"] > 0.0
        ),
        "actor_not_collapsed": summary["actor_residual_span"] > 0.10,
    }


def _heldout(
    learner: Any, config: V10EnvConfig
) -> tuple[dict[str, Any], dict[str, bool]]:
    learned = pilot._evaluate(
        config,
        learner,
        name="balanced_two_epoch_policy_history_corrected_audit",
        selector_factory=lambda _env: pilot._LearnedSelector(learner),
    )
    historical = json.loads(historical_run.HISTORICAL_PILOT.read_text(encoding="utf-8"))
    fixed_results = historical["evaluation"]["fixed_residuals"]
    rule = historical["evaluation"]["rule"]
    provenance_exact = all(
        pilot._provenance(result["episodes"])
        == pilot._provenance(learned["episodes"])
        for result in (*fixed_results, rule)
    )
    patient_metrics = balanced_sac._heldout_patient_metrics(learned, fixed_results)
    common_probe = balanced_sac._common_probe_policy_check(learner, config)
    critic_summary, critic_rows = balanced_sac._heldout_critic_check(learner, config)
    critic_integrity = critic_summary["branch_integrity"]
    persistent_rows = [
        row
        for row in learned["episodes"]
        if row["response_branch"] == PatientResponseBranch.PERSISTENT_LOW.value
    ]
    gates = {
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
        "critic_mean_ordering_positive": critic_summary["mean_rank_correlation"]
        > 0.0,
        "critic_selection_beats_uniform_random": (
            critic_summary["mean_critic_selected_regret"]
            < critic_summary["mean_uniform_random_expected_regret"]
        ),
    }
    return {
        "learned": learned,
        "reused_historical_rule": rule,
        "reused_historical_fixed_residuals": fixed_results,
        "policy_provenance_exact": provenance_exact,
        "patient_specific_metrics": patient_metrics,
        "common_probe_policy_check": common_probe,
        "policy_consistent_critic_summary": critic_summary,
        "policy_consistent_critic_rows": critic_rows,
    }, gates


def _write_report(report: dict[str, Any]) -> None:
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists() or MODEL.exists():
        raise FileExistsError("corrected audit artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    historical = json.loads(HISTORICAL_REPORT.read_text(encoding="utf-8"))
    source_integrity = _verify_historical_sources(historical)
    epoch1_arrays = dict(np.load(EPOCH1_DATASET, allow_pickle=False))
    dataset_integrity = _dataset_integrity(epoch1_arrays)
    preflight_passed = bool(
        source_integrity["all_source_hashes_exact"]
        and source_integrity["epoch1_hash_exact"]
        and dataset_integrity["all_required_shapes_exact"]
        and dataset_integrity["all_numeric_arrays_finite"]
    )
    if not preflight_passed:
        raise RuntimeError("source or epoch-one dataset integrity failed")

    learner, recovery = _recover(config, epoch1_arrays, historical)
    reproduction = recovery.get("historical_reproduction")
    reproduction_passed = bool(
        not recovery["recovery_stopped_after_phase0"]
        and recovery["epoch1_action_replay"]["all_actions_bitwise_exact"]
        and recovery["all_updates_finite"]
        and recovery["joint_update_count"] == 3250
        and reproduction is not None
        and reproduction["all_scalars_exact"]
        and reproduction["all_sampling_exact"]
    )

    rows: list[dict[str, Any]] = []
    integrity = _branch_integrity_total()
    summary: dict[str, Any] | None = None
    training_gates: dict[str, bool] = {}
    heldout: dict[str, Any] | None = None
    heldout_gates: dict[str, bool] = {}
    if reproduction_passed:
        rows, integrity = _collect_policy_history_rows(learner, config)
        summary = _summarize(rows)
        training_gates = _training_gates(summary, integrity)
        if all(training_gates.values()):
            heldout, heldout_gates = _heldout(learner, config)

    all_passed = bool(
        reproduction_passed
        and training_gates
        and all(training_gates.values())
        and heldout_gates
        and all(heldout_gates.values())
    )
    source_paths = (
        config_path,
        CONTRACT,
        HISTORICAL_REPORT,
        EPOCH1_DATASET,
        balanced_sac.PHASE0_REPORT,
        balanced_sac.PHASE0_DATASET,
        balanced_sac.PHASE0_STATE,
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
        "scope": "deterministic two-epoch recovery and policy-history audit",
        "contract": str(CONTRACT.resolve()),
        "source_integrity": source_integrity,
        "epoch1_dataset_integrity": dataset_integrity,
        "preflight_passed": preflight_passed,
        "recovery": recovery,
        "reproduction_passed": reproduction_passed,
        "training_side_policy_history_rows": rows,
        "training_side_branch_integrity": integrity,
        "training_side_summary": summary,
        "training_side_gates": training_gates,
        "training_side_passed": bool(training_gates and all(training_gates.values())),
        "heldout_evaluation_executed": heldout is not None,
        "heldout_evaluation": heldout,
        "heldout_gates": heldout_gates,
        "all_gates_passed": all_passed,
        "model_retained": all_passed,
        "next_stage_authorized": all_passed,
        "artifact_hashes": {
            str(EPOCH1_DATASET.resolve()): _sha256(EPOCH1_DATASET)
        },
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    _write_report(report)
    if all_passed:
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
        report["artifact_hashes"][str(MODEL.resolve())] = _sha256(MODEL)
        _write_report(report)
    return report


def preflight(config_path: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    historical = json.loads(HISTORICAL_REPORT.read_text(encoding="utf-8"))
    source_integrity = _verify_historical_sources(historical)
    arrays = dict(np.load(EPOCH1_DATASET, allow_pickle=False))
    dataset = _dataset_integrity(arrays)
    return {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_profile": config.observation_profile,
        "source_hashes_exact": source_integrity["all_source_hashes_exact"],
        "epoch1_hash_exact": source_integrity["epoch1_hash_exact"],
        "dataset_shapes_exact": dataset["all_required_shapes_exact"],
        "dataset_finite": dataset["all_numeric_arrays_finite"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    result = preflight(args.config) if args.preflight else run(args.config)
    if args.preflight:
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0 if all(value for key, value in result.items() if key.endswith(("exact", "finite"))) else 1
    summary = result["training_side_summary"] or {}
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "reproduction_passed": result["reproduction_passed"],
                "training_side_passed": result["training_side_passed"],
                "heldout_evaluation_executed": result[
                    "heldout_evaluation_executed"
                ],
                "all_gates_passed": result["all_gates_passed"],
                "mean_rank_correlation": summary.get("mean_rank_correlation"),
                "critic_gain_over_shared": summary.get(
                    "critic_selected_mean_gain_over_shared"
                ),
                "actor_continuous_gain_over_shared": summary.get(
                    "actor_continuous_mean_gain_over_shared"
                ),
                "actor_residual_span": summary.get("actor_residual_span"),
                "failed_training_gates": [
                    name
                    for name, value in result["training_side_gates"].items()
                    if not value
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

