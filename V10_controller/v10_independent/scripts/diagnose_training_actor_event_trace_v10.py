"""Trace the recovered Actor around paired gaze-response events on train data."""

from __future__ import annotations

import argparse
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

import audit_balanced_two_epoch_policy_history_v10 as corrected_audit  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
import train_balanced_complete_episode_recurrent_sac_v10 as balanced_sac  # noqa: E402
import train_balanced_two_epoch_reduced_entropy_sac_v10 as historical_run  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONTRACT = ROOT / "docs" / "V10_TRAINING_ACTOR_EVENT_TRACE_DIAGNOSTIC_CONTRACT.md"
PRIOR_REPORT = ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_POLICY_HISTORY_CORRECTED_AUDIT.json"
PHASE0_REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.json"
PHASE0_DATASET = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.npz"
EPOCH1_DATASET = ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_REDUCED_ENTROPY_SAC_EPOCH1.npz"
REPORT = ROOT / "reports" / "E1_TRAINING_ACTOR_EVENT_TRACE_DIAGNOSTIC.json"
TRACE_DATASET = ROOT / "reports" / "E1_TRAINING_ACTOR_EVENT_TRACE_DIAGNOSTIC.npz"
CONFIG = ROOT / "configs" / "v10_default.yaml"
TASK_GROUPS = (3001, 3007)
STATE_CODES = {"normal": 0, "mild": 1, "severe": 2}
PRE_RESPONSE_TOLERANCE = 1e-7


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _provenance(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        row[name]
        for name in (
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
    )


def _prior_integrity(prior: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for raw_path, expected in prior["source_hashes"].items():
        path = Path(raw_path)
        actual = _sha256(path) if path.exists() else None
        rows.append(
            {"path": str(path), "expected_sha256": expected, "actual_sha256": actual, "exact": actual == expected}
        )
    return {
        "source_rows": rows,
        "all_source_hashes_exact": all(row["exact"] for row in rows),
        "prior_reproduction_passed": bool(prior["reproduction_passed"]),
    }


def _episode_trace(
    config: V10EnvConfig,
    learner: Any,
    *,
    scenarios: tuple[Any, ...],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    selector = pilot._LearnedSelector(learner)
    repeat_steps = decision_repeat_steps(config)
    decision_interval = repeat_steps * config.outer_dt
    episode_rows: list[dict[str, Any]] = []
    trace_names = (
        "time_s",
        "gaze_relative_error",
        "gaze_motor_filtered_relative_error",
        "gaze_state_code",
        "gaze_onset",
        "gaze_recovery",
        "tracking_error_m",
        "tracking_error_rate_mps",
        "patient_task_support_n",
        "robot_task_support_n",
        "robot_force_n",
        "commanded_residual",
        "executed_residual",
        "decision_time_s",
        "decision_observations",
        "decision_commanded_normalized",
        "decision_commanded_residual",
    )
    traces: dict[str, list[np.ndarray]] = {name: [] for name in trace_names}
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=pilot.TRAIN_SCHEDULER_SEED if episode_index == 0 else None
            )
            selector.reset()
            physical: dict[str, list[Any]] = {
                name: []
                for name in trace_names
                if name not in {
                    "decision_time_s",
                    "decision_observations",
                    "decision_commanded_normalized",
                    "decision_commanded_residual",
                }
            }
            decision_time: list[float] = []
            decision_observation: list[np.ndarray] = []
            decision_normalized: list[np.ndarray] = []
            decision_residual: list[np.ndarray] = []
            macro_rewards: list[float] = []
            terminated = False
            truncated = False
            numerical_failure_count = 0
            robot_force_limit_count = 0
            info = reset_info
            for decision_index in range(decisions_per_episode(config)):
                action = np.asarray(selector(observation, info), dtype=np.float32)
                residual = env.unwrapped.action_contract.normalized_to_residual(action)
                decision_time.append(decision_index * decision_interval)
                decision_observation.append(np.asarray(observation, dtype=np.float32).copy())
                decision_normalized.append(action.copy())
                decision_residual.append(residual.astype(np.float32))
                macro_reward = 0.0
                micro_discount = 1.0
                for _ in range(repeat_steps):
                    observation, reward, terminated, truncated, info = env.step(action)
                    macro_reward += micro_discount * float(reward)
                    micro_discount *= config.reward_discount_gamma
                    state = str(info["gaze_attention_state"])
                    if state not in STATE_CODES:
                        raise RuntimeError(f"unknown gaze state: {state}")
                    raw = info["raw_observation"]
                    physical["time_s"].append(float(info["time_seconds"]))
                    physical["gaze_relative_error"].append(float(info["gaze_motor_input_relative_error"]))
                    physical["gaze_motor_filtered_relative_error"].append(float(info["gaze_motor_filtered_relative_error"]))
                    physical["gaze_state_code"].append(STATE_CODES[state])
                    physical["gaze_onset"].append(bool(info["gaze_deviation_event_onset"]))
                    physical["gaze_recovery"].append(bool(info["gaze_deviation_event_recovery"]))
                    physical["tracking_error_m"].append(float(raw["e_current_m"]))
                    physical["tracking_error_rate_mps"].append(float(raw["e_rate_mps"]))
                    physical["patient_task_support_n"].append(float(info["patient_task_support_n"]))
                    physical["robot_task_support_n"].append(float(info["robot_task_support_n"]))
                    physical["robot_force_n"].append(float(np.linalg.norm(info["robot_command_force_n"])))
                    physical["commanded_residual"].append(float(residual[0]))
                    physical["executed_residual"].append(float(np.asarray(info["policy_action"])[0]))
                    numerical_failure_count += int(bool(terminated))
                    robot_force_limit_count += int(bool(info["robot_force_limited"]))
                    if terminated or truncated:
                        break
                macro_rewards.append(macro_reward)
                if terminated or truncated:
                    break
            arrays = {
                name: np.asarray(values, dtype=np.float32 if name != "gaze_state_code" else np.int8)
                for name, values in physical.items()
            }
            arrays.update(
                {
                    "decision_time_s": np.asarray(decision_time, dtype=np.float32),
                    "decision_observations": np.asarray(decision_observation, dtype=np.float32),
                    "decision_commanded_normalized": np.asarray(decision_normalized, dtype=np.float32),
                    "decision_commanded_residual": np.asarray(decision_residual, dtype=np.float32).reshape(-1),
                }
            )
            for name, values in arrays.items():
                traces[name].append(values)
            errors = arrays["tracking_error_m"].astype(np.float64)
            force = arrays["robot_force_n"].astype(np.float64)
            onset_indices = np.flatnonzero(arrays["gaze_onset"])
            recovery_indices = np.flatnonzero(arrays["gaze_recovery"])
            onset_time = None if len(onset_indices) == 0 else float(arrays["time_s"][onset_indices[0]])
            response_time = info.get("candidate_response_time_seconds")
            first_after = None
            baseline_action = None
            probe_action = None
            probe_delta = None
            if onset_time is not None and len(decision_time) > 0:
                first_after_index = int(np.searchsorted(decision_time, onset_time, side="left"))
                first_after_index = min(first_after_index, len(decision_residual) - 1)
                baseline_index = max(0, first_after_index - 1)
                baseline_action = float(decision_residual[baseline_index][0])
                probe_action = float(decision_residual[first_after_index][0])
                probe_delta = probe_action - baseline_action
                first_after = float(decision_time[first_after_index])
            episode_rows.append(
                {
                    "episode_index": episode_index,
                    "scenario_id": int(reset_info["training_scenario_id"]),
                    "scenario_group_id": int(reset_info["training_scenario_group_id"]),
                    "schedule_epoch": int(reset_info["training_schedule_epoch"]),
                    "declared_scenario_seed": int(reset_info["training_declared_scenario_seed"]),
                    "episode_seed": int(reset_info["training_episode_seed"]),
                    "gaze_source_sequence_index": int(reset_info["training_gaze_source_sequence_index"]),
                    "gaze_source_start_index": int(reset_info["training_gaze_source_start_index"]),
                    "ability": float(reset_info["episode_initial_ability"]),
                    "response_branch": str(reset_info["training_response_branch"]),
                    "initial_phase_rad": float(reset_info["initial_phase_rad"]),
                    "trajectory_period_seconds": float(reset_info["trajectory_period_seconds"]),
                    "decision_count": len(decision_time),
                    "physical_step_count": len(arrays["time_s"]),
                    "episode_return": float(np.sum(macro_rewards, dtype=np.float64)),
                    "event_onset_time_seconds": onset_time,
                    "event_recovery_time_seconds": None if len(recovery_indices) == 0 else float(arrays["time_s"][recovery_indices[0]]),
                    "candidate_response_triggered": bool(info["candidate_response_triggered"]),
                    "candidate_response_time_seconds": response_time,
                    "pre_onset_residual": baseline_action,
                    "first_post_onset_residual": probe_action,
                    "post_onset_probe_delta": probe_delta,
                    "mean_tracking_error_m": float(np.mean(errors)),
                    "time_above_20mm_seconds": float(np.sum(errors > 0.02) * config.outer_dt),
                    "time_above_50mm_seconds": float(np.sum(errors > 0.05) * config.outer_dt),
                    "robot_force_impulse_n_s": float(np.sum(force) * config.outer_dt),
                    "mean_patient_task_support_n": float(np.mean(arrays["patient_task_support_n"])),
                    "mean_robot_task_support_n": float(np.mean(arrays["robot_task_support_n"])),
                    "mean_executed_residual": float(np.mean(arrays["executed_residual"])),
                    "action_total_variation": float(np.sum(np.abs(np.diff(decision_residual)))),
                    "all_finite": bool(all(np.all(np.isfinite(values)) for name, values in arrays.items() if name != "gaze_state_code")),
                    "numerical_failure_count": numerical_failure_count,
                    "robot_force_limit_count": robot_force_limit_count,
                    "completed_by_time_limit": bool(truncated and not terminated and len(arrays["time_s"]) == config.max_steps),
                }
            )
    finally:
        env.close()

    stacked: dict[str, np.ndarray] = {}
    for name, values in traces.items():
        try:
            stacked[name] = np.stack(values, axis=0)
        except ValueError as error:
            raise RuntimeError(f"trace lengths are not uniform for {name}") from error
    return episode_rows, stacked


def _pair_summaries(rows: list[dict[str, Any]], traces: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    by_key = {(float(row["ability"]), int(row["scenario_group_id"]), row["response_branch"]): (index, row) for index, row in enumerate(rows)}
    pairs: list[dict[str, Any]] = []
    for ability in pilot.ABILITIES:
        for group_id in TASK_GROUPS:
            responsive_key = (float(ability), group_id, PatientResponseBranch.CHALLENGE_RESPONSIVE.value)
            persistent_key = (float(ability), group_id, PatientResponseBranch.PERSISTENT_LOW.value)
            if responsive_key not in by_key or persistent_key not in by_key:
                raise RuntimeError("responsive/persistent pair is missing")
            responsive_index, responsive = by_key[responsive_key]
            persistent_index, persistent = by_key[persistent_key]
            response_time = responsive["candidate_response_time_seconds"]
            event_time = responsive["event_onset_time_seconds"]
            anchor_time = response_time if response_time is not None else event_time
            anchor_type = "responsive_response" if response_time is not None else "event_onset_no_responsive_recovery"
            decision_times = traces["decision_time_s"][responsive_index]
            pre_mask = (
                decision_times < float(anchor_time)
                if anchor_time is not None
                else np.ones_like(decision_times, dtype=bool)
            )
            post_mask = (
                decision_times >= float(anchor_time)
                if anchor_time is not None
                else np.zeros_like(decision_times, dtype=bool)
            )
            obs_delta = np.max(np.abs(traces["decision_observations"][responsive_index, pre_mask] - traces["decision_observations"][persistent_index, pre_mask])) if np.any(pre_mask) else 0.0
            action_delta = np.max(np.abs(traces["decision_commanded_residual"][responsive_index, pre_mask] - traces["decision_commanded_residual"][persistent_index, pre_mask])) if np.any(pre_mask) else 0.0
            persistent_post = traces["decision_commanded_residual"][persistent_index, post_mask]
            responsive_post = traces["decision_commanded_residual"][responsive_index, post_mask]
            persistent_time_mask = (
                traces["time_s"][persistent_index] >= float(anchor_time)
                if anchor_time is not None
                else np.zeros_like(traces["time_s"][persistent_index], dtype=bool)
            )
            responsive_time_mask = (
                traces["time_s"][responsive_index] >= float(anchor_time)
                if anchor_time is not None
                else np.zeros_like(traces["time_s"][responsive_index], dtype=bool)
            )

            def mean_or_none(values: np.ndarray) -> float | None:
                return None if len(values) == 0 else float(np.mean(values))

            pairs.append(
                {
                    "ability": float(ability),
                    "scenario_group_id": group_id,
                    "responsive_scenario_id": responsive["scenario_id"],
                    "persistent_scenario_id": persistent["scenario_id"],
                    "event_onset_time_seconds": responsive["event_onset_time_seconds"],
                    "responsive_response_time_seconds": response_time,
                    "persistent_response_time_seconds": persistent["candidate_response_time_seconds"],
                    "comparison_anchor_time_seconds": anchor_time,
                    "comparison_anchor_type": anchor_type,
                    "pre_response_max_observation_difference": float(obs_delta),
                    "pre_response_max_action_difference": float(action_delta),
                    "responsive_post_anchor_mean_residual": mean_or_none(responsive_post),
                    "persistent_post_anchor_mean_residual": mean_or_none(persistent_post),
                    "persistent_minus_responsive_post_anchor_residual": (
                        None
                        if len(responsive_post) == 0 or len(persistent_post) == 0
                        else float(np.mean(persistent_post) - np.mean(responsive_post))
                    ),
                    "responsive_post_anchor_mean_gaze_error": mean_or_none(traces["gaze_relative_error"][responsive_index, responsive_time_mask]),
                    "persistent_post_anchor_mean_gaze_error": mean_or_none(traces["gaze_relative_error"][persistent_index, persistent_time_mask]),
                    "persistent_minus_responsive_post_anchor_gaze_error": (
                        None
                        if not np.any(responsive_time_mask) or not np.any(persistent_time_mask)
                        else float(np.mean(traces["gaze_relative_error"][persistent_index, persistent_time_mask]) - np.mean(traces["gaze_relative_error"][responsive_index, responsive_time_mask]))
                    ),
                    "responsive_post_anchor_mean_tracking_error_m": mean_or_none(traces["tracking_error_m"][responsive_index, responsive_time_mask]),
                    "persistent_post_anchor_mean_tracking_error_m": mean_or_none(traces["tracking_error_m"][persistent_index, persistent_time_mask]),
                    "persistent_minus_responsive_post_anchor_tracking_error_m": (
                        None
                        if not np.any(responsive_time_mask) or not np.any(persistent_time_mask)
                        else float(np.mean(traces["tracking_error_m"][persistent_index, persistent_time_mask]) - np.mean(traces["tracking_error_m"][responsive_index, responsive_time_mask]))
                    ),
                    "responsive_recovered": bool(responsive["candidate_response_triggered"]),
                    "persistent_recovered": bool(persistent["candidate_response_triggered"]),
                }
            )
    return pairs


def _run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists() or TRACE_DATASET.exists():
        raise FileExistsError("event trace artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    prior = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
    prior_integrity = _prior_integrity(prior)
    if not (prior_integrity["all_source_hashes_exact"] and prior_integrity["prior_reproduction_passed"]):
        raise RuntimeError("exact Actor recovery inputs are not intact")
    historical = json.loads(corrected_audit.HISTORICAL_REPORT.read_text(encoding="utf-8"))
    epoch1_arrays = dict(np.load(corrected_audit.EPOCH1_DATASET, allow_pickle=False))
    learner, recovery = corrected_audit._recover(config, epoch1_arrays, historical)
    expected_state = prior["recovery"]["recovered_learner_state_sha256"]
    recovery_exact = bool(
        not recovery["recovery_stopped_after_phase0"]
        and recovery["epoch1_action_replay"]["all_actions_bitwise_exact"]
        and recovery["historical_reproduction"]["all_scalars_exact"]
        and recovery["historical_reproduction"]["all_sampling_exact"]
        and recovery["recovered_learner_state_sha256"] == expected_state
    )
    if not recovery_exact:
        raise RuntimeError("Actor recovery is not exact")
    scenarios = tuple(scenario for scenario in pilot._training_scenarios() if scenario.group_id in TASK_GROUPS)
    rows, traces = _episode_trace(config, learner, scenarios=scenarios)
    phase0 = json.loads(PHASE0_REPORT.read_text(encoding="utf-8"))
    phase0_by_id = {int(row["scenario_id"]): row for row in phase0["episodes"]}
    provenance_rows = [
        {"scenario_id": row["scenario_id"], "exact": _provenance(row) == _provenance(phase0_by_id[row["scenario_id"]])}
        for row in rows
    ]
    pairs = _pair_summaries(rows, traces)
    np.savez_compressed(TRACE_DATASET, **traces)
    integrity_gates = {
        "exact_actor_recovery": recovery_exact,
        "exact_18_scenarios": len(rows) == 18,
        "exact_two_task_groups": {row["scenario_group_id"] for row in rows} == set(TASK_GROUPS),
        "exact_phase0_provenance": all(row["exact"] for row in provenance_rows),
        "all_episodes_complete": all(row["decision_count"] == 50 and row["physical_step_count"] == 1250 and row["completed_by_time_limit"] for row in rows),
        "all_episodes_finite": all(row["all_finite"] for row in rows),
        "zero_robot_force_limits": all(row["robot_force_limit_count"] == 0 for row in rows),
        "six_paired_response_cases": len(pairs) == 6,
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "training-split recovered Actor event-aligned mechanism diagnostic",
        "contract": str(CONTRACT.resolve()),
        "task_groups": list(TASK_GROUPS),
        "network_updates": 0,
        "model_retained": False,
        "prior_integrity": prior_integrity,
        "recovery_exact": recovery_exact,
        "recovered_learner_state_sha256": recovery["recovered_learner_state_sha256"],
        "episode_rows": rows,
        "paired_response_rows": pairs,
        "provenance_rows": provenance_rows,
        "trace_dataset": str(TRACE_DATASET.resolve()),
        "trace_dataset_sha256": _sha256(TRACE_DATASET),
        "integrity_gates": integrity_gates,
        "all_integrity_gates_passed": bool(all(integrity_gates.values())),
        "behavioral_promotion_gate": False,
        "training_authorized": False,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path, CONTRACT, PRIOR_REPORT, corrected_audit.HISTORICAL_REPORT,
                corrected_audit.EPOCH1_DATASET, PHASE0_REPORT, PHASE0_DATASET,
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def preflight(config_path: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    prior = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
    integrity = _prior_integrity(prior)
    scenarios = tuple(scenario for scenario in pilot._training_scenarios() if scenario.group_id in TASK_GROUPS)
    return {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_profile": config.observation_profile,
        "task_groups": list(TASK_GROUPS),
        "scenario_count": len(scenarios),
        "patient_case_count": len({(scenario.ability, scenario.response_branch) for scenario in scenarios}),
        "prior_source_hashes_exact": integrity["all_source_hashes_exact"],
        "prior_reproduction_passed": integrity["prior_reproduction_passed"],
        "report_absent": not REPORT.exists(),
        "trace_absent": not TRACE_DATASET.exists(),
        "network_updates": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    result = preflight(args.config.resolve()) if args.preflight else _run(args.config.resolve())
    print(json.dumps(result if args.preflight else {"report": str(REPORT), "trace_dataset": str(TRACE_DATASET), "all_integrity_gates_passed": result["all_integrity_gates_passed"], "pair_count": len(result["paired_response_rows"]), "network_updates": result["network_updates"]}, indent=2, ensure_ascii=True))
    if args.preflight:
        return 0 if all((result["scenario_count"] == 18, result["patient_case_count"] == 9, result["prior_source_hashes_exact"], result["prior_reproduction_passed"], result["report_absent"], result["trace_absent"])) else 2
    return 0 if result["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
