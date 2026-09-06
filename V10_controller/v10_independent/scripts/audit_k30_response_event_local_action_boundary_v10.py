"""Run the approved zero-update local response-event action-boundary diagnostic."""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_ability_axis_heldout_generalization_v10 as ability  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_continuous_response_time_interpolation_v10 as interpolation  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)
from v10_candidates.continuous_task_first import (  # noqa: E402
    MeasuredTaskModeSupervisor,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousOrderedHistory,
    ContinuousTaskFirstSAC,
    qualified_block_therapeutic_reward,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_RESPONSE_EVENT_LOCAL_ACTION_BOUNDARY_CONTRACT.md"
SOURCE_REPORT = ROOT / "reports" / "E1_K30_CONTINUOUS_RESPONSE_TIME_INTERPOLATION.json"
SOURCE_CHECKPOINT = ROOT / "reports" / "E1_K30_CONTINUOUS_RESPONSE_TIME_INTERPOLATION.checkpoint.pt"
PREFIX = ROOT / "reports" / "E0_K30_RESPONSE_EVENT_LOCAL_ACTION_BOUNDARY"
REPORT = PREFIX.with_suffix(".json")
MANIFEST = PREFIX.with_suffix(".manifest.json")
PHYSICAL_NPZ = PREFIX.with_suffix(".physical_trace.npz")
PHYSICAL_JSONL = PREFIX.with_suffix(".physical_trace.jsonl.gz")
DECISION_NPZ = PREFIX.with_suffix(".decision_trace.npz")
DECISION_JSONL = PREFIX.with_suffix(".decision_trace.jsonl.gz")
EVENTS_CSV = PREFIX.with_suffix(".events.csv")
EPISODES_CSV = PREFIX.with_suffix(".episodes.csv")
TRAINING_CSV = PREFIX.with_suffix(".training.csv")
INVENTORY = PREFIX.with_suffix(".inventory.json")
ARTIFACTS = (
    REPORT,
    MANIFEST,
    PHYSICAL_NPZ,
    PHYSICAL_JSONL,
    DECISION_NPZ,
    DECISION_JSONL,
    EVENTS_CSV,
    EPISODES_CSV,
    TRAINING_CSV,
    INVENTORY,
)

SOURCE_CHECKPOINT_SHA256 = "ddfd594313f2c8c7df9d8055ff6538f5fe01738722b5aec23e814d90f1e071f0"
ABILITY = 0.50
LOW_RECRUITMENT = 0.50
CONFIRMATION_SECONDS = 0.50
PERIOD_SECONDS = 8.0
EPISODE_SECONDS = 25.0
INITIAL_ERROR_M = 0.080
TOLERANCE_M = 0.020
RECOVERABLE_ERROR_M = 0.050
HISTORY_STEPS = 8
INTERVENTION_DECISIONS = 2
BRANCH_TARGETS: tuple[tuple[str, float | None], ...] = (
    ("actor", None),
    ("residual_0p0", 0.0),
    ("residual_m0p2", -0.2),
    ("residual_m0p4", -0.4),
    ("residual_m0p6", -0.6),
    ("residual_m0p8", -0.8),
)
EXPECTED_PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def intervention_target(
    *, target_residual: float | None, decision_index: int, start_decision: int | None
) -> float | None:
    """Return the approved two-block residual override, if active."""
    if target_residual is None or start_decision is None:
        return None
    if start_decision <= decision_index < start_decision + INTERVENTION_DECISIONS:
        return float(target_residual)
    return None


def _source_specs() -> list[dict[str, Any]]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    rows = source["provenance"]["continuous"]
    specs = [
        {
            "phase_rad": float(row["initial_phase_rad"]),
            "episode_seed": int(row["episode_seed"]),
            "source_sequence_index": int(row["gaze_source_sequence_index"]),
            "source_start_index": int(row["gaze_source_start_index"]),
        }
        for row in rows
    ]
    specs.sort(key=lambda row: row["phase_rad"])
    phases = {round(row["phase_rad"], 12) for row in specs}
    if len(specs) != 4 or phases != {round(value, 12) for value in EXPECTED_PHASES}:
        raise RuntimeError("source report does not contain the exact four-phase mapping")
    return specs


def _initial_center_offset(env: ActionConditionedPatientEnv, phase_rad: float) -> np.ndarray:
    trajectory = env.cfg.trajectory
    radial = np.asarray([np.cos(phase_rad), np.sin(phase_rad)], dtype=np.float64)
    center = np.asarray([trajectory.center_x_m, trajectory.center_y_m], dtype=np.float64)
    target = center + trajectory.radius_m * radial
    return env.arm.inverse_kinematics(center) - env.arm.inverse_kinematics(target)


class _ExactScenarioEnv(gym.Wrapper):
    """Recreate one immutable validation scenario on every reset."""

    def __init__(self, config: Any, spec: dict[str, Any], *, scenario_id: int) -> None:
        self.scenario_spec = dict(spec)
        self.scenario_id = int(scenario_id)
        base = ActionConditionedPatientEnv(
            config,
            response_branch=PatientResponseBranch.CHALLENGE_RESPONSIVE,
            ability=ABILITY,
            low_participation_recruitment_fraction=LOW_RECRUITMENT,
            seed=int(spec["episode_seed"]),
        )
        super().__init__(base)
        self._metadata: dict[str, Any] = {}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if options:
            raise ValueError("exact scenario owns reset options")
        if seed is not None and int(seed) != int(self.scenario_spec["episode_seed"]):
            raise ValueError("reset seed does not match immutable scenario")
        phase = float(self.scenario_spec["phase_rad"])
        episode_seed = int(self.scenario_spec["episode_seed"])
        self.env.configure_episode(
            response_branch=PatientResponseBranch.CHALLENGE_RESPONSIVE,
            ability=ABILITY,
            low_participation_recruitment_fraction=LOW_RECRUITMENT,
            response_confirmation_seconds=CONFIRMATION_SECONDS,
        )
        observation, info = self.env.reset(
            seed=episode_seed,
            options={
                "trajectory_period_seconds": PERIOD_SECONDS,
                "initial_phase_rad": phase,
                "initial_joint_offset_rad": _initial_center_offset(self.env, phase),
                "allowed_gaze_source_indices": set(range(36, 64)),
            },
        )
        actual = (
            int(info["candidate_source_sequence_index"]),
            int(info["candidate_source_start_index"]),
        )
        expected = (
            int(self.scenario_spec["source_sequence_index"]),
            int(self.scenario_spec["source_start_index"]),
        )
        if actual != expected:
            raise RuntimeError(f"immutable gaze mapping mismatch: {actual} != {expected}")
        self._metadata = {
            "training_scenario_id": self.scenario_id,
            "training_scenario_group_id": self.scenario_id,
            "training_schedule_epoch": 0,
            "training_episode_index": 0,
            "training_declared_scenario_seed": episode_seed,
            "training_episode_seed": episode_seed,
            "training_response_branch": PatientResponseBranch.CHALLENGE_RESPONSIVE.value,
            "training_declared_initial_tracking_error_m": INITIAL_ERROR_M,
            "training_gaze_source_sequence_index": actual[0],
            "training_gaze_source_start_index": actual[1],
            "training_response_confirmation_seconds": CONFIRMATION_SECONDS,
            "episode_initial_ability": ABILITY,
            "initial_phase_rad": phase,
        }
        info.update(self._metadata)
        return observation, info

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info.update(self._metadata)
        return observation, reward, terminated, truncated, info


def _make_env(config: Any, spec: dict[str, Any], *, scenario_id: int):
    base = _ExactScenarioEnv(config, spec, scenario_id=scenario_id)
    repeat = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        base,
        repeat_steps=repeat,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision, repeat
        ),
        record_paper_physical_trace=True,
    )


def _load_learner(config: Any) -> ContinuousTaskFirstSAC:
    if _sha256(SOURCE_CHECKPOINT) != SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError("source checkpoint hash changed")
    checkpoint = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    expected = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "status": "response_time_interpolation_failed",
        "history_steps": HISTORY_STEPS,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"checkpoint {key} mismatch: {checkpoint.get(key)!r} != {value!r}")
    learner = ContinuousTaskFirstSAC(
        13,
        action_contract=ActionContract(config.action_profile),
        seed=interpolation.TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
    )
    state = checkpoint["learner"]
    learner.actor.load_state_dict(state["actor"])
    learner.tracking_critics.load_state_dict(state["tracking_critics"])
    learner.therapeutic_critics.load_state_dict(state["therapeutic_critics"])
    learner.target_tracking_critics.load_state_dict(state["target_tracking_critics"])
    learner.target_therapeutic_critics.load_state_dict(state["target_therapeutic_critics"])
    learner.log_alpha.data.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    if learner.update_count != 608:
        raise RuntimeError("source learner does not contain exactly 608 updates")
    return learner


def _configure_recorder_paths() -> None:
    mechanism.PHYSICAL_NPZ = PHYSICAL_NPZ
    mechanism.PHYSICAL_JSONL = PHYSICAL_JSONL
    mechanism.DECISION_NPZ = DECISION_NPZ
    mechanism.DECISION_JSONL = DECISION_JSONL
    mechanism.EVENTS_CSV = EVENTS_CSV
    mechanism.EPISODES_CSV = EPISODES_CSV
    mechanism.TRAINING_CSV = TRAINING_CSV


PHYSICAL_EXTRA_FIELDS = (
    "target_acceleration_xy_mps2",
    "endpoint_acceleration_xy_mps2",
    "endpoint_acceleration_valid",
    "target_motion_unit_xy",
    "target_correction_unit_xy",
    "task_normal_unit_xy",
    "task_tangent_unit_xy",
    "interaction_force_normal_n",
    "interaction_force_tangent_n",
    "patient_active_force_normal_n",
    "patient_active_force_tangent_n",
    "robot_force_normal_n",
    "robot_force_tangent_n",
    "patient_recruitment_fraction",
    "patient_relative_task_demand",
    "patient_capacity_limited",
    "patient_active_torque_limited",
    "gaze_attention_state",
    "candidate_response_eligible",
    "candidate_response_triggered",
    "candidate_event_baseline_delta_k",
    "candidate_event_baseline_robot_support_n",
    "candidate_response_robot_support_n",
    "candidate_condition_residual_below",
    "candidate_condition_robot_support_below",
    "candidate_condition_tracking_recoverable",
    "candidate_condition_all",
    "candidate_condition_elapsed_seconds",
)

DECISION_EXTRA_FIELDS = (
    "diagnostic_branch",
    "diagnostic_target_residual",
    "diagnostic_intervention_active",
    "diagnostic_actor_selected_normalized",
)


def _extend_recorder(recorder: mechanism.RunRecorder) -> None:
    for key in PHYSICAL_EXTRA_FIELDS:
        recorder.physical_core.setdefault(key, [])
    for key in DECISION_EXTRA_FIELDS:
        recorder.decision_core.setdefault(key, [])


def _mechanical_response_robot_support_n(sample: dict[str, Any]) -> float:
    """Return the exact mechanical support quantity used by patient response."""
    basis = str(sample["mechanical_task_support_basis"])
    if basis == "motion":
        return float(sample["mechanical_robot_motion_support_n"])
    if basis == "correction":
        return float(sample["mechanical_robot_correction_support_n"])
    raise ValueError(f"unknown mechanical task-support basis: {basis!r}")


def _augment_physical_response_fields(row: dict[str, Any]) -> None:
    physical = row.get("paper_physical_trace", [])
    mechanical_support_trace: list[float] = []
    mappings = {
        "candidate_response_eligible": "candidate_response_eligible_trace",
        "candidate_response_triggered": "candidate_response_triggered_trace",
        "candidate_event_baseline_delta_k": "candidate_event_baseline_delta_k_trace",
        "candidate_event_baseline_robot_support_n": "candidate_event_baseline_robot_support_n_trace",
        "candidate_condition_elapsed_seconds": "candidate_condition_elapsed_seconds_trace",
    }
    for index, sample in enumerate(physical):
        for target, source in mappings.items():
            values = row.get(source, [])
            sample[target] = values[index] if index < len(values) else None
        baseline_delta = sample.get("candidate_event_baseline_delta_k")
        baseline_robot = sample.get("candidate_event_baseline_robot_support_n")
        executed = float(np.asarray(sample["executed_delta_k"]).reshape(-1)[0])
        robot_support = _mechanical_response_robot_support_n(sample)
        mechanical_support_trace.append(robot_support)
        sample["candidate_response_robot_support_n"] = robot_support
        tracking_error = float(sample["tracking_error_m"])
        residual_below = baseline_delta is not None and executed < float(baseline_delta)
        robot_below = baseline_robot is not None and robot_support < float(baseline_robot)
        recoverable = tracking_error <= RECOVERABLE_ERROR_M
        sample["candidate_condition_residual_below"] = bool(residual_below)
        sample["candidate_condition_robot_support_below"] = bool(robot_below)
        sample["candidate_condition_tracking_recoverable"] = bool(recoverable)
        sample["candidate_condition_all"] = bool(residual_below and robot_below and recoverable)
    row["candidate_response_robot_support_n_trace"] = mechanical_support_trace


def _prefix_hash(rows: list[dict[str, Any]], stop_decision: int) -> str:
    excluded = {
        "split",
        "episode_index",
        "cell_key",
        "physical_trace_start_row",
        "diagnostic_branch",
        "diagnostic_target_residual",
        "diagnostic_intervention_active",
        "diagnostic_actor_selected_normalized",
    }
    payload = [
        {key: value for key, value in row.items() if key not in excluded}
        for row in rows
        if int(row["decision_index"]) < stop_decision
    ]
    encoded = json.dumps(payload, sort_keys=True, default=_json_default, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _response_time_seconds(trace: list[dict[str, Any]]) -> float | None:
    values = [
        float(value)
        for row in trace
        for value in row.get("candidate_response_time_seconds_trace", [])
        if value is not None
    ]
    return min(values) if values else None


def _window_metrics(trace: list[dict[str, Any]], start_s: float, stop_s: float) -> dict[str, Any]:
    selected = [
        row
        for row in trace
        if float(row["start_time_seconds"]) >= start_s - 1e-12
        and float(row["end_time_seconds"]) <= stop_s + 1e-12
    ]
    duration = max(stop_s - start_s, np.finfo(float).eps)
    qualified = [row for row in selected if row["block_median_tracking_error_m"] <= TOLERANCE_M]
    return {
        "decision_count": len(selected),
        "effective_patient_task_support_n": float(
            sum(row["block_patient_active_task_support_impulse_n_s"] for row in qualified)
            / duration
        ),
        "effective_robot_task_support_n": float(
            sum(row["block_robot_task_support_impulse_n_s"] for row in qualified)
            / duration
        ),
        "effective_patient_positive_power_w": float(
            sum(row["block_patient_active_task_positive_work_j"] for row in qualified)
            / duration
        ),
        "effective_robot_positive_power_w": float(
            sum(row["block_robot_task_positive_work_j"] for row in qualified)
            / duration
        ),
        "qualified_block_fraction": float(len(qualified) / len(selected)) if selected else None,
    }


def _response_metrics(trace: list[dict[str, Any]], start_decision: int) -> dict[str, Any]:
    rows = trace[start_decision : start_decision + INTERVENTION_DECISIONS]
    residual_flags: list[bool] = []
    robot_flags: list[bool] = []
    tracking_flags: list[bool] = []
    joint_flags: list[bool] = []
    elapsed: list[float] = []
    baselines: set[tuple[float, float]] = set()
    for row in rows:
        for residual, robot, error, bdelta, brobot, condition_elapsed in zip(
            row["applied_residual_trace"],
            row["candidate_response_robot_support_n_trace"],
            row["tracking_error_trace_m"],
            row["candidate_event_baseline_delta_k_trace"],
            row["candidate_event_baseline_robot_support_n_trace"],
            row["candidate_condition_elapsed_seconds_trace"],
        ):
            if bdelta is None or brobot is None:
                continue
            c1 = float(residual) < float(bdelta)
            c2 = float(robot) < float(brobot)
            c3 = float(error) <= RECOVERABLE_ERROR_M
            residual_flags.append(c1)
            robot_flags.append(c2)
            tracking_flags.append(c3)
            joint_flags.append(c1 and c2 and c3)
            elapsed.append(float(condition_elapsed))
            baselines.add((float(bdelta), float(brobot)))
    max_run = run = 0
    for value in joint_flags:
        run = run + 1 if value else 0
        max_run = max(max_run, run)
    denominator = max(len(joint_flags), 1)
    return {
        "eligible_sample_count": len(joint_flags),
        "event_baselines": [list(value) for value in sorted(baselines)],
        "residual_below_fraction": float(sum(residual_flags) / denominator),
        "robot_support_below_fraction": float(sum(robot_flags) / denominator),
        "tracking_recoverable_fraction": float(sum(tracking_flags) / denominator),
        "joint_condition_fraction": float(sum(joint_flags) / denominator),
        "longest_joint_condition_seconds": float(max_run * 0.02),
        "maximum_reported_condition_seconds": float(max(elapsed, default=0.0)),
    }


def _run_branch_episode(
    *,
    config: Any,
    learner: ContinuousTaskFirstSAC,
    recorder: mechanism.RunRecorder,
    spec: dict[str, Any],
    phase_index: int,
    episode_index: int,
    branch_label: str,
    target_residual: float | None,
) -> dict[str, Any]:
    env = _make_env(config, spec, scenario_id=phase_index + 1)
    observation, reset_info = env.reset(seed=int(spec["episode_seed"]))
    history = ContinuousOrderedHistory(int(env.observation_space.shape[0]), HISTORY_STEPS)
    history.append(observation, None)
    supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
    contract = ActionContract(config.action_profile)
    current_applied_residual = 0.0
    previous_executed_residual = 0.0
    event_seen = bool(reset_info.get("candidate_response_eligible", False))
    response_triggered = bool(reset_info.get("candidate_response_triggered", False))
    intervention_start: int | None = None
    trace: list[dict[str, Any]] = []
    raw_trace: list[dict[str, Any]] = []
    terminated = truncated = False
    cell_key = f"phase={float(spec['phase_rad']):.12f}|candidate={branch_label}"
    try:
        for decision_index in range(decisions_per_episode(config)):
            if event_seen and intervention_start is None:
                intervention_start = decision_index
            state = history.snapshot()
            start_observation = np.asarray(observation, dtype=np.float64).copy()
            mode = supervisor.mode
            policy_decision = learner.decide(
                *state,
                mode=mode,
                current_applied_residual=current_applied_residual,
                deterministic=True,
            )
            override_residual = intervention_target(
                target_residual=target_residual,
                decision_index=decision_index,
                start_decision=intervention_start,
            )
            if override_residual is None:
                requested_normalized = float(policy_decision.selected_normalized_target)
                selection_mode = policy_decision.selection_branch
            else:
                requested_normalized = float(
                    contract.residual_to_normalized([override_residual])[0]
                )
                selection_mode = "response_boundary_override"
            next_observation, _, terminated, truncated, info = env.step(
                np.asarray([requested_normalized], dtype=np.float32)
            )
            if np.any(np.asarray(info.get("macro_candidate_response_eligible", []), dtype=bool)):
                event_seen = True
            if np.any(np.asarray(info.get("macro_candidate_response_triggered", []), dtype=bool)):
                response_triggered = True
            block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=float)
            block_median = float(np.median(block_errors))
            transition = supervisor.observe_completed_block(block_median)
            next_mode = transition.current_mode
            executed_residual = float(np.asarray(info["policy_action"]).reshape(-1)[0])
            therapeutic_reward, reward_components = qualified_block_therapeutic_reward(
                block_median_error_m=block_median,
                patient_support_impulse_n_s=float(info["macro_patient_active_task_support_impulse_n_s"]),
                robot_support_impulse_n_s=float(info["macro_robot_task_support_impulse_n_s"]),
                executed_residual=executed_residual,
                previous_executed_residual=previous_executed_residual,
            )
            next_history = copy.deepcopy(history)
            next_history.append(next_observation, requested_normalized)
            row = mechanism._continuous_trace_row(
                config=config,
                decision_index=decision_index,
                start_observation=start_observation,
                next_observation=next_observation,
                requested_normalized=requested_normalized,
                therapeutic_reward=therapeutic_reward,
                reward_components=reward_components,
                info=info,
                mode=mode,
                next_mode=next_mode,
                selection_mode=selection_mode,
                policy_decision=policy_decision,
            )
            active = override_residual is not None
            row.update(
                {
                    "diagnostic_branch": branch_label,
                    "diagnostic_target_residual": target_residual,
                    "diagnostic_intervention_active": active,
                    "diagnostic_actor_selected_normalized": float(
                        policy_decision.selected_normalized_target
                    ),
                }
            )
            _augment_physical_response_fields(row)
            raw_trace.append(copy.deepcopy(row))
            recorded = recorder.append_decision(
                row,
                split="diagnostic_response_boundary",
                episode_index=episode_index,
                cell_key=cell_key,
            )
            trace.append(recorded)
            observation = next_observation
            history = next_history
            current_applied_residual = executed_residual
            previous_executed_residual = executed_residual
            if terminated or truncated:
                break
    finally:
        env.close()
    if intervention_start is None:
        raise RuntimeError("first gaze event was not observed")
    intervention_start_s = float(trace[intervention_start]["start_time_seconds"])
    intervention_stop_s = float(
        trace[intervention_start + INTERVENTION_DECISIONS - 1]["end_time_seconds"]
    )
    recorder.events.extend(
        [
            {
                "split": "diagnostic_response_boundary",
                "episode_index": episode_index,
                "cell_key": cell_key,
                "decision_index": intervention_start,
                "time_seconds": intervention_start_s,
                "event_type": "diagnostic_intervention_start",
                "event_detail": branch_label,
            },
            {
                "split": "diagnostic_response_boundary",
                "episode_index": episode_index,
                "cell_key": cell_key,
                "decision_index": intervention_start + INTERVENTION_DECISIONS - 1,
                "time_seconds": intervention_stop_s,
                "event_type": "diagnostic_intervention_end",
                "event_detail": branch_label,
            },
        ]
    )
    summary = mechanism._episode_summary(
        episode_index=episode_index,
        reset_info=reset_info,
        trace=trace,
        terminated=terminated,
        truncated=truncated,
    )
    summary["cell_key"] = cell_key
    summary["diagnostic_branch"] = branch_label
    summary["diagnostic_target_residual"] = target_residual
    summary["intervention_start_decision"] = intervention_start
    summary["intervention_start_seconds"] = intervention_start_s
    summary["intervention_stop_seconds"] = intervention_stop_s
    summary["pre_intervention_hash"] = _prefix_hash(raw_trace, intervention_start)
    summary["response_triggered_before_intervention"] = any(
        any(row.get("candidate_response_triggered_trace", []))
        for row in trace[:intervention_start]
    )
    summary["response_condition_during_intervention"] = _response_metrics(
        trace, intervention_start
    )
    summary["candidate_response_time_seconds"] = _response_time_seconds(trace)
    summary["post_intervention_0_1s"] = _window_metrics(
        trace, intervention_start_s, intervention_stop_s
    )
    summary["post_intervention_1_4s"] = _window_metrics(
        trace,
        intervention_stop_s,
        min(intervention_start_s + 4.0, EPISODE_SECONDS),
    )
    summary["decision_trace"] = trace
    summary["outcomes"] = ability._episode_outcomes(summary)
    recorder.episodes.append(mechanism._compact_episode(summary))
    return summary


def _dedupe_response_events(recorder: mechanism.RunRecorder) -> None:
    seen: set[tuple[int, str]] = set()
    filtered = []
    for row in recorder.events:
        key = (int(row["episode_index"]), str(row["event_type"]))
        if row["event_type"] == "patient_response_triggered":
            if key in seen:
                continue
            seen.add(key)
        filtered.append(row)
    recorder.events = filtered


def _same_history_gates(episodes: list[dict[str, Any]]) -> tuple[dict[str, bool], dict[str, Any]]:
    grouped: dict[float, list[dict[str, Any]]] = {}
    for episode in episodes:
        grouped.setdefault(round(float(episode["initial_phase_rad"]), 12), []).append(episode)
    equality = {}
    for phase, rows in grouped.items():
        equality[str(phase)] = {
            "branch_count": len(rows),
            "start_decisions": sorted({row["intervention_start_decision"] for row in rows}),
            "prefix_hashes": sorted({row["pre_intervention_hash"] for row in rows}),
            "baseline_sets": sorted(
                {
                    json.dumps(row["response_condition_during_intervention"]["event_baselines"])
                    for row in rows
                }
            ),
        }
    gates = {
        "four_phases_present": set(grouped) == {round(value, 12) for value in EXPECTED_PHASES},
        "six_branches_per_phase": all(len(rows) == len(BRANCH_TARGETS) for rows in grouped.values()),
        "identical_pre_intervention_history_per_phase": all(
            len(value["prefix_hashes"]) == 1 for value in equality.values()
        ),
        "identical_intervention_start_per_phase": all(
            len(value["start_decisions"]) == 1 for value in equality.values()
        ),
        "identical_event_baseline_per_phase": all(
            len(value["baseline_sets"]) == 1 for value in equality.values()
        ),
        "no_response_before_intervention": all(
            not row["response_triggered_before_intervention"] for row in episodes
        ),
    }
    return gates, equality


def _phase_analysis(episodes: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, bool]]:
    result: dict[str, Any] = {}
    local_controllable = True
    monotonic = True
    therapeutic = True
    for phase in EXPECTED_PHASES:
        rows = [
            row for row in episodes if math.isclose(float(row["initial_phase_rad"]), phase)
        ]
        by_label = {row["diagnostic_branch"]: row for row in rows}
        actor = by_label["actor"]
        candidates = [row for row in rows if row["diagnostic_target_residual"] is not None]
        triggering = [
            row
            for row in candidates
            if row["candidate_response_audit"]["response_triggered"]
            and row["candidate_response_audit"]["recovery_splice_continuity_passed"]
            and row["candidate_response_time_seconds"] is not None
            and float(row["intervention_start_seconds"]) - 1e-12
            <= float(row["candidate_response_time_seconds"])
            <= float(row["intervention_stop_seconds"]) + 1e-12
        ]
        # Triggering is expected to be a suffix as residual targets become more negative.
        ordered = sorted(candidates, key=lambda row: float(row["diagnostic_target_residual"]), reverse=True)
        flags = [row in triggering for row in ordered]
        phase_monotonic = not any(flags[index] and not flags[index + 1] for index in range(len(flags) - 1))
        comparable = [
            row
            for row in rows
            if row["outcomes"]["recovered"] and row["entered_therapy"] and row["finite"]
        ]
        best = max(
            (row["outcomes"]["effective_patient_task_support_n"] for row in comparable),
            default=None,
        )
        actor_value = actor["outcomes"]["effective_patient_task_support_n"]
        beneficial = [
            row
            for row in triggering
            if row["outcomes"]["recovered"]
            and row["entered_therapy"]
            and row["outcomes"]["effective_patient_task_support_n"] >= actor_value
        ]
        phase_controllable = bool(triggering)
        phase_therapeutic = bool(beneficial)
        local_controllable &= phase_controllable
        monotonic &= phase_monotonic
        therapeutic &= phase_therapeutic
        result[str(phase)] = {
            "actor_response_triggered": actor["candidate_response_audit"]["response_triggered"],
            "actor_effective_patient_task_support_n": actor_value,
            "measured_best_effective_patient_task_support_n": best,
            "actor_regret_n": None if best is None else float(best - actor_value),
            "actor_exact_best": best is not None and math.isclose(actor_value, best, rel_tol=0.0, abs_tol=0.0),
            "triggering_candidates": [row["diagnostic_branch"] for row in triggering],
            "therapeutically_noninferior_triggering_candidates": [
                row["diagnostic_branch"] for row in beneficial
            ],
            "trigger_set_monotonic": phase_monotonic,
            "branches": [
                {
                    "diagnostic_branch": row["diagnostic_branch"],
                    "target_residual": row["diagnostic_target_residual"],
                    "response_triggered": row["candidate_response_audit"]["response_triggered"],
                    "response_time_seconds": row["candidate_response_time_seconds"],
                    "response_condition": row["response_condition_during_intervention"],
                    "outcomes": row["outcomes"],
                    "post_intervention_0_1s": row["post_intervention_0_1s"],
                    "post_intervention_1_4s": row["post_intervention_1_4s"],
                }
                for row in rows
            ],
        }
    gates = {
        "all_phases_have_triggering_candidate": local_controllable,
        "all_phases_have_patient_noninferior_triggering_candidate": therapeutic,
        "trigger_boundary_monotonic_in_all_phases": monotonic,
    }
    assert_patient_specific_primary_gates(gates)
    return result, gates


def preflight(config: Any) -> dict[str, Any]:
    learner = _load_learner(config)
    specs = _source_specs()
    contract = ActionContract(config.action_profile)
    normalized = [
        float(contract.residual_to_normalized([target])[0])
        for _, target in BRANCH_TARGETS
        if target is not None
    ]
    gates = {
        "contract_exists": CONTRACT.exists(),
        "source_report_exists": SOURCE_REPORT.exists(),
        "source_checkpoint_hash_matches": _sha256(SOURCE_CHECKPOINT) == SOURCE_CHECKPOINT_SHA256,
        "checkpoint_has_608_updates": learner.update_count == 608,
        "configuration_matches": CONFIGURATION_REVISION == "V10-R20260807-04",
        "observation_contract_matches": OBSERVATION_CONTRACT_VERSION == "1.0-immediate-task-frame-observable",
        "action_contract_matches": ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated",
        "four_exact_sources": len(specs) == 4,
        "five_targets_inside_action_contract": all(-1.0 <= value <= 1.0 for value in normalized),
        "formal_artifacts_absent": not any(path.exists() for path in ARTIFACTS),
    }
    return {"gates": gates, "all_passed": all(gates.values()), "source_specs": specs}


def smoke(config: Any, learner: ContinuousTaskFirstSAC, spec: dict[str, Any]) -> dict[str, Any]:
    temp_root = ROOT / "tmp"
    temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="response_boundary_", dir=temp_root) as folder:
        recorder = mechanism.RunRecorder(root=Path(folder))
        _extend_recorder(recorder)
        episodes = []
        try:
            for index, (label, target) in enumerate((BRANCH_TARGETS[0], BRANCH_TARGETS[-1])):
                episodes.append(
                    _run_branch_episode(
                        config=config,
                        learner=learner,
                        recorder=recorder,
                        spec=spec,
                        phase_index=0,
                        episode_index=index,
                        branch_label=label,
                        target_residual=target,
                    )
                )
            recorder.training.append({"network_updates": 0, "replay_writes": 0})
            _dedupe_response_events(recorder)
        finally:
            recorder.close()
        gates, _ = _same_history_gates(episodes)
        fields = set(np.load(recorder.physical_npz, allow_pickle=True).files)
        smoke_gates = {
            "two_complete_sessions": len(episodes) == 2 and all(row["decision_count"] == 50 for row in episodes),
            "same_history": gates["identical_pre_intervention_history_per_phase"],
            "same_event_baseline": gates["identical_event_baseline_per_phase"],
            "intervention_starts_after_event": gates["no_response_before_intervention"],
            "response_fields_in_physical_npz": set(PHYSICAL_EXTRA_FIELDS).issubset(fields),
            "zero_updates": learner.update_count == 608,
        }
        return {"gates": smoke_gates, "all_passed": all(smoke_gates.values())}


def _inventory(paths: Iterable[Path], counts: dict[str, int]) -> None:
    _write_json(
        INVENTORY,
        {
            "counts": counts,
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for path in paths
                if path.exists()
            ],
        },
    )


def run() -> dict[str, Any]:
    torch.set_num_threads(1)
    config = k30._temporary_k30_config()
    check = preflight(config)
    if not check["all_passed"]:
        raise RuntimeError(f"preflight failed: {check['gates']}")
    learner = _load_learner(config)
    smoke_result = smoke(config, learner, check["source_specs"][0])
    if not smoke_result["all_passed"]:
        raise RuntimeError(f"smoke failed: {smoke_result['gates']}")
    _configure_recorder_paths()
    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
        "network_updates_before": learner.update_count,
        "branch_targets": list(BRANCH_TARGETS),
        "source_specs": check["source_specs"],
        "preflight": check,
        "smoke": smoke_result,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    _write_json(MANIFEST, manifest)
    recorder = mechanism.RunRecorder()
    _extend_recorder(recorder)
    episodes: list[dict[str, Any]] = []
    started = time.perf_counter()
    report: dict[str, Any]
    try:
        episode_index = 0
        for phase_index, spec in enumerate(check["source_specs"]):
            for label, target in BRANCH_TARGETS:
                episodes.append(
                    _run_branch_episode(
                        config=config,
                        learner=learner,
                        recorder=recorder,
                        spec=spec,
                        phase_index=phase_index,
                        episode_index=episode_index,
                        branch_label=label,
                        target_residual=target,
                    )
                )
                episode_index += 1
        recorder.training.append(
            {
                "network_updates_before": 608,
                "network_updates_after": learner.update_count,
                "network_updates": 0,
                "replay_writes": 0,
            }
        )
        same_history, equality = _same_history_gates(episodes)
        integrity = {
            **same_history,
            "exact_episode_count": len(episodes) == 24,
            "exact_decision_count": sum(row["decision_count"] for row in episodes) == 1200,
            "exact_physical_sample_count": sum(row["physical_step_count"] for row in episodes) == 30000,
            "all_sessions_complete_finite": all(row["completed_by_time_limit"] and row["finite"] for row in episodes),
            "zero_robot_force_limits": all(row["robot_force_limit_count"] == 0 for row in episodes),
            "zero_network_updates": learner.update_count == 608,
            "all_sessions_enter_therapy": all(row["entered_therapy"] for row in episodes),
        }
        assert_patient_specific_primary_gates(integrity)
        phase_results, scientific = _phase_analysis(episodes)
        all_integrity = all(integrity.values())
        all_scientific = all(scientific.values())
        if not all_integrity:
            status = "stopped_integrity_failure"
        elif not scientific["all_phases_have_triggering_candidate"]:
            status = "local_response_uncontrollable"
        elif not scientific["all_phases_have_patient_noninferior_triggering_candidate"]:
            status = "trigger_without_therapeutic_benefit"
        elif not scientific["trigger_boundary_monotonic_in_all_phases"]:
            status = "nonmonotonic_local_response_boundary"
        else:
            status = "local_boundary_learnable"
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "scope": "zero-update same-history local response-event action boundary diagnostic",
            "contract": str(CONTRACT.resolve()),
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
            "network_updates": 0,
            "replay_writes": 0,
            "episode_count": len(episodes),
            "decision_count": sum(row["decision_count"] for row in episodes),
            "physical_sample_count": sum(row["physical_step_count"] for row in episodes),
            "preflight": check,
            "smoke": smoke_result,
            "same_history": equality,
            "integrity_gates": integrity,
            "scientific_gates": scientific,
            "all_integrity_gates_passed": all_integrity,
            "all_scientific_gates_passed": all_scientific,
            "all_gates_passed": all_integrity and all_scientific,
            "actor_exact_best_count": sum(
                bool(row["actor_exact_best"]) for row in phase_results.values()
            ),
            "phase_results": phase_results,
            "episodes": [mechanism._compact_episode(row) for row in episodes],
            "runtime_seconds": float(time.perf_counter() - started),
            "model_retained": False,
        }
        _write_json(REPORT, report)
        _dedupe_response_events(recorder)
    except Exception as exc:
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": "failed_runner_or_integrity_exception",
            "error": f"{type(exc).__name__}: {exc}",
            "network_updates": 0,
            "completed_episode_count": len(episodes),
            "runtime_seconds": float(time.perf_counter() - started),
        }
        _write_json(REPORT, report)
        raise
    finally:
        recorder.close()
        manifest.update(
            {
                "status": report["status"],
                "finished_at": datetime.now().astimezone().isoformat(),
                "network_updates_after": learner.update_count,
                "completed_episode_count": len(episodes),
            }
        )
        _write_json(MANIFEST, manifest)
        _inventory(
            [
                REPORT,
                MANIFEST,
                PHYSICAL_NPZ,
                PHYSICAL_JSONL,
                DECISION_NPZ,
                DECISION_JSONL,
                EVENTS_CSV,
                EPISODES_CSV,
                TRAINING_CSV,
            ],
            {
                "episodes": len(episodes),
                "decisions": recorder.decision_count,
                "physical_samples": recorder.physical_count,
                "network_updates": 0,
            },
        )
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "status": report["status"],
                "all_gates_passed": report.get("all_gates_passed", False),
                "scientific_gates": report.get("scientific_gates"),
            },
            indent=2,
        )
    )
    return 0 if report.get("all_gates_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
