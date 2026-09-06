"""Run the approved zero-update rotational-symmetry attribution preflight."""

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

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_k30_response_event_local_action_boundary_v10 as boundary  # noqa: E402
import train_k30_continuous_ability_axis_heldout_generalization_v10 as ability  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract, ImpedanceParameters  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.continuous_task_first import (  # noqa: E402
    MeasuredTaskModeSupervisor,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    qualified_block_therapeutic_reward,
)
from v10_env.dynamics import PlanarTwoLinkArm  # noqa: E402
from v10_env.impedance import compute_impedance_wrench  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_ROTATIONAL_SYMMETRY_ATTRIBUTION_PREFLIGHT_CONTRACT.md"
PREFIX = ROOT / "reports" / "E0_K30_ROTATIONAL_SYMMETRY_ATTRIBUTION_PREFLIGHT"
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

ABILITY = 0.50
LOW_RECRUITMENT = 0.50
CONFIRMATION_SECONDS = 0.50
PERIOD_SECONDS = 8.0
EPISODE_SECONDS = 25.0
INITIAL_ERROR_M = 0.080
TOLERANCE_M = 0.020
RECOVERABLE_ERROR_M = 0.050
PHYSICAL_SEED = 7098076654507995185
GAZE_SOURCE = 61
GAZE_START = 2260
INTERVENTION_DECISIONS = 2
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
TARGETS = (-0.2, -0.4, -0.6, -0.8)

PHYSICAL_EXTRA_FIELDS = tuple(
    dict.fromkeys(
        (
            *boundary.PHYSICAL_EXTRA_FIELDS,
            "trajectory_phase_rad",
            "gaze_source_sample_index",
            "gaze_source_start_index",
            "patient_goal_joint_torque_n_m",
            "patient_active_joint_torque_n_m",
            "patient_passive_joint_torque_n_m",
            "reconstructed_joint_position_rad",
            "reconstructed_joint_velocity_rad_s",
            "jacobian_condition_number",
        )
    )
)
DECISION_EXTRA_FIELDS = (
    "diagnostic_branch",
    "diagnostic_target_residual",
    "diagnostic_intervention_active",
)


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


def fixed_residual_target(
    *, target_residual: float, decision_index: int, start_decision: int | None
) -> float:
    if start_decision is None:
        return 0.0
    if start_decision <= decision_index < start_decision + INTERVENTION_DECISIONS:
        return float(target_residual)
    return 0.0


def _rotation(angle: float) -> np.ndarray:
    return np.asarray(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=np.float64,
    )


def algebraic_rotation_check(config: Any) -> dict[str, Any]:
    parameters = ImpedanceParameters(
        k=np.full(2, config.base_k_n_per_m, dtype=np.float64),
        d=np.full(2, config.base_d_n_s_per_m, dtype=np.float64),
        m=np.full(2, config.base_m_kg, dtype=np.float64),
    )
    states = {
        "target_position_m": np.asarray([0.04, -0.01]),
        "endpoint_position_m": np.asarray([0.01, 0.02]),
        "target_velocity_mps": np.asarray([0.06, 0.02]),
        "endpoint_velocity_mps": np.asarray([0.01, -0.01]),
        "target_acceleration_mps2": np.asarray([0.03, -0.04]),
        "endpoint_acceleration_mps2": np.asarray([-0.02, 0.01]),
    }
    baseline = compute_impedance_wrench(
        parameters=parameters,
        include_inertia=True,
        axis_force_limit_n=None,
        **states,
    )
    fields = (
        "position_term_n",
        "damping_term_n",
        "inertia_term_n",
        "pre_limit_n",
        "applied_n",
    )
    errors: dict[str, dict[str, float]] = {}
    for phase in PHASES:
        rotation = _rotation(phase)
        rotated = compute_impedance_wrench(
            parameters=parameters,
            include_inertia=True,
            axis_force_limit_n=None,
            **{key: rotation @ value for key, value in states.items()},
        )
        errors[str(phase)] = {
            field: float(
                np.max(
                    np.abs(
                        np.asarray(getattr(rotated, field))
                        - rotation @ np.asarray(getattr(baseline, field))
                    )
                )
            )
            for field in fields
        }
    maximum = max(value for row in errors.values() for value in row.values())
    return {
        "maximum_absolute_error_n": float(maximum),
        "per_phase_term_errors_n": errors,
        "tolerance_n": 1e-12,
        "passed": bool(maximum <= 1e-12),
    }


def _spec(phase: float) -> dict[str, Any]:
    return {
        "phase_rad": float(phase),
        "episode_seed": PHYSICAL_SEED,
        "source_sequence_index": GAZE_SOURCE,
        "source_start_index": GAZE_START,
    }


def _configure_recorder_paths() -> None:
    mechanism.PHYSICAL_NPZ = PHYSICAL_NPZ
    mechanism.PHYSICAL_JSONL = PHYSICAL_JSONL
    mechanism.DECISION_NPZ = DECISION_NPZ
    mechanism.DECISION_JSONL = DECISION_JSONL
    mechanism.EVENTS_CSV = EVENTS_CSV
    mechanism.EPISODES_CSV = EPISODES_CSV
    mechanism.TRAINING_CSV = TRAINING_CSV


def _extend_recorder(recorder: mechanism.RunRecorder) -> None:
    for key in PHYSICAL_EXTRA_FIELDS:
        recorder.physical_core.setdefault(key, [])
    for key in DECISION_EXTRA_FIELDS:
        recorder.decision_core.setdefault(key, [])


def _augment_kinematics(row: dict[str, Any]) -> None:
    arm = PlanarTwoLinkArm()
    for sample in row.get("paper_physical_trace", []):
        endpoint = np.asarray(sample["endpoint_position_xy_m"], dtype=np.float64)
        velocity = np.asarray(sample["endpoint_velocity_xy_mps"], dtype=np.float64)
        q = arm.inverse_kinematics(endpoint)
        jacobian = arm.jacobian(q)
        qd = np.linalg.lstsq(jacobian, velocity, rcond=1e-5)[0]
        sample["reconstructed_joint_position_rad"] = q.tolist()
        sample["reconstructed_joint_velocity_rad_s"] = qd.tolist()
        sample["jacobian_condition_number"] = float(np.linalg.cond(jacobian))


def _trace_hash(rows: list[dict[str, Any]], keys: tuple[str, ...], stop: int | None = None) -> str:
    selected = rows if stop is None else rows[:stop]
    payload = [{key: row.get(key) for key in keys} for row in selected]
    encoded = json.dumps(payload, sort_keys=True, default=_json_default, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _run_episode(
    *,
    config: Any,
    recorder: mechanism.RunRecorder,
    phase: float,
    target_residual: float,
    episode_index: int,
) -> dict[str, Any]:
    spec = _spec(phase)
    env = boundary._make_env(config, spec, scenario_id=episode_index + 1)
    observation, reset_info = env.reset(seed=PHYSICAL_SEED)
    supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
    contract = ActionContract(config.action_profile)
    previous_executed_residual = 0.0
    event_seen = bool(reset_info.get("candidate_response_eligible", False))
    intervention_start: int | None = None
    trace: list[dict[str, Any]] = []
    raw_trace: list[dict[str, Any]] = []
    terminated = truncated = False
    branch = f"residual_{str(target_residual).replace('-', 'm').replace('.', 'p')}"
    cell_key = f"phase={phase:.12f}|candidate={branch}"
    try:
        for decision_index in range(decisions_per_episode(config)):
            if event_seen and intervention_start is None:
                intervention_start = decision_index
            start_observation = np.asarray(observation, dtype=np.float64).copy()
            mode = supervisor.mode
            requested_residual = fixed_residual_target(
                target_residual=target_residual,
                decision_index=decision_index,
                start_decision=intervention_start,
            )
            requested_normalized = float(
                contract.residual_to_normalized([requested_residual])[0]
            )
            next_observation, _, terminated, truncated, info = env.step(
                np.asarray([requested_normalized], dtype=np.float32)
            )
            if np.any(np.asarray(info.get("macro_candidate_response_eligible", []), dtype=bool)):
                event_seen = True
            block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
            block_median = float(np.median(block_errors))
            transition = supervisor.observe_completed_block(block_median)
            executed_residual = float(np.asarray(info["policy_action"]).reshape(-1)[0])
            reward, components = qualified_block_therapeutic_reward(
                block_median_error_m=block_median,
                patient_support_impulse_n_s=float(
                    info["macro_patient_active_task_support_impulse_n_s"]
                ),
                robot_support_impulse_n_s=float(info["macro_robot_task_support_impulse_n_s"]),
                executed_residual=executed_residual,
                previous_executed_residual=previous_executed_residual,
            )
            row = mechanism._continuous_trace_row(
                config=config,
                decision_index=decision_index,
                start_observation=start_observation,
                next_observation=next_observation,
                requested_normalized=requested_normalized,
                therapeutic_reward=reward,
                reward_components=components,
                info=info,
                mode=mode,
                next_mode=transition.current_mode,
                selection_mode=(
                    "symmetry_intervention"
                    if intervention_start is not None
                    and intervention_start
                    <= decision_index
                    < intervention_start + INTERVENTION_DECISIONS
                    else "fixed_k30"
                ),
                policy_decision=None,
            )
            active = (
                intervention_start is not None
                and intervention_start
                <= decision_index
                < intervention_start + INTERVENTION_DECISIONS
            )
            row.update(
                {
                    "diagnostic_branch": branch,
                    "diagnostic_target_residual": float(target_residual),
                    "diagnostic_intervention_active": bool(active),
                }
            )
            boundary._augment_physical_response_fields(row)
            _augment_kinematics(row)
            raw_trace.append(copy.deepcopy(row))
            trace.append(
                recorder.append_decision(
                    row,
                    split="rotational_symmetry_attribution",
                    episode_index=episode_index,
                    cell_key=cell_key,
                )
            )
            observation = next_observation
            previous_executed_residual = executed_residual
            if terminated or truncated:
                break
    finally:
        env.close()
    if intervention_start is None:
        raise RuntimeError("shared gaze event was not observed")
    intervention_start_s = float(trace[intervention_start]["start_time_seconds"])
    intervention_stop_s = float(
        trace[intervention_start + INTERVENTION_DECISIONS - 1]["end_time_seconds"]
    )
    recorder.events.extend(
        [
            {
                "split": "rotational_symmetry_attribution",
                "episode_index": episode_index,
                "cell_key": cell_key,
                "decision_index": intervention_start,
                "time_seconds": intervention_start_s,
                "event_type": "diagnostic_intervention_start",
                "event_detail": branch,
            },
            {
                "split": "rotational_symmetry_attribution",
                "episode_index": episode_index,
                "cell_key": cell_key,
                "decision_index": intervention_start + INTERVENTION_DECISIONS - 1,
                "time_seconds": intervention_stop_s,
                "event_type": "diagnostic_intervention_end",
                "event_detail": branch,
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
    summary.update(
        {
            "cell_key": cell_key,
            "diagnostic_branch": branch,
            "diagnostic_target_residual": float(target_residual),
            "intervention_start_decision": intervention_start,
            "intervention_start_seconds": intervention_start_s,
            "intervention_stop_seconds": intervention_stop_s,
            "pre_intervention_state_hash": boundary._prefix_hash(raw_trace, intervention_start),
            "pre_intervention_gaze_hash": _trace_hash(
                raw_trace,
                (
                    "gaze_relative_error_trace",
                    "gaze_attention_state_trace",
                    "candidate_response_eligible_trace",
                ),
                intervention_start,
            ),
            "requested_action_hash": _trace_hash(raw_trace, ("requested_delta_k",)),
            "executed_action_hash": _trace_hash(raw_trace, ("executed_delta_k",)),
            "response_condition_during_intervention": boundary._response_metrics(
                trace, intervention_start
            ),
            "candidate_response_time_seconds": boundary._response_time_seconds(trace),
            "decision_trace": trace,
        }
    )
    summary["response_triggered_in_intervention"] = bool(
        summary["candidate_response_audit"]["response_triggered"]
        and summary["candidate_response_audit"]["recovery_splice_continuity_passed"]
        and summary["candidate_response_time_seconds"] is not None
        and intervention_start_s - 1e-12
        <= float(summary["candidate_response_time_seconds"])
        <= intervention_stop_s + 1e-12
    )
    summary["outcomes"] = ability._episode_outcomes(summary)
    recorder.episodes.append(mechanism._compact_episode(summary))
    return summary


def _all_equal(values: list[Any]) -> bool:
    return len({json.dumps(value, sort_keys=True, default=_json_default) for value in values}) == 1


def _analysis(episodes: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, bool], str]:
    phase_results: dict[str, Any] = {}
    trigger_sets: list[list[float]] = []
    for phase in PHASES:
        rows = [row for row in episodes if math.isclose(row["initial_phase_rad"], phase)]
        triggering = sorted(
            row["diagnostic_target_residual"]
            for row in rows
            if row["response_triggered_in_intervention"]
        )
        trigger_sets.append(triggering)
        phase_results[str(phase)] = {
            "triggering_targets": triggering,
            "branches": [
                {
                    "target_residual": row["diagnostic_target_residual"],
                    "response_triggered_in_intervention": row[
                        "response_triggered_in_intervention"
                    ],
                    "response_time_seconds": row["candidate_response_time_seconds"],
                    "response_condition": row["response_condition_during_intervention"],
                    "outcomes": row["outcomes"],
                }
                for row in rows
            ],
        }

    requested_equal = all(
        _all_equal(
            [
                row["requested_action_hash"]
                for row in episodes
                if math.isclose(row["diagnostic_target_residual"], target)
            ]
        )
        for target in TARGETS
    )
    executed_equal = all(
        _all_equal(
            [
                row["executed_action_hash"]
                for row in episodes
                if math.isclose(row["diagnostic_target_residual"], target)
            ]
        )
        for target in TARGETS
    )
    residual_condition_equal = all(
        _all_equal(
            [
                row["response_condition_during_intervention"]["residual_below_fraction"]
                for row in episodes
                if math.isclose(row["diagnostic_target_residual"], target)
            ]
        )
        for target in TARGETS
    )
    all_recoverable = all(
        math.isclose(
            row["response_condition_during_intervention"][
                "tracking_recoverable_fraction"
            ],
            1.0,
        )
        for row in episodes
    )
    support_fractions_vary = any(
        not _all_equal(
            [
                row["response_condition_during_intervention"][
                    "robot_support_below_fraction"
                ]
                for row in episodes
                if math.isclose(row["diagnostic_target_residual"], target)
            ]
        )
        for target in TARGETS
    )
    sets_equal = _all_equal(trigger_sets)
    scientific = {
        "cartesian_impedance_rotation_equivariant": True,
        "trigger_sets_equal_across_four_phases": sets_equal,
        "requested_action_schedules_equal_by_target": requested_equal,
        "executed_action_schedules_equal_by_target": executed_equal,
        "residual_condition_equal_by_target": residual_condition_equal,
        "all_intervention_samples_tracking_recoverable": all_recoverable,
        "robot_support_condition_varies_by_phase": support_fractions_vary,
    }
    if sets_equal:
        status = "rotational_trigger_sets_equal"
    elif requested_equal and executed_equal and residual_condition_equal and all_recoverable and support_fractions_vary:
        status = "phase_dependent_robot_support_response_condition"
    else:
        status = "phase_dependent_recoverability_or_action_execution"
    return phase_results, scientific, status


def preflight(config: Any) -> dict[str, Any]:
    arm = PlanarTwoLinkArm()
    center = np.asarray([config.trajectory.center_x_m, config.trajectory.center_y_m])
    initial_targets = []
    unclipped = []
    for phase in PHASES:
        target = center + config.trajectory.radius_m * np.asarray(
            [math.cos(phase), math.sin(phase)]
        )
        q = arm.inverse_kinematics(target)
        initial_targets.append(target.tolist())
        unclipped.append(
            arm.p.shoulder_range_rad[0] < q[0] < arm.p.shoulder_range_rad[1]
            and arm.p.elbow_range_rad[0] < q[1] < arm.p.elbow_range_rad[1]
        )
    gates = {
        "contract_exists": CONTRACT.exists(),
        "configuration_matches": CONFIGURATION_REVISION == "V10-R20260807-04",
        "observation_contract_matches": OBSERVATION_CONTRACT_VERSION
        == "1.0-immediate-task-frame-observable",
        "action_contract_matches": ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated",
        "k30_parameters_match": math.isclose(config.base_k_n_per_m, 30.0)
        and math.isclose(config.base_d_n_s_per_m, 4.488365792853191)
        and math.isclose(config.base_m_kg, 0.16787856242045548),
        "four_initial_targets_inside_joint_ranges": all(unclipped),
        "all_targets_inside_action_contract": all(
            -1.0
            <= float(ActionContract(config.action_profile).residual_to_normalized([target])[0])
            <= 1.0
            for target in TARGETS
        ),
        "formal_artifacts_absent": not any(path.exists() for path in ARTIFACTS),
    }
    return {
        "gates": gates,
        "all_passed": all(gates.values()),
        "initial_target_positions_m": initial_targets,
    }


def smoke(config: Any) -> dict[str, Any]:
    temp_root = ROOT / "tmp"
    temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rotational_symmetry_", dir=temp_root) as folder:
        recorder = mechanism.RunRecorder(root=Path(folder))
        _extend_recorder(recorder)
        episodes = []
        try:
            for index, phase in enumerate(PHASES[:2]):
                episodes.append(
                    _run_episode(
                        config=config,
                        recorder=recorder,
                        phase=phase,
                        target_residual=-0.6,
                        episode_index=index,
                    )
                )
            recorder.training.append({"network_updates": 0, "replay_writes": 0})
            boundary._dedupe_response_events(recorder)
        finally:
            recorder.close()
        fields = set(np.load(recorder.physical_npz, allow_pickle=True).files)
        gates = {
            "two_complete_sessions": len(episodes) == 2
            and all(row["decision_count"] == 50 for row in episodes),
            "shared_source_mapping": all(
                row["gaze_source_sequence_index"] == GAZE_SOURCE
                and row["gaze_source_start_index"] == GAZE_START
                for row in episodes
            ),
            "same_intervention_boundary": len(
                {row["intervention_start_decision"] for row in episodes}
            )
            == 1,
            "same_pre_event_gaze": len(
                {row["pre_intervention_gaze_hash"] for row in episodes}
            )
            == 1,
            "required_physical_fields_present": set(PHYSICAL_EXTRA_FIELDS).issubset(fields),
            "zero_updates": True,
        }
        return {"gates": gates, "all_passed": all(gates.values())}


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
    algebraic = algebraic_rotation_check(config)
    if not algebraic["passed"]:
        raise RuntimeError(f"Cartesian rotation check failed: {algebraic}")
    smoke_result = smoke(config)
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
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "physical_seed": PHYSICAL_SEED,
        "gaze_source_sequence_index": GAZE_SOURCE,
        "gaze_source_start_index": GAZE_START,
        "phases": PHASES,
        "targets": TARGETS,
        "preflight": check,
        "algebraic_rotation_check": algebraic,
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
        for phase in PHASES:
            for target in TARGETS:
                episodes.append(
                    _run_episode(
                        config=config,
                        recorder=recorder,
                        phase=phase,
                        target_residual=target,
                        episode_index=episode_index,
                    )
                )
                episode_index += 1
        recorder.training.append(
            {
                "network_updates": 0,
                "replay_writes": 0,
                "actor_decisions": 0,
                "critic_evaluations": 0,
            }
        )
        boundary._dedupe_response_events(recorder)
        phase_counts = {
            str(phase): sum(
                math.isclose(row["initial_phase_rad"], phase) for row in episodes
            )
            for phase in PHASES
        }
        target_counts = {
            str(target): sum(
                math.isclose(row["diagnostic_target_residual"], target)
                for row in episodes
            )
            for target in TARGETS
        }
        integrity = {
            "exact_sixteen_complete_sessions": len(episodes) == 16
            and all(row["completed_by_time_limit"] and row["finite"] for row in episodes),
            "exact_eight_hundred_decisions": sum(
                row["decision_count"] for row in episodes
            )
            == 800,
            "exact_twenty_thousand_physical_samples": sum(
                row["physical_step_count"] for row in episodes
            )
            == 20000,
            "four_sessions_per_phase": set(phase_counts.values()) == {4},
            "four_sessions_per_target": set(target_counts.values()) == {4},
            "initial_error_exactly_eighty_mm": all(
                math.isclose(row["initial_tracking_error_m"], INITIAL_ERROR_M, abs_tol=1e-9)
                for row in episodes
            ),
            "shared_gaze_source_and_start": all(
                row["gaze_source_sequence_index"] == GAZE_SOURCE
                and row["gaze_source_start_index"] == GAZE_START
                for row in episodes
            ),
            "same_intervention_boundary": len(
                {row["intervention_start_decision"] for row in episodes}
            )
            == 1,
            "same_pre_event_gaze_trace": len(
                {row["pre_intervention_gaze_hash"] for row in episodes}
            )
            == 1,
            "zero_robot_force_limits": all(
                row["robot_force_limit_count"] == 0 for row in episodes
            ),
            "zero_network_replay_or_policy_updates": True,
            "cartesian_impedance_rotation_check_passed": algebraic["passed"],
        }
        assert_patient_specific_primary_gates(integrity)
        phase_results, scientific, status = _analysis(episodes)
        if not all(integrity.values()):
            status = "stopped_integrity_failure"
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "scope": "zero-update rotational-symmetry attribution preflight",
            "contract": str(CONTRACT.resolve()),
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "network_updates": 0,
            "replay_writes": 0,
            "actor_decisions": 0,
            "critic_evaluations": 0,
            "episode_count": len(episodes),
            "decision_count": sum(row["decision_count"] for row in episodes),
            "physical_sample_count": sum(row["physical_step_count"] for row in episodes),
            "preflight": check,
            "algebraic_rotation_check": algebraic,
            "smoke": smoke_result,
            "integrity_gates": integrity,
            "all_integrity_gates_passed": all(integrity.values()),
            "scientific_findings": scientific,
            "trigger_sets_equal_across_phases": scientific[
                "trigger_sets_equal_across_four_phases"
            ],
            "phase_results": phase_results,
            "episodes": [mechanism._compact_episode(row) for row in episodes],
            "runtime_seconds": float(time.perf_counter() - started),
            "model_retained": False,
        }
        _write_json(REPORT, report)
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
                "all_integrity_gates_passed": report.get(
                    "all_integrity_gates_passed", False
                ),
                "trigger_sets_equal_across_phases": report.get(
                    "trigger_sets_equal_across_phases"
                ),
            },
            indent=2,
        )
    )
    return 0 if report.get("all_integrity_gates_passed", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
