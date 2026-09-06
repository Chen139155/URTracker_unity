"""Train condition B under the approved matched no-gaze contract."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import gzip
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_final_balanced_72_level_rehabilitation as matched  # noqa: E402
from v10_bridge.observation_contract import (  # noqa: E402
    ObservationContract,
    ObservationProfile,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.continuous_task_first import (  # noqa: E402
    MeasuredTaskModeSupervisor,
    TaskMode,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    qualified_block_therapeutic_reward,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)
from v10_env.approved_simulation import approved_simulation_config  # noqa: E402


CONTRACT = (
    ROOT
    / "docs"
    / "V10_FINAL_BALANCED_72_LEVEL_NO_GAZE_TRAINING_CONTRACT.md"
)
OUTPUT = ROOT / "reports" / "E2_V10_FINAL_BALANCED_72_LEVEL_NO_GAZE"
PREFLIGHT_REPORT = (
    ROOT / "reports" / "E2_V10_FINAL_BALANCED_72_LEVEL_NO_GAZE_PREFLIGHT.json"
)
REPORT = OUTPUT / "report.json"
MANIFEST = OUTPUT / "manifest.json"
INVENTORY = OUTPUT / "inventory.json"
CHECKPOINT = OUTPUT / "final_policy.checkpoint.pt"
RESUME_STATE = OUTPUT / "resume_state.pt"
PROGRESS = OUTPUT / "progress.json"
CONDITION_DIR = (
    ROOT / "models" / "real_robot_abcd_comparison_set" / "B_no_gaze_policy"
)
CONDITION_CHECKPOINT = CONDITION_DIR / "final_policy.checkpoint.pt"
CONDITION_RECORD = CONDITION_DIR / "condition.json"

PROFILE = "global_target_task_local_interaction_robot_force_applied_k"
EXPECTED_ORDER = (
    "target_x_norm",
    "target_y_norm",
    "target_v_radial_norm",
    "target_v_tangential_norm",
    "error_radial_norm",
    "error_tangential_norm",
    "d_e_norm",
    "f_motion_norm",
    "f_correction_norm",
    "robot_force_motion_norm",
    "robot_force_correction_norm",
    "current_delta_k_norm",
)
FORBIDDEN_LEARNER_FIELDS = (
    "e_c_norm",
    "e_c_relative",
    "gaze",
    "attention",
    "participation",
    "ability",
    "patient_identity",
    "scenario_identity",
    "branch",
)


def _sha256(path: Path) -> str:
    return matched._sha256(path)


def _write_json(path: Path, value: Any) -> None:
    matched._write_json(path, value)


def _no_gaze_config():
    return approved_simulation_config("B")


def _configure_matched_runner_paths() -> None:
    """Point the already-approved matched runner at B-only artifacts."""

    matched.CONTRACT = CONTRACT
    matched.OUTPUT = OUTPUT
    matched.REPORT = REPORT
    matched.MANIFEST = MANIFEST
    matched.INVENTORY = INVENTORY
    matched.CHECKPOINT = CHECKPOINT
    matched.RESUME_STATE = RESUME_STATE
    matched.PROGRESS = PROGRESS


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _same_value(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _same_value(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return np.array_equal(np.asarray(left), np.asarray(right))
    return bool(left == right)


def _one_block_parity_and_recording_smoke() -> dict[str, Any]:
    multimodal_config = matched.approved_simulation_config("A")
    no_gaze_config = _no_gaze_config()
    scenario = matched.declared_training_scenarios(0)[0]
    env_seed = matched._seed(matched.SCHEDULER_SEED, 0, 0)
    multimodal = matched._single_scenario_env(
        multimodal_config,
        scenario,
        scheduler_seed=env_seed,
        allowed_gaze_trials=matched.TRAIN_GAZE,
        record=True,
    )
    no_gaze = matched._single_scenario_env(
        no_gaze_config,
        scenario,
        scheduler_seed=env_seed,
        allowed_gaze_trials=matched.TRAIN_GAZE,
        record=True,
    )
    try:
        observation_a, reset_a = multimodal.reset(seed=env_seed)
        observation_b, reset_b = no_gaze.reset(seed=env_seed)
        action = float(matched.persistent_exploration_targets(0)[0])
        step_a = multimodal.step(np.asarray([action], dtype=np.float32))
        step_b = no_gaze.step(np.asarray([action], dtype=np.float32))
    finally:
        multimodal.close()
        no_gaze.close()

    next_a, reward_a, terminated_a, truncated_a, info_a = step_a
    next_b, reward_b, terminated_b, truncated_b, info_b = step_b
    macro_fields = (
        "macro_tracking_errors_m",
        "macro_robot_forces_n",
        "macro_endpoint_positions_m",
        "macro_target_positions_m",
        "macro_endpoint_velocities_mps",
        "macro_target_velocities_mps",
        "macro_interaction_forces_n",
        "macro_robot_force_vectors_n",
        "macro_patient_active_force_vectors_n",
        "macro_patient_active_task_supports_n",
        "macro_robot_task_supports_n",
        "macro_patient_recruitment_fractions",
        "macro_gaze_relative_errors",
        "macro_gaze_attention_states",
        "macro_patient_active_task_support_impulse_n_s",
        "macro_robot_task_support_impulse_n_s",
        "policy_action",
        "r_total",
    )
    physics_equal = all(_same_value(info_a[name], info_b[name]) for name in macro_fields)
    physical_trace_equal = _same_value(
        info_a["macro_paper_physical_trace"],
        info_b["macro_paper_physical_trace"],
    )

    block_median = float(np.median(info_b["macro_tracking_errors_m"]))
    supervisor = MeasuredTaskModeSupervisor(matched.TOLERANCE_M)
    next_mode = supervisor.observe_completed_block(block_median).current_mode
    therapeutic_reward, components = qualified_block_therapeutic_reward(
        block_median_error_m=block_median,
        patient_support_impulse_n_s=float(
            info_b["macro_patient_active_task_support_impulse_n_s"]
        ),
        robot_support_impulse_n_s=float(
            info_b["macro_robot_task_support_impulse_n_s"]
        ),
        executed_residual=float(np.asarray(info_b["policy_action"])[0]),
        previous_executed_residual=0.0,
    )
    with tempfile.TemporaryDirectory(prefix="v10_no_gaze_recording_smoke_") as temp:
        recorder = matched.mechanism.RunRecorder(root=Path(temp))
        try:
            row = matched.mechanism._continuous_trace_row(
                config=no_gaze_config,
                decision_index=0,
                start_observation=observation_b,
                next_observation=next_b,
                requested_normalized=action,
                therapeutic_reward=therapeutic_reward,
                reward_components=components,
                info=info_b,
                mode=TaskMode.RECOVERY,
                next_mode=next_mode,
                selection_mode="no_gaze_preflight_exploration",
                policy_decision=None,
            )
            recorder.append_decision(
                row,
                split="preflight",
                episode_index=0,
                cell_key=matched.patient_key(
                    scenario.ability, scenario.response_branch
                ),
            )
        finally:
            recorder.close()
        with np.load(recorder.physical_npz) as physical:
            physical_reload = (
                physical["tracking_error_m"].shape == (25,)
                and physical["gaze_relative_error"].shape == (25,)
                and np.isfinite(physical["gaze_relative_error"]).all()
            )
        with np.load(recorder.decision_npz) as decisions:
            decision_reload = decisions["decision_index"].shape == (1,)

    return {
        "reset_projection_exact": np.array_equal(observation_b, observation_a[1:]),
        "next_projection_exact": np.array_equal(next_b, next_a[1:]),
        "reset_provenance_equal": all(
            reset_a[name] == reset_b[name]
            for name in (
                "training_episode_seed",
                "training_gaze_source_sequence_index",
                "training_gaze_source_start_index",
                "training_response_branch",
            )
        ),
        "reward_and_termination_exact": (
            reward_a == reward_b
            and terminated_a == terminated_b
            and truncated_a == truncated_b
        ),
        "macro_physics_and_patient_response_exact": physics_equal,
        "physical_trace_exact": physical_trace_equal,
        "recording_has_twenty_five_physical_samples": physical_reload,
        "recording_has_one_ordered_decision": decision_reload,
        "simulation_steps": 25,
        "learner_updates": 0,
    }


def preflight() -> dict[str, Any]:
    matched_structure = matched.preflight()
    multimodal = ObservationContract(
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K
    )
    no_gaze = ObservationContract(
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K
    )
    config = _no_gaze_config()
    learner_b = matched._new_learner(config, no_gaze.dimension)
    learner_a = matched._new_learner(
        matched.approved_simulation_config("A"), multimodal.dimension
    )
    incompatible_load_rejected = False
    try:
        learner_b.actor.load_state_dict(learner_a.actor.state_dict())
    except RuntimeError:
        incompatible_load_rejected = True
    smoke = _one_block_parity_and_recording_smoke()
    raw_required = no_gaze.RAW_REQUIRED[no_gaze.profile]
    visible_names = tuple(no_gaze.order)
    forbidden_lower = tuple(name.lower() for name in FORBIDDEN_LEARNER_FIELDS)
    gates = {
        "matched_72_level_contract_preflight": matched_structure["all_passed"],
        "profile_name_exact": no_gaze.profile.value == PROFILE,
        "observation_order_exact": visible_names == EXPECTED_ORDER,
        "observation_is_exact_A_projection": visible_names == multimodal.order[1:],
        "observation_dimension_is_12": no_gaze.dimension == 12,
        "learner_dimensions_are_12": learner_b.observation_dim == 12,
        "learner_updates_are_zero": learner_a.update_count == learner_b.update_count == 0,
        "forbidden_fields_absent_from_observation": not any(
            forbidden in name.lower()
            for name in visible_names
            for forbidden in forbidden_lower
        ),
        "gaze_absent_from_raw_requirements": "e_c_relative" not in raw_required,
        "A_checkpoint_shape_is_incompatible": incompatible_load_rejected,
        **{name: bool(value) for name, value in smoke.items() if name not in {"simulation_steps", "learner_updates"}},
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "project": "V10",
        "scope": "condition B zero-learning structure and causal-isolation preflight",
        "created_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": PROFILE,
        "observation_order": visible_names,
        "action_contract": ACTION_CONTRACT_VERSION,
        "learner_visible_fields": visible_names,
        "forbidden_learner_fields": FORBIDDEN_LEARNER_FIELDS,
        "matched_structure": matched_structure,
        "smoke": smoke,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def write_preflight() -> dict[str, Any]:
    if PREFLIGHT_REPORT.exists():
        raise FileExistsError(f"preflight artifact already exists: {PREFLIGHT_REPORT}")
    result = preflight()
    _write_json(PREFLIGHT_REPORT, result)
    return result


def _load_approved_preflight() -> dict[str, Any]:
    if not PREFLIGHT_REPORT.exists():
        raise FileNotFoundError("B preflight must pass before formal training")
    result = json.loads(PREFLIGHT_REPORT.read_text(encoding="utf-8"))
    if not result.get("all_passed"):
        raise RuntimeError("B preflight did not pass")
    if result.get("contract_sha256") != _sha256(CONTRACT):
        raise RuntimeError("B contract changed after preflight")
    if result.get("runner_sha256") != _sha256(Path(__file__)):
        raise RuntimeError("B runner changed after preflight")
    return result


def _runtime_gates(stage: Mapping[str, Any]) -> dict[str, bool]:
    source = stage["gates"]
    gates = {
        "all_sessions_complete_finite": bool(source["all_sessions_complete_finite"]),
        "all_policy_sessions_recover": bool(source["all_policy_sessions_recover"]),
        "controllers_exactly_paired": bool(source["controllers_exactly_paired"]),
        "no_robot_force_limit": bool(source["no_robot_force_limit"]),
    }
    assert_patient_specific_primary_gates(gates)
    return gates


def _correct_long_completion_gate(
    long_sessions: dict[str, Any], config: Any
) -> dict[str, Any]:
    """Use exact scheduled counts instead of the floating endpoint flag."""

    long_config = replace(config, episode_seconds=300.0)
    expected_decisions = matched.decisions_per_episode(long_config)
    expected_physical_steps = (
        expected_decisions * matched.decision_repeat_steps(long_config)
    )
    episodes = long_sessions["episodes"]
    exact_completion = [
        bool(
            row["decision_count"] == expected_decisions
            and row["physical_step_count"] == expected_physical_steps
            and row["finite"]
            and not row["numerical_failure"]
        )
        for row in episodes
    ]
    long_sessions["environment_time_limit_flags"] = [
        bool(row["completed_by_time_limit"]) for row in episodes
    ]
    long_sessions["exact_scheduled_completion"] = exact_completion
    long_sessions["expected_decisions_per_session"] = expected_decisions
    long_sessions["expected_physical_steps_per_session"] = expected_physical_steps
    long_sessions["gates"]["all_long_sessions_continue_deciding"] = all(
        exact_completion
    )
    long_sessions["all_gates_passed"] = all(long_sessions["gates"].values())
    return long_sessions


def _audit_existing_long_shards() -> dict[str, Any]:
    rows = []
    for index in range(9):
        shard = OUTPUT / "long_session_shards" / f"patient_{index:02d}"
        path = shard / "decision.jsonl.gz"
        if not path.exists():
            raise FileNotFoundError(f"missing long-session decision trace: {path}")
        last = None
        count = 0
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                last = json.loads(line)
                count += 1
        if last is None:
            raise RuntimeError(f"empty long-session decision trace: {path}")
        rows.append(
            {
                "shard": str(shard.resolve()),
                "decision_rows": count,
                "last_decision_index": int(last["decision_index"]),
                "last_end_time_seconds": float(last["end_time_seconds"]),
                "last_physical_trace_row_count": int(
                    last["physical_trace_row_count"]
                ),
                "last_robot_force_limit_count": int(
                    last["robot_force_limit_count"]
                ),
            }
        )
    gates = {
        "nine_existing_shards": len(rows) == 9,
        "each_shard_has_600_decisions": all(
            row["decision_rows"] == 600 for row in rows
        ),
        "last_decision_is_599": all(
            row["last_decision_index"] == 599 for row in rows
        ),
        "last_end_time_is_300_seconds": all(
            np.isclose(
                row["last_end_time_seconds"], 300.0, atol=1e-9, rtol=0.0
            )
            for row in rows
        ),
        "last_decisions_have_25_physical_samples": all(
            row["last_physical_trace_row_count"] == 25 for row in rows
        ),
        "last_decisions_have_no_force_limit": all(
            row["last_robot_force_limit_count"] == 0 for row in rows
        ),
    }
    assert_patient_specific_primary_gates(gates)
    return {"rows": rows, "gates": gates, "all_passed": all(gates.values())}


def _save_checkpoint(config: Any, learner: Any, status: str) -> None:
    retained = status == "independent_no_gaze_experimental_condition"
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": PROFILE,
            "observation_order": EXPECTED_ORDER,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "independently trained no-gaze condition B",
            "status": status,
            "model_retained_for_comparison": retained,
            "model_retained_for_deployment": False,
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "history_steps": matched.HISTORY_STEPS,
            "seeds": {
                "training": matched.TRAIN_SEED,
                "exploration": matched.EXPLORATION_SEED,
                "scheduler": matched.SCHEDULER_SEED,
                "scenario": matched.SCENARIO_SEED,
                "validation": matched.VALIDATION_SEED,
                "test": matched.TEST_SEED,
                "long": matched.LONG_SEED,
            },
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )


def _register_condition_b(status: str) -> None:
    if status != "independent_no_gaze_experimental_condition":
        return
    CONDITION_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CHECKPOINT, CONDITION_CHECKPOINT)
    _write_json(
        CONDITION_RECORD,
        {
            "label": "B",
            "name": "independently_trained_no_gaze_policy",
            "status": "saved_independently_trained_experimental_condition",
            "checkpoint": CONDITION_CHECKPOINT.name,
            "source_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "real_robot_deployment_approved": False,
            "forbidden_substitutions": [
                "test-time masking of condition A",
                "reuse of an incompatible historical no-gaze checkpoint",
            ],
        },
    )


def run() -> dict[str, Any]:
    approved_preflight = _load_approved_preflight()
    if REPORT.exists():
        raise FileExistsError("B final report already exists; refusing to rerun")
    _configure_matched_runner_paths()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = _no_gaze_config()
    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "matched_runner": str(Path(matched.__file__).resolve()),
        "matched_runner_sha256": _sha256(Path(matched.__file__)),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": PROFILE,
        "observation_order": EXPECTED_ORDER,
        "learner_visible_fields": EXPECTED_ORDER,
        "forbidden_learner_fields": FORBIDDEN_LEARNER_FIELDS,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "preflight": approved_preflight,
        "seeds": {
            "training": matched.TRAIN_SEED,
            "exploration": matched.EXPLORATION_SEED,
            "scheduler": matched.SCHEDULER_SEED,
            "scenario": matched.SCENARIO_SEED,
            "validation": matched.VALIDATION_SEED,
            "test": matched.TEST_SEED,
            "long": matched.LONG_SEED,
        },
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    _write_json(MANIFEST, manifest)
    torch.set_num_threads(1)
    started = time.perf_counter()
    learner = None
    try:
        learner, training = matched._train(config)
        assert_patient_specific_primary_gates(training["integrity_gates"])
        if not training["all_integrity_gates_passed"]:
            status = "stopped_training_integrity_failure"
            validation = test = long = None
        else:
            validation_scenarios = matched._evaluation_scenarios(
                phases=matched.VALIDATION_PHASES,
                period=matched.VALIDATION_PERIOD,
                seed_namespace=matched.VALIDATION_SEED,
            )
            validation = matched._evaluate_stage(
                config,
                learner,
                split="validation",
                scenarios=validation_scenarios,
                seed_base=matched.VALIDATION_SEED,
            )
            validation["runtime_gates"] = _runtime_gates(validation)
            validation["all_runtime_gates_passed"] = all(
                validation["runtime_gates"].values()
            )
            if not validation["all_runtime_gates_passed"]:
                status = "stopped_validation_integrity_or_safety_failure"
                test = long = None
            else:
                test_scenarios = matched._evaluation_scenarios(
                    phases=matched.TEST_PHASES,
                    period=matched.TEST_PERIOD,
                    seed_namespace=matched.TEST_SEED,
                )
                test = matched._evaluate_stage(
                    config,
                    learner,
                    split="test",
                    scenarios=test_scenarios,
                    seed_base=matched.TEST_SEED,
                )
                test["runtime_gates"] = _runtime_gates(test)
                test["all_runtime_gates_passed"] = all(
                    test["runtime_gates"].values()
                )
                if not test["all_runtime_gates_passed"]:
                    status = "stopped_final_test_integrity_or_safety_failure"
                    long = None
                else:
                    long = matched._long_sessions(config, learner)
                    long = _correct_long_completion_gate(long, config)
                    assert_patient_specific_primary_gates(long["gates"])
                    status = (
                        "independent_no_gaze_experimental_condition"
                        if long["all_gates_passed"]
                        else "stopped_long_session_failure"
                    )
        _save_checkpoint(config, learner, status)
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "scope": "independently trained no-gaze condition B",
            "contract": str(CONTRACT.resolve()),
            "contract_sha256": _sha256(CONTRACT),
            "preflight": approved_preflight,
            "training": training,
            "validation": validation,
            "test": test,
            "long_sessions": long,
            "model_retained_for_comparison": (
                status == "independent_no_gaze_experimental_condition"
            ),
            "model_retained_for_deployment": False,
            "runtime_seconds": float(time.perf_counter() - started),
        }
        _write_json(REPORT, report)
        _register_condition_b(status)
        manifest.update(
            {
                "status": status,
                "ended_at": datetime.now().astimezone().isoformat(),
                "runtime_seconds": report["runtime_seconds"],
            }
        )
        _write_json(MANIFEST, manifest)
        return report
    except Exception as error:
        manifest.update(
            {
                "status": "mechanical_failure",
                "ended_at": datetime.now().astimezone().isoformat(),
                "failure_type": type(error).__name__,
                "failure_message": str(error),
            }
        )
        _write_json(MANIFEST, manifest)
        raise
    finally:
        if OUTPUT.exists():
            matched._inventory()


def finalize_existing_long_artifacts() -> dict[str, Any]:
    """Correct the deterministic 300 s endpoint flag without rerunning data."""

    if not REPORT.exists() or not CHECKPOINT.exists() or not MANIFEST.exists():
        raise FileNotFoundError("completed B report, checkpoint and manifest are required")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report.get("status") != "stopped_long_session_failure":
        raise RuntimeError("existing B report is not the registered endpoint-flag failure")
    long_sessions = report["long_sessions"]
    original_gates = dict(long_sessions["gates"])
    if not (
        original_gates.get("nine_long_sessions_complete")
        and original_gates.get("all_long_sessions_finite")
        and original_gates.get("no_long_session_force_limit")
        and not original_gates.get("all_long_sessions_continue_deciding")
    ):
        raise RuntimeError("existing long-session failure is not the known flag-only case")
    shard_audit = _audit_existing_long_shards()
    if not shard_audit["all_passed"]:
        raise RuntimeError("existing long-session shards failed exact-count audit")
    config = _no_gaze_config()
    corrected_long = _correct_long_completion_gate(long_sessions, config)
    if not corrected_long["all_gates_passed"]:
        raise RuntimeError("corrected exact-count long-session gate did not pass")

    original_checkpoint_sha256 = _sha256(CHECKPOINT)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    checkpoint["status"] = "independent_no_gaze_experimental_condition"
    checkpoint["model_retained_for_comparison"] = True
    checkpoint["model_retained_for_deployment"] = False
    checkpoint["postprocessing_correction"] = {
        "kind": "300_second_floating_endpoint_flag",
        "simulation_steps": 0,
        "learner_updates": 0,
        "original_checkpoint_sha256": original_checkpoint_sha256,
        "shard_audit": shard_audit,
    }
    temporary_checkpoint = CHECKPOINT.with_suffix(".corrected.tmp")
    torch.save(checkpoint, temporary_checkpoint)
    temporary_checkpoint.replace(CHECKPOINT)

    correction = {
        "kind": "300_second_floating_endpoint_flag",
        "created_at": datetime.now().astimezone().isoformat(),
        "reason": (
            "all sessions reached decision 599 at exactly 300.0 s with "
            "15,000 physical samples, but the environment truncation flag "
            "remained false at the floating endpoint"
        ),
        "simulation_steps": 0,
        "learner_updates": 0,
        "original_status": report["status"],
        "original_long_gates": original_gates,
        "original_checkpoint_sha256": original_checkpoint_sha256,
        "corrected_checkpoint_sha256": _sha256(CHECKPOINT),
        "shard_audit": shard_audit,
    }
    report["status"] = "independent_no_gaze_experimental_condition"
    report["long_sessions"] = corrected_long
    report["model_retained_for_comparison"] = True
    report["model_retained_for_deployment"] = False
    report["postprocessing_correction"] = correction
    _write_json(REPORT, report)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["status"] = "independent_no_gaze_experimental_condition"
    manifest["postprocessing_correction"] = correction
    _write_json(MANIFEST, manifest)
    _register_condition_b(report["status"])
    _configure_matched_runner_paths()
    matched._inventory()
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--finalize-existing-long-artifacts", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = write_preflight()
        print(json.dumps(result, indent=2, default=matched._json_default))
        return 0 if result["all_passed"] else 2
    if args.finalize_existing_long_artifacts:
        result = finalize_existing_long_artifacts()
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "simulation_steps": result["postprocessing_correction"][
                        "simulation_steps"
                    ],
                    "learner_updates": result["postprocessing_correction"][
                        "learner_updates"
                    ],
                    "report": str(REPORT),
                },
                indent=2,
            )
        )
        return 0
    result = run()
    print(
        json.dumps(
            {
                "status": result["status"],
                "model_retained_for_comparison": result[
                    "model_retained_for_comparison"
                ],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return (
        0
        if result["status"] == "independent_no_gaze_experimental_condition"
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
