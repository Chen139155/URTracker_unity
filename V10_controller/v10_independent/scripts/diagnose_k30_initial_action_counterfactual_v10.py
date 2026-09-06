"""Run the approved zero-update K30 initial-action counterfactual diagnostic."""

from __future__ import annotations

import copy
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

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import TaskFirstDiscreteSAC  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_K30_INITIAL_ACTION_DIAGNOSTIC_CONTRACT.md"
LEDGER = ROOT / "docs" / "V10_K30_INITIAL_ACTION_DIAGNOSTIC_DECISION_LEDGER.md"
CHECKPOINT = (
    ROOT
    / "reports"
    / "E1_K30_SINGLE_PATIENT_LEARNABILITY.training_checkpoint.pt"
)
REPORT = ROOT / "reports" / "E1_K30_INITIAL_ACTION_COUNTERFACTUAL_DIAGNOSTIC.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_learner(config: Any) -> tuple[TaskFirstDiscreteSAC, dict[str, Any]]:
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    expected = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "secondary_objective": "maximum_patient_active_task_support",
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"checkpoint {key} mismatch")
    if not np.array_equal(
        np.asarray(checkpoint["residual_grid"], dtype=np.float64),
        base.RESIDUAL_GRID,
    ):
        raise RuntimeError("checkpoint residual grid mismatch")
    learner = TaskFirstDiscreteSAC(
        observation_dim=13,
        action_count=len(base.RESIDUAL_GRID),
        seed=base.TRAIN_SEED,
        gamma=config.reward_discount_gamma_per_decision,
        secondary_objective="maximum_patient_active_task_support",
    )
    state = checkpoint["learner"]
    learner.actor.load_state_dict(state["actor"])
    learner.tracking_critics.load_state_dict(state["tracking_critics"])
    learner.force_critics.load_state_dict(state["force_critics"])
    learner.target_tracking_critics.load_state_dict(state["target_tracking_critics"])
    learner.target_force_critics.load_state_dict(state["target_force_critics"])
    learner.log_alpha.data.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    learner.eval_modules = (
        learner.actor,
        learner.tracking_critics,
        learner.force_critics,
        learner.target_tracking_critics,
        learner.target_force_critics,
    )
    for module in learner.eval_modules:
        module.eval()
    return learner, checkpoint


def _initial_network_values(
    learner: TaskFirstDiscreteSAC, history: OrderedHistory
) -> dict[str, Any]:
    observations, previous_actions, valid = history.snapshot()
    tensors = (
        torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
        torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0),
    )
    with torch.no_grad():
        logits = learner.actor(*tensors)
        tracking, support = learner._policy_values(*tensors, targets=False)
        probabilities, _, has_feasible, fallback = learner._masked_policy(
            logits, tracking, support
        )
        feasible = learner.feasible_mask(tracking)
    return {
        "actor_logits": logits.squeeze(0).cpu().numpy().astype(float).tolist(),
        "tracking_violation_values": (
            tracking.squeeze(0).cpu().numpy().astype(float).tolist()
        ),
        "tracking_feasible_mask": feasible.squeeze(0).cpu().numpy().tolist(),
        "patient_support_values_n": (
            support.squeeze(0).cpu().numpy().astype(float).tolist()
        ),
        "masked_actor_probabilities": (
            probabilities.squeeze(0).cpu().numpy().astype(float).tolist()
        ),
        "has_feasible_action": bool(has_feasible.item()),
        "fallback_action_index": int(fallback.item()),
        "deterministic_action_index": int(torch.argmax(probabilities, dim=-1).item()),
    }


def _decision_row(
    *,
    config: Any,
    decision_index: int,
    requested_action_index: int,
    info: dict[str, Any],
) -> dict[str, Any]:
    errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
    robot_forces = np.asarray(info["macro_robot_forces_n"], dtype=np.float64)
    patient_support = np.asarray(
        info["macro_patient_active_task_supports_n"], dtype=np.float64
    )
    robot_support = np.asarray(
        info["macro_robot_task_supports_n"], dtype=np.float64
    )
    executed = float(np.asarray(info["policy_action"])[0])
    return {
        "decision_index": int(decision_index),
        "start_time_seconds": float(0.5 * decision_index),
        "end_time_seconds": float(0.5 * (decision_index + 1)),
        "selection_mode": (
            "forced_initial_candidate" if decision_index == 0 else "frozen_actor"
        ),
        "requested_action_index": int(requested_action_index),
        "requested_delta_k": float(base.RESIDUAL_GRID[requested_action_index]),
        "executed_delta_k": executed,
        "applied_k_n_per_m": float(config.base_k_n_per_m * (1.0 + executed)),
        "median_tracking_error_m": float(np.median(errors)),
        "mean_tracking_error_m": float(np.mean(errors)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "fraction_within_20mm": float(np.mean(errors <= base.TOLERANCE_M)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_task_support_n": float(np.mean(patient_support)),
        "mean_robot_task_support_n": float(np.mean(robot_support)),
        "patient_support_share_by_impulse": float(
            np.sum(patient_support)
            / max(np.sum(patient_support) + np.sum(robot_support), 1.0e-12)
        ),
        "physical_sample_count": int(len(errors)),
        "robot_force_limit_count": int(info["macro_robot_force_limit_count"]),
    }


def _run_branch(
    *,
    config: Any,
    source_env: Any,
    initial_observation: np.ndarray,
    reset_info: dict[str, Any],
    learner: TaskFirstDiscreteSAC,
    normalized_grid: np.ndarray,
    forced_action_index: int,
) -> dict[str, Any]:
    env = copy.deepcopy(source_env)
    history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
    history.append(initial_observation, None)
    decisions: list[dict[str, Any]] = []
    terminated = False
    truncated = False
    try:
        for decision_index in range(decisions_per_episode(config)):
            action_index = (
                forced_action_index
                if decision_index == 0
                else learner.act(*history.snapshot(), deterministic=True)
            )
            observation, _, terminated, truncated, info = env.step(
                normalized_grid[action_index]
            )
            decisions.append(
                _decision_row(
                    config=config,
                    decision_index=decision_index,
                    requested_action_index=action_index,
                    info=info,
                )
            )
            history.append(observation, action_index)
            if terminated or truncated:
                break
    finally:
        env.close()

    block_medians = np.asarray(
        [row["median_tracking_error_m"] for row in decisions], dtype=np.float64
    )
    recovery_indices = np.flatnonzero(block_medians <= base.TOLERANCE_M)
    recovery_index = int(recovery_indices[0]) if len(recovery_indices) else None
    first_four = decisions[:4]
    post = decisions[recovery_index:] if recovery_index is not None else []
    return {
        "forced_action_index": int(forced_action_index),
        "forced_delta_k": float(base.RESIDUAL_GRID[forced_action_index]),
        "forced_k_n_per_m": float(
            config.base_k_n_per_m * (1.0 + base.RESIDUAL_GRID[forced_action_index])
        ),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "complete_25_seconds": bool(
            truncated and not terminated and len(decisions) == 50
        ),
        "numerical_failure": bool(terminated),
        "recovered_within_session": recovery_index is not None,
        "recovery_time_seconds": (
            float(0.5 * (recovery_index + 1))
            if recovery_index is not None
            else None
        ),
        "first_block_qualified": bool(block_medians[0] <= base.TOLERANCE_M),
        "first_block_median_tracking_error_m": float(block_medians[0]),
        "first_2s_fraction_within_20mm": float(
            np.mean([row["fraction_within_20mm"] for row in first_four])
        ),
        "first_2s_maximum_tracking_error_m": float(
            max(row["maximum_tracking_error_m"] for row in first_four)
        ),
        "post_recovery_fraction_within_20mm": (
            float(np.mean([row["fraction_within_20mm"] for row in post]))
            if post
            else None
        ),
        "post_recovery_mean_patient_support_n": (
            float(np.mean([row["mean_patient_active_task_support_n"] for row in post]))
            if post
            else None
        ),
        "post_recovery_mean_robot_support_n": (
            float(np.mean([row["mean_robot_task_support_n"] for row in post]))
            if post
            else None
        ),
        "mean_delta_k": float(np.mean([row["executed_delta_k"] for row in decisions])),
        "robot_force_limit_count": int(
            sum(row["robot_force_limit_count"] for row in decisions)
        ),
        "all_finite": bool(
            all(
                np.isfinite(value)
                for row in decisions
                for key, value in row.items()
                if isinstance(value, float) and key != "start_time_seconds"
            )
        ),
        "decision_trace": decisions,
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    started = time.perf_counter()
    torch.set_num_threads(1)
    config = k30._temporary_k30_config()
    normalized_grid = base._normalized_grid(config)
    checkpoint_hash_before = _sha256(CHECKPOINT)
    learner, checkpoint = _load_learner(config)
    update_count_before = learner.update_count
    env = base._env(
        config,
        scheduler_seed=base.VALIDATION_SCHEDULER_SEED,
        seed_namespace=base.VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials=set(range(48, 48 + base.VALIDATION_EPISODES)),
    )
    phases: list[dict[str, Any]] = []
    try:
        for phase_index in range(base.VALIDATION_EPISODES):
            observation, reset_info = env.reset(
                seed=base.VALIDATION_SCHEDULER_SEED if phase_index == 0 else None
            )
            initial_error = float(reset_info["raw_observation"]["e_current_m"])
            history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
            history.append(observation, None)
            network = _initial_network_values(learner, history)
            branches = [
                _run_branch(
                    config=config,
                    source_env=env,
                    initial_observation=np.asarray(observation, dtype=np.float64),
                    reset_info=reset_info,
                    learner=learner,
                    normalized_grid=normalized_grid,
                    forced_action_index=action_index,
                )
                for action_index in range(len(base.RESIDUAL_GRID))
            ]
            selected = branches[network["deterministic_action_index"]]
            first_block_qualifiers = [
                row["forced_delta_k"] for row in branches if row["first_block_qualified"]
            ]
            phases.append(
                {
                    "phase_index": int(phase_index),
                    "initial_phase_rad": float(reset_info["initial_phase_rad"]),
                    "initial_tracking_error_m": initial_error,
                    "ability": float(reset_info["episode_initial_ability"]),
                    "response_branch": str(reset_info["training_response_branch"]),
                    "episode_seed": int(reset_info["training_episode_seed"]),
                    "gaze_source_sequence_index": int(
                        reset_info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        reset_info["training_gaze_source_start_index"]
                    ),
                    "initial_network": network,
                    "actor_selected_delta_k": float(
                        base.RESIDUAL_GRID[network["deterministic_action_index"]]
                    ),
                    "actor_selected_first_block_qualified": bool(
                        selected["first_block_qualified"]
                    ),
                    "first_block_qualifying_delta_k": first_block_qualifiers,
                    "branches": branches,
                }
            )
    finally:
        env.close()

    checkpoint_hash_after = _sha256(CHECKPOINT)
    all_branches = [branch for phase in phases for branch in phase["branches"]]
    provenance_exact = all(
        len(
            {
                (
                    row["episode_seed"],
                    row["gaze_source_sequence_index"],
                    row["gaze_source_start_index"],
                )
                for row in phase["branches"]
            }
        )
        == 1
        for phase in phases
    )
    gates = {
        "exact_four_phases_and_32_branches": len(phases) == 4
        and len(all_branches) == 32,
        "all_initial_errors_are_80mm": all(
            np.isclose(phase["initial_tracking_error_m"], 0.080, atol=1e-9, rtol=0)
            for phase in phases
        ),
        "paired_reset_provenance_exact": provenance_exact,
        "all_sessions_complete_25_seconds": all(
            row["complete_25_seconds"] for row in all_branches
        ),
        "all_ordered_traces_complete": all(
            len(row["decision_trace"]) == 50
            and [item["decision_index"] for item in row["decision_trace"]]
            == list(range(50))
            and all(item["physical_sample_count"] == 25 for item in row["decision_trace"])
            for row in all_branches
        ),
        "all_values_finite": all(row["all_finite"] for row in all_branches),
        "zero_numerical_failures": not any(
            row["numerical_failure"] for row in all_branches
        ),
        "zero_robot_force_limits": not any(
            row["robot_force_limit_count"] for row in all_branches
        ),
        "zero_learner_updates": learner.update_count == update_count_before,
        "source_checkpoint_unchanged": checkpoint_hash_before == checkpoint_hash_after,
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
        "scope": "zero-update K30 initial-action counterfactual diagnostic",
        "artifact_role": "diagnostic_reference",
        "contract": str(CONTRACT.resolve()),
        "decision_ledger": str(LEDGER.resolve()),
        "source_checkpoint": str(CHECKPOINT.resolve()),
        "source_checkpoint_sha256": checkpoint_hash_before,
        "source_update_count": int(checkpoint["learner"]["update_count"]),
        "final_update_count": int(learner.update_count),
        "physical_impedance": checkpoint["physical_impedance"],
        "residual_grid": base.RESIDUAL_GRID.astype(float).tolist(),
        "gates": {key: bool(value) for key, value in gates.items()},
        "all_integrity_gates_passed": bool(all(gates.values())),
        "phases": phases,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                base.CONFIG,
                CONTRACT,
                LEDGER,
                Path(__file__),
                ROOT / "src" / "v10_candidates" / "task_first_discrete_sac.py",
                ROOT / "scripts" / "train_task_first_discrete_closed_loop_pilot_v10.py",
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    report = run()
    compact = {
        "all_integrity_gates_passed": report["all_integrity_gates_passed"],
        "failed_gates": [
            name for name, value in report["gates"].items() if not value
        ],
        "phases": [
            {
                "phase_rad": row["initial_phase_rad"],
                "selected_delta_k": row["actor_selected_delta_k"],
                "critic_feasible_delta_k": [
                    residual
                    for residual, feasible in zip(
                        report["residual_grid"],
                        row["initial_network"]["tracking_feasible_mask"],
                        strict=True,
                    )
                    if feasible
                ],
                "first_block_qualifying_delta_k": row[
                    "first_block_qualifying_delta_k"
                ],
                "branches": [
                    {
                        "delta_k": branch["forced_delta_k"],
                        "first_block_median_mm": 1000.0
                        * branch["first_block_median_tracking_error_m"],
                        "recovery_s": branch["recovery_time_seconds"],
                        "post_fraction_within_20mm": branch[
                            "post_recovery_fraction_within_20mm"
                        ],
                    }
                    for branch in row["branches"]
                ],
            }
            for row in report["phases"]
        ],
        "report": str(REPORT),
    }
    print(json.dumps(compact, indent=2, ensure_ascii=True))
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
