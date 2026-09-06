"""Build controller-realizable tracking references on the Phase-0 train split."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.controllers import RuleAANController  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_TRAINING_TRACKING_REFERENCE_AUDIT_CONTRACT.md"
PHASE0_REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.json"
PHASE0_DATASET = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.npz"
REPORT = ROOT / "reports" / "E1_TRAINING_TRACKING_REFERENCE_AUDIT.json"
CONFIG = ROOT / "configs" / "v10_default.yaml"
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050
CONTROLLER_NAMES = (
    "high_assistance_plus_one",
    "base_impedance_zero",
    "rule_aan",
)
REFERENCE_TRACKING_ORDER = (
    "time_above_50mm_seconds",
    "integrated_excess_above_50mm_m_s",
    "integrated_excess_above_20mm_m_s",
    "time_above_20mm_seconds",
    "physical_mean_tracking_error_m",
    "physical_rms_tracking_error_m",
    "physical_maximum_tracking_error_m",
    "robot_force_impulse_n_s",
)


SelectorFactory = Callable[[Any], Any]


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


def _phase0_integrity(phase0: dict[str, Any]) -> dict[str, Any]:
    expected_dataset = phase0["artifact_hashes"].get(str(PHASE0_DATASET.resolve()))
    actual_dataset = _sha256(PHASE0_DATASET) if PHASE0_DATASET.exists() else None
    return {
        "phase0_report_exists": PHASE0_REPORT.exists(),
        "phase0_dataset_exists": PHASE0_DATASET.exists(),
        "phase0_all_gates_passed": bool(phase0["all_gates_passed"]),
        "phase0_episode_count": int(phase0["episode_count"]),
        "phase0_dataset_expected_sha256": expected_dataset,
        "phase0_dataset_actual_sha256": actual_dataset,
        "phase0_dataset_hash_exact": expected_dataset == actual_dataset,
        "phase0_report_sha256": _sha256(PHASE0_REPORT),
    }


def _constant_factory(residual: float) -> SelectorFactory:
    def factory(env: Any):
        action = env.unwrapped.action_contract.residual_to_normalized(
            [residual]
        ).astype(np.float32)

        def select(_observation: np.ndarray, _info: dict[str, Any]) -> np.ndarray:
            return action.copy()

        return select

    return factory


def _rule_factory(env: Any):
    return RuleAANController(env.unwrapped.action_contract)


def _run_controller(
    config: V10EnvConfig,
    *,
    name: str,
    selector_factory: SelectorFactory,
) -> dict[str, Any]:
    scenarios = pilot._training_scenarios()
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    selector = selector_factory(env)
    repeat_steps = decision_repeat_steps(config)
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=pilot.TRAIN_SCHEDULER_SEED if episode_index == 0 else None
            )
            if hasattr(selector, "reset"):
                selector.reset()
            macro_rewards: list[float] = []
            physical_errors: list[float] = []
            physical_robot_forces: list[float] = []
            physical_residuals: list[float] = []
            commanded_actions: list[float] = []
            numerical_failure_count = 0
            robot_force_limit_count = 0
            terminated = False
            truncated = False
            info = reset_info
            for _ in range(decisions_per_episode(config)):
                action = np.asarray(selector.predict(observation, info), dtype=np.float32) if hasattr(selector, "predict") else np.asarray(selector(observation, info), dtype=np.float32)
                commanded_actions.append(float(action[0]))
                macro_reward = 0.0
                micro_discount = 1.0
                for _ in range(repeat_steps):
                    observation, reward, terminated, truncated, info = env.step(action)
                    macro_reward += micro_discount * float(reward)
                    micro_discount *= config.reward_discount_gamma
                    physical_errors.append(
                        float(info["raw_observation"]["e_current_m"])
                    )
                    physical_robot_forces.append(
                        float(np.linalg.norm(info["robot_command_force_n"]))
                    )
                    physical_residuals.append(
                        float(np.asarray(info["policy_action"])[0])
                    )
                    numerical_failure_count += int(bool(terminated))
                    robot_force_limit_count += int(
                        bool(info["robot_force_limited"])
                    )
                    if terminated or truncated:
                        break
                macro_rewards.append(macro_reward)
                if terminated or truncated:
                    break

            errors = np.asarray(physical_errors, dtype=np.float64)
            robot_forces = np.asarray(physical_robot_forces, dtype=np.float64)
            residuals = np.asarray(physical_residuals, dtype=np.float64)
            commands = np.asarray(commanded_actions, dtype=np.float64)
            above_tolerance = errors > TOLERANCE_M
            above_recoverable = errors > RECOVERABLE_M
            rows.append(
                {
                    "controller": name,
                    "episode_index": episode_index,
                    "scenario_id": int(reset_info["training_scenario_id"]),
                    "scenario_group_id": int(
                        reset_info["training_scenario_group_id"]
                    ),
                    "schedule_epoch": int(reset_info["training_schedule_epoch"]),
                    "declared_scenario_seed": int(
                        reset_info["training_declared_scenario_seed"]
                    ),
                    "episode_seed": int(reset_info["training_episode_seed"]),
                    "gaze_source_sequence_index": int(
                        reset_info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        reset_info["training_gaze_source_start_index"]
                    ),
                    "ability": float(reset_info["episode_initial_ability"]),
                    "response_branch": str(
                        reset_info["training_response_branch"]
                    ),
                    "initial_phase_rad": float(reset_info["initial_phase_rad"]),
                    "trajectory_period_seconds": float(
                        reset_info["trajectory_period_seconds"]
                    ),
                    "decision_count": len(commands),
                    "physical_step_count": len(errors),
                    "episode_return": float(np.sum(macro_rewards, dtype=np.float64)),
                    "physical_mean_tracking_error_m": float(np.mean(errors)),
                    "physical_rms_tracking_error_m": float(
                        np.sqrt(np.mean(errors**2))
                    ),
                    "physical_maximum_tracking_error_m": float(np.max(errors)),
                    "time_above_20mm_seconds": float(
                        np.sum(above_tolerance) * config.outer_dt
                    ),
                    "time_above_50mm_seconds": float(
                        np.sum(above_recoverable) * config.outer_dt
                    ),
                    "integrated_excess_above_20mm_m_s": float(
                        np.sum(np.maximum(errors - TOLERANCE_M, 0.0))
                        * config.outer_dt
                    ),
                    "integrated_excess_above_50mm_m_s": float(
                        np.sum(np.maximum(errors - RECOVERABLE_M, 0.0))
                        * config.outer_dt
                    ),
                    "physical_mean_robot_force_n": float(np.mean(robot_forces)),
                    "robot_force_impulse_n_s": float(
                        np.sum(robot_forces) * config.outer_dt
                    ),
                    "physical_mean_executed_residual": float(np.mean(residuals)),
                    "commanded_action_total_variation": float(
                        np.sum(np.abs(np.diff(commands)))
                    ),
                    "numerical_failure_count": numerical_failure_count,
                    "robot_force_limit_count": robot_force_limit_count,
                    "completed_by_time_limit": bool(
                        truncated
                        and not terminated
                        and len(errors) == config.max_steps
                    ),
                    "all_finite": bool(
                        np.all(np.isfinite(errors))
                        and np.all(np.isfinite(robot_forces))
                        and np.all(np.isfinite(residuals))
                        and np.all(np.isfinite(commands))
                        and np.all(np.isfinite(macro_rewards))
                    ),
                    "response_triggered": bool(
                        info["candidate_response_triggered"]
                    ),
                    "response_time_seconds": info[
                        "candidate_response_time_seconds"
                    ],
                }
            )
    finally:
        env.close()
    return {"name": name, "episodes": rows}


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    fields = (
        "episode_return",
        "physical_mean_tracking_error_m",
        "physical_rms_tracking_error_m",
        "physical_maximum_tracking_error_m",
        "time_above_20mm_seconds",
        "time_above_50mm_seconds",
        "integrated_excess_above_20mm_m_s",
        "integrated_excess_above_50mm_m_s",
        "physical_mean_robot_force_n",
        "robot_force_impulse_n_s",
        "physical_mean_executed_residual",
        "commanded_action_total_variation",
    )
    result: dict[str, float | int] = {"episode_count": len(rows)}
    for field in fields:
        result[field] = float(np.mean([float(row[field]) for row in rows]))
    return result


def _summarize_controller(result: dict[str, Any]) -> dict[str, Any]:
    rows = result["episodes"]
    patient_types = []
    for ability in pilot.ABILITIES:
        for branch in pilot.BRANCHES:
            selected = [
                row
                for row in rows
                if np.isclose(row["ability"], ability)
                and row["response_branch"] == branch
            ]
            patient_types.append(
                {
                    "patient_type": f"ability_{ability:.2f}__{branch}",
                    "summary": _aggregate(selected),
                }
            )
    return {"overall": _aggregate(rows), "patient_types": patient_types}


def _select_reference(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if {row["controller"] for row in candidates} != set(CONTROLLER_NAMES):
        raise ValueError("reference candidates must contain all three controllers")
    provenance = {_provenance(row) for row in candidates}
    if len(provenance) != 1:
        raise ValueError("reference candidates do not share provenance")
    return min(
        candidates,
        key=lambda row: (
            *(float(row[field]) for field in REFERENCE_TRACKING_ORDER),
            str(row["controller"]),
        ),
    )


def _reference_rows(controller_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_scenario: dict[int, list[dict[str, Any]]] = {}
    for result in controller_results:
        for row in result["episodes"]:
            by_scenario.setdefault(int(row["scenario_id"]), []).append(row)
    references = []
    for scenario_id in sorted(by_scenario):
        candidates = by_scenario[scenario_id]
        selected = _select_reference(candidates)
        references.append(
            {
                "scenario_id": scenario_id,
                "scenario_group_id": int(selected["scenario_group_id"]),
                "ability": float(selected["ability"]),
                "response_branch": str(selected["response_branch"]),
                "selected_controller": str(selected["controller"]),
                "selection_order": list(REFERENCE_TRACKING_ORDER),
                "selected_metrics": {
                    field: selected[field]
                    for field in (
                        *REFERENCE_TRACKING_ORDER,
                        "episode_return",
                        "physical_mean_robot_force_n",
                        "physical_mean_executed_residual",
                        "commanded_action_total_variation",
                    )
                },
                "candidate_metrics": {
                    str(row["controller"]): {
                        field: row[field]
                        for field in (
                            *REFERENCE_TRACKING_ORDER,
                            "episode_return",
                            "physical_mean_robot_force_n",
                            "physical_mean_executed_residual",
                            "commanded_action_total_variation",
                        )
                    }
                    for row in candidates
                },
            }
        )
    return references


def _reference_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    selection_counts = Counter(row["selected_controller"] for row in rows)
    patient_types = []
    for ability in pilot.ABILITIES:
        for branch in pilot.BRANCHES:
            selected = [
                row
                for row in rows
                if np.isclose(row["ability"], ability)
                and row["response_branch"] == branch
            ]
            patient_types.append(
                {
                    "patient_type": f"ability_{ability:.2f}__{branch}",
                    "scenario_count": len(selected),
                    "selected_controller_counts": dict(
                        Counter(row["selected_controller"] for row in selected)
                    ),
                    "mean_selected_metrics": {
                        field: float(
                            np.mean(
                                [row["selected_metrics"][field] for row in selected]
                            )
                        )
                        for field in REFERENCE_TRACKING_ORDER
                    },
                }
            )
    return {
        "scenario_count": len(rows),
        "selected_controller_counts": {
            name: int(selection_counts.get(name, 0)) for name in CONTROLLER_NAMES
        },
        "high_assistance_selected_for_all_scenarios": bool(
            selection_counts.get("high_assistance_plus_one", 0) == len(rows)
        ),
        "patient_types": patient_types,
    }


def _self_test_reference_selection() -> bool:
    base = {
        "scenario_id": 1,
        "scenario_group_id": 1,
        "schedule_epoch": 0,
        "declared_scenario_seed": 1,
        "episode_seed": 2,
        "gaze_source_sequence_index": 3,
        "gaze_source_start_index": 4,
        "ability": 0.2,
        "response_branch": "stable",
        "initial_phase_rad": 0.0,
        "trajectory_period_seconds": 8.0,
    }
    candidates = []
    for index, name in enumerate(CONTROLLER_NAMES):
        row = dict(base)
        row["controller"] = name
        for field in REFERENCE_TRACKING_ORDER:
            row[field] = float(index + 1)
        candidates.append(row)
    return _select_reference(candidates)["controller"] == CONTROLLER_NAMES[0]


def preflight(config_path: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    phase0 = json.loads(PHASE0_REPORT.read_text(encoding="utf-8"))
    integrity = _phase0_integrity(phase0)
    scenarios = pilot._training_scenarios()
    return {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_profile": config.observation_profile,
        "action_profile": config.action_profile,
        "phase0_integrity": integrity,
        "scenario_count": len(scenarios),
        "patient_case_count": len(
            {(scenario.ability, scenario.response_branch) for scenario in scenarios}
        ),
        "task_group_count": len({scenario.group_id for scenario in scenarios}),
        "controller_names": list(CONTROLLER_NAMES),
        "reference_selection_self_test": _self_test_reference_selection(),
        "report_absent": not REPORT.exists(),
        "heldout_inputs_used": False,
        "network_updates": 0,
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"training tracking reference report exists: {REPORT}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    phase0 = json.loads(PHASE0_REPORT.read_text(encoding="utf-8"))
    phase0_integrity = _phase0_integrity(phase0)
    if not (
        phase0_integrity["phase0_all_gates_passed"]
        and phase0_integrity["phase0_episode_count"] == 72
        and phase0_integrity["phase0_dataset_hash_exact"]
        and _self_test_reference_selection()
    ):
        raise RuntimeError("Phase-0 or reference-selection integrity failed")

    controller_results = [
        _run_controller(
            config,
            name="high_assistance_plus_one",
            selector_factory=_constant_factory(1.0),
        ),
        _run_controller(
            config,
            name="base_impedance_zero",
            selector_factory=_constant_factory(0.0),
        ),
        _run_controller(
            config,
            name="rule_aan",
            selector_factory=_rule_factory,
        ),
    ]
    phase0_by_scenario = {
        int(row["scenario_id"]): row for row in phase0["episodes"]
    }
    all_rows = [
        row for result in controller_results for row in result["episodes"]
    ]
    provenance_rows = []
    for row in all_rows:
        expected = phase0_by_scenario[int(row["scenario_id"])]
        provenance_rows.append(
            {
                "controller": row["controller"],
                "scenario_id": row["scenario_id"],
                "exact": _provenance(row) == _provenance(expected),
            }
        )
    references = _reference_rows(controller_results)
    reference_summary = _reference_summary(references)
    integrity_gates = {
        "phase0_dataset_hash_exact": phase0_integrity[
            "phase0_dataset_hash_exact"
        ],
        "exact_72_scenarios_per_controller": all(
            len(result["episodes"]) == 72 for result in controller_results
        ),
        "all_phase0_provenance_exact": all(
            row["exact"] for row in provenance_rows
        ),
        "all_216_episodes_complete": bool(
            len(all_rows) == 216
            and all(row["decision_count"] == 50 for row in all_rows)
            and all(row["physical_step_count"] == 1250 for row in all_rows)
            and all(row["completed_by_time_limit"] for row in all_rows)
        ),
        "all_episodes_finite": all(row["all_finite"] for row in all_rows),
        "zero_numerical_failures": all(
            row["numerical_failure_count"] == 0 for row in all_rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in all_rows
        ),
        "exact_72_realizable_references": bool(
            len(references) == 72
            and all(
                row["selected_controller"] in CONTROLLER_NAMES
                for row in references
            )
        ),
    }
    source_paths = (
        config_path,
        CONTRACT,
        PHASE0_REPORT,
        PHASE0_DATASET,
        ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
        ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
        ROOT / "src" / "v10_policy" / "controllers.py",
        ROOT / "scripts" / "train_action_conditioned_small_recurrent_sac_v10.py",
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
        "scope": "training-split controller-realizable tracking reference audit",
        "contract": str(CONTRACT.resolve()),
        "heldout_inputs_used": False,
        "network_updates": 0,
        "training_replay_modified": False,
        "phase0_integrity": phase0_integrity,
        "controllers": controller_results,
        "controller_summaries": {
            result["name"]: _summarize_controller(result)
            for result in controller_results
        },
        "reference_selection_order": list(REFERENCE_TRACKING_ORDER),
        "reference_rows": references,
        "reference_summary": reference_summary,
        "provenance_rows": provenance_rows,
        "integrity_gates": integrity_gates,
        "all_integrity_gates_passed": bool(all(integrity_gates.values())),
        "reference_defined": bool(all(integrity_gates.values())),
        "constraint_budget_defined": False,
        "constrained_training_authorized": False,
        "model_retained": False,
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if args.preflight:
        result = preflight(config_path)
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0 if (
            result["phase0_integrity"]["phase0_dataset_hash_exact"]
            and result["scenario_count"] == 72
            and result["patient_case_count"] == 9
            and result["task_group_count"] == 8
            and result["reference_selection_self_test"]
            and result["report_absent"]
        ) else 2

    report = run(config_path)
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_integrity_gates_passed": report[
                    "all_integrity_gates_passed"
                ],
                "selected_controller_counts": report["reference_summary"][
                    "selected_controller_counts"
                ],
                "high_assistance_selected_for_all_scenarios": report[
                    "reference_summary"
                ]["high_assistance_selected_for_all_scenarios"],
                "constraint_budget_defined": report[
                    "constraint_budget_defined"
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
