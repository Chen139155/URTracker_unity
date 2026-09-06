"""Train fresh K6/K30/K60 conditions A then B under one frozen contract."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_final_balanced_72_level_rehabilitation as legacy  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as legacy_b  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract, ImpedanceParameters  # noqa: E402
from v10_bridge.observation_contract import ObservationContract, ObservationProfile  # noqa: E402
from v10_bridge.versions import ACTION_CONTRACT_VERSION, OBSERVATION_CONTRACT_VERSION  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402
from v10_env.approved_simulation import approved_simulation_config  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_FINAL_K30_K60_FRESH_AB_TRAINING_CONTRACT.md"
SUITE_OUTPUT = ROOT / "reports" / "E6E7_V10_FINAL_K30_K60_FRESH_AB"
SUITE_REPORT = SUITE_OUTPUT / "suite_report.json"
CONFIGURATION_REVISION = "V10-R20260813-01"
PARAMETER_MAPPING = "simulation_piecewise_k6_k30_k60"
CONDITIONS = {
    "A": {
        "output": ROOT / "reports" / "E6_V10_FINAL_K30_K60_MULTIMODAL_A",
        "profile": ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K.value,
        "expected_dim": 13,
    },
    "B": {
        "output": ROOT / "reports" / "E7_V10_FINAL_K30_K60_NO_GAZE_B",
        "profile": ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K.value,
        "expected_dim": 12,
    },
}


def config_for(condition: str) -> Any:
    return approved_simulation_config(condition)


def configure_legacy_paths(condition: str) -> None:
    output = Path(CONDITIONS[condition]["output"])
    legacy.CONTRACT = CONTRACT
    legacy.OUTPUT = output
    legacy.REPORT = output / "report.json"
    legacy.MANIFEST = output / "manifest.json"
    legacy.INVENTORY = output / "inventory.json"
    legacy.CHECKPOINT = output / "final_policy.checkpoint.pt"
    legacy.RESUME_STATE = output / "resume_state.pt"
    legacy.PROGRESS = output / "progress.json"


def _flatten(rows: Sequence[dict[str, Any]], field: str) -> np.ndarray:
    return np.asarray(
        [value for row in rows for value in row.get(field, [])], dtype=np.float64
    )


def phase_metrics(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    roles = {
        "recovery": {"measured_recovery", "therapy_tracking_override"},
        "confirmation": {"measured_confirmation_hold"},
        "maintenance": {"qualified_continuous_actor"},
    }
    by_patient: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        key = legacy.patient_key(episode["ability"], episode["response_branch"])
        target = by_patient.setdefault(key, {role: [] for role in roles})
        for row in episode["decision_trace"]:
            for role, branches in roles.items():
                if row["selection_mode"] in branches:
                    target[role].append(row)
                    break

    def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
        if not rows:
            return None
        residual = np.asarray([row["executed_delta_k"] for row in rows], dtype=np.float64)
        patient_support = _flatten(rows, "patient_active_task_support_trace_n")
        robot_support = _flatten(rows, "robot_task_support_trace_n")
        patient_power = _flatten(rows, "patient_active_task_power_trace_w")
        robot_power = _flatten(rows, "robot_task_power_trace_w")
        dt = 0.02
        denominator = float(np.sum(patient_support) + np.sum(robot_support))
        return {
            "decision_count": len(rows),
            "mean_residual": float(np.mean(residual)),
            "exact_upper_fraction": float(np.mean(np.isclose(residual, 1.2))),
            "median_tracking_error_m": float(
                np.median([row["block_median_tracking_error_m"] for row in rows])
            ),
            "patient_support_mean_n": float(np.mean(patient_support)),
            "patient_support_impulse_n_s": float(np.sum(patient_support) * dt),
            "patient_positive_power_mean_w": float(np.mean(patient_power)),
            "patient_positive_work_j": float(np.sum(patient_power) * dt),
            "robot_support_mean_n": float(np.mean(robot_support)),
            "robot_support_impulse_n_s": float(np.sum(robot_support) * dt),
            "robot_positive_power_mean_w": float(np.mean(robot_power)),
            "robot_positive_work_j": float(np.sum(robot_power) * dt),
            "patient_support_share": (
                float(np.sum(patient_support) / denominator) if denominator > 1e-12 else 0.0
            ),
        }

    patient_summaries: dict[str, dict[str, Any]] = {}
    for patient, values in by_patient.items():
        patient_summaries[patient] = {
            role: summarize(rows) for role, rows in values.items()
        }

    equal_weight: dict[str, Any] = {}
    for role in roles:
        available = [
            values[role]
            for values in patient_summaries.values()
            if values[role] is not None
        ]
        if not available:
            equal_weight[role] = None
            continue
        fields = [field for field in available[0] if field != "decision_count"]
        equal_weight[role] = {
            "patient_count": len(available),
            "decision_count": int(
                sum(int(value["decision_count"]) for value in available)
            ),
            **{
                field: float(np.mean([value[field] for value in available]))
                for field in fields
            },
        }
    return {"equal_patient_weight": equal_weight, "by_patient": patient_summaries}


def evaluate_stage(
    config: Any,
    learner: Any,
    *,
    split: str,
    scenarios: Sequence[Any],
    seed_base: int,
) -> dict[str, Any]:
    policy, policy_shard = legacy._evaluate_policy(
        config, learner, split=split, scenarios=scenarios, seed_base=seed_base
    )
    fixed, fixed_shard = legacy._evaluate_reference(
        config,
        split=split,
        name="fixed_k30",
        scenarios=scenarios,
        seed_base=seed_base,
    )
    rule, rule_shard = legacy._evaluate_reference(
        config,
        split=split,
        name="rule_aan",
        scenarios=scenarios,
        seed_base=seed_base,
    )
    policy_provenance = legacy.ability_eval._provenance(policy)
    fixed_provenance = legacy.ability_eval._provenance(fixed)
    rule_provenance = legacy.ability_eval._provenance(rule)
    phases = phase_metrics(policy)
    recovery = phases["equal_patient_weight"]["recovery"]
    maintenance = phases["equal_patient_weight"]["maintenance"]
    gates = {
        "all_sessions_complete_finite": all(
            row["completed_by_time_limit"]
            and row["finite"]
            and not row["numerical_failure"]
            for rows in (policy, fixed, rule)
            for row in rows
        ),
        "all_policy_sessions_recover": all(row["recovered_within_session"] for row in policy),
        "controllers_exactly_paired": policy_provenance == fixed_provenance == rule_provenance,
        "every_patient_has_recovery_and_maintenance": recovery is not None
        and maintenance is not None
        and recovery["patient_count"] == 9
        and maintenance["patient_count"] == 9,
        "recovery_action_exceeds_maintenance_action": recovery is not None
        and maintenance is not None
        and recovery["mean_residual"] > maintenance["mean_residual"],
        "no_robot_force_limit": all(
            row["robot_force_limit_count"] == 0
            for rows in (policy, fixed, rule)
            for row in rows
        ),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "split": split,
        "outcomes": {
            "policy": legacy._aggregate_by_patient(policy),
            "fixed_k30": legacy._aggregate_by_patient(fixed),
            "rule_aan": legacy._aggregate_by_patient(rule),
        },
        "policy_phase_metrics": phases,
        "provenance": policy_provenance,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "references_are_descriptive_not_retention_gates": True,
        "shards": [
            str(path.resolve()) for path in (policy_shard, fixed_shard, rule_shard)
        ],
    }


def long_stage(config: Any, learner: Any) -> dict[str, Any]:
    result = legacy._long_sessions(config, learner)
    rows: list[dict[str, Any]] = []
    for index in range(9):
        path = legacy.OUTPUT / "long_session_shards" / f"patient_{index:02d}" / "decision.jsonl.gz"
        import gzip

        with gzip.open(path, "rt", encoding="utf-8") as stream:
            decisions = [json.loads(line) for line in stream]
        if not decisions:
            continue
        rows.append(
            {
                "ability": float(decisions[0]["cell_key"].split("|")[0].split("=")[1]),
                "response_branch": decisions[0]["cell_key"].split("branch=")[1],
                "decision_trace": decisions,
            }
        )
    phases = phase_metrics(rows)
    recovery = phases["equal_patient_weight"]["recovery"]
    maintenance = phases["equal_patient_weight"]["maintenance"]
    dynamic_gates = {
        "all_patients_have_recovery_and_maintenance": recovery is not None
        and maintenance is not None
        and recovery["patient_count"] == 9
        and maintenance["patient_count"] == 9,
        "recovery_action_exceeds_maintenance_action": recovery is not None
        and maintenance is not None
        and recovery["mean_residual"] > maintenance["mean_residual"],
    }
    assert_patient_specific_primary_gates(dynamic_gates)
    result["policy_phase_metrics"] = phases
    result["dynamic_gates"] = dynamic_gates
    # The registered outer loop owns the 300 s budget. Gym's truncation flag is
    # false when that loop consumes the final sample itself, so completion must
    # be checked against the contracted decision and physical-sample budgets.
    result["gates"]["all_long_sessions_continue_deciding"] = all(
        row["decision_count"] == 600
        and row["physical_step_count"] == 15_000
        and row["finite"]
        and not row["numerical_failure"]
        for row in result["episodes"]
    )
    result["all_gates_passed"] = result["all_gates_passed"] and all(
        dynamic_gates.values()
    )
    result["all_gates_passed"] = all(result["gates"].values()) and all(
        dynamic_gates.values()
    )
    return result


def condition_preflight(condition: str) -> dict[str, Any]:
    configure_legacy_paths(condition)
    cfg = config_for(condition)
    base = ImpedanceParameters(
        k=np.full(2, cfg.base_k_n_per_m),
        d=np.full(2, cfg.base_d_n_s_per_m),
        m=np.full(2, cfg.base_m_kg),
    )
    contract = ActionContract(
        cfg.action_profile, parameter_mapping=cfg.impedance_parameter_mapping
    )
    anchors = {
        str(value): float(contract.map_to_parameters([value], base).k[0])
        for value in (-0.8, 0.0, 1.2)
    }
    profile = ObservationContract(cfg.observation_profile)
    structure = legacy.preflight()
    learner = legacy._new_learner(cfg, profile.dimension)
    gates = {
        "contract_exists": CONTRACT.is_file(),
        "legacy_72_level_structure_passes": structure["all_passed"],
        "observation_dimension_exact": profile.dimension
        == CONDITIONS[condition]["expected_dim"],
        "fresh_learner_has_zero_updates": learner.update_count == 0,
        "fresh_alpha_is_0p2": np.isclose(float(learner.alpha.detach()), 0.2),
        "mapping_anchors_are_k6_k30_k60": anchors
        == {"-0.8": 6.0, "0.0": 30.0, "1.2": 60.0},
        "simulation_protective_stiffness_disabled": not cfg.simulation_safety_layer_enabled,
        "ordinary_force_limit_is_30n": np.isclose(cfg.axis_force_limit_n, 30.0),
    }
    if condition == "B":
        a_order = ObservationContract(CONDITIONS["A"]["profile"]).order
        gates.update(
            {
                "B_is_exact_A_projection_without_gaze": profile.order == a_order[1:],
                "B_has_no_gaze_field": "e_c_norm" not in profile.order,
            }
        )
    assert_patient_specific_primary_gates(gates)
    return {
        "condition": condition,
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": cfg.observation_profile,
        "observation_order": profile.order,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": cfg.action_profile,
        "parameter_mapping": cfg.impedance_parameter_mapping,
        "mapping_anchors": anchors,
        "structure": structure,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def save_checkpoint(condition: str, cfg: Any, learner: Any, status: str) -> None:
    retained = status in {
        "final_multimodal_simulation_candidate",
        "final_no_gaze_simulation_candidate",
    }
    temporary = legacy.CHECKPOINT.with_suffix(".tmp")
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": cfg.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": cfg.action_profile,
            "parameter_mapping": cfg.impedance_parameter_mapping,
            "condition": condition,
            "status": status,
            "model_retained_for_simulation_comparison": retained,
            "model_retained_for_real_robot_deployment": False,
            "contract_sha256": legacy._sha256(CONTRACT),
            "runner_sha256": legacy._sha256(Path(__file__)),
            "history_steps": legacy.HISTORY_STEPS,
            "seeds": {
                "training": legacy.TRAIN_SEED,
                "exploration": legacy.EXPLORATION_SEED,
                "scheduler": legacy.SCHEDULER_SEED,
                "scenario": legacy.SCENARIO_SEED,
                "validation": legacy.VALIDATION_SEED,
                "test": legacy.TEST_SEED,
                "long": legacy.LONG_SEED,
            },
            "learner": learner.state_dict(),
        },
        temporary,
    )
    temporary.replace(legacy.CHECKPOINT)


def run_condition(condition: str) -> dict[str, Any]:
    configure_legacy_paths(condition)
    preflight = condition_preflight(condition)
    if not preflight["all_passed"]:
        raise RuntimeError(f"condition {condition} preflight failed")
    if legacy.REPORT.exists():
        existing = json.loads(legacy.REPORT.read_text(encoding="utf-8"))
        if existing.get("status") in {
            "final_multimodal_simulation_candidate",
            "final_no_gaze_simulation_candidate",
        }:
            return existing
        raise FileExistsError(f"condition {condition} report already exists")
    legacy.OUTPUT.mkdir(parents=True, exist_ok=True)
    cfg = config_for(condition)
    manifest = {
        "project": "V10",
        "condition": condition,
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": legacy._sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": legacy._sha256(Path(__file__)),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": cfg.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": cfg.action_profile,
        "parameter_mapping": cfg.impedance_parameter_mapping,
        "initialization": "fresh",
        "preflight": preflight,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    legacy._write_json(legacy.MANIFEST, manifest)
    started = time.perf_counter()
    learner = None
    try:
        learner, training = legacy._train(cfg)
        assert_patient_specific_primary_gates(training["integrity_gates"])
        validation = test = long = None
        if not training["all_integrity_gates_passed"]:
            status = "stopped_training_integrity_failure"
        else:
            validation = evaluate_stage(
                cfg,
                learner,
                split="validation",
                scenarios=legacy._evaluation_scenarios(
                    phases=legacy.VALIDATION_PHASES,
                    period=legacy.VALIDATION_PERIOD,
                    seed_namespace=legacy.VALIDATION_SEED,
                ),
                seed_base=legacy.VALIDATION_SEED,
            )
            if not validation["all_gates_passed"]:
                status = "stopped_validation_closed_loop_failure"
            else:
                test = evaluate_stage(
                    cfg,
                    learner,
                    split="test",
                    scenarios=legacy._evaluation_scenarios(
                        phases=legacy.TEST_PHASES,
                        period=legacy.TEST_PERIOD,
                        seed_namespace=legacy.TEST_SEED,
                    ),
                    seed_base=legacy.TEST_SEED,
                )
                if not test["all_gates_passed"]:
                    status = "stopped_final_test_closed_loop_failure"
                else:
                    long = long_stage(cfg, learner)
                    if long["all_gates_passed"]:
                        status = (
                            "final_multimodal_simulation_candidate"
                            if condition == "A"
                            else "final_no_gaze_simulation_candidate"
                        )
                    else:
                        status = "stopped_long_session_closed_loop_failure"
        save_checkpoint(condition, cfg, learner, status)
        report = {
            "project": "V10",
            "condition": condition,
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "scope": "fresh full 72-level K6/K30/K60 closed-loop training",
            "preflight": preflight,
            "training": training,
            "validation": validation,
            "test": test,
            "long_sessions": long,
            "references_are_descriptive_not_retention_gates": True,
            "model_retained_for_simulation_comparison": status.startswith("final_"),
            "model_retained_for_real_robot_deployment": False,
            "runtime_seconds": float(time.perf_counter() - started),
        }
        legacy._write_json(legacy.REPORT, report)
        manifest.update(
            {
                "status": status,
                "ended_at": datetime.now().astimezone().isoformat(),
                "runtime_seconds": report["runtime_seconds"],
                "checkpoint": str(legacy.CHECKPOINT.resolve()),
                "checkpoint_sha256": legacy._sha256(legacy.CHECKPOINT),
            }
        )
        legacy._write_json(legacy.MANIFEST, manifest)
        legacy._inventory()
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
        legacy._write_json(legacy.MANIFEST, manifest)
        if legacy.OUTPUT.exists():
            legacy._inventory()
        raise


def run_suite() -> dict[str, Any]:
    if SUITE_REPORT.exists():
        existing = json.loads(SUITE_REPORT.read_text(encoding="utf-8"))
        a_report = Path(CONDITIONS["A"]["output"]) / "report.json"
        a_status = (
            json.loads(a_report.read_text(encoding="utf-8")).get("status")
            if a_report.exists()
            else None
        )
        can_resume_b = (
            existing.get("status") == "stopped_on_first_failure"
            and existing.get("condition_B") is None
            and a_status == "final_multimodal_simulation_candidate"
            and not (Path(CONDITIONS["B"]["output"]) / "report.json").exists()
        )
        if not can_resume_b:
            raise FileExistsError("suite report already exists")
    SUITE_OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    a = run_condition("A")
    a_passed = a["status"] == "final_multimodal_simulation_candidate"
    b = run_condition("B") if a_passed else None
    b_passed = b is not None and b["status"] == "final_no_gaze_simulation_candidate"
    result = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "fresh_ab_complete" if a_passed and b_passed else "stopped_on_first_failure",
        "condition_A": {
            "status": a["status"],
            "report": str((Path(CONDITIONS["A"]["output"]) / "report.json").resolve()),
        },
        "condition_B": (
            {
                "status": b["status"],
                "report": str((Path(CONDITIONS["B"]["output"]) / "report.json").resolve()),
            }
            if b is not None
            else None
        ),
        "runtime_seconds": float(time.perf_counter() - started),
    }
    legacy._write_json(SUITE_REPORT, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = {condition: condition_preflight(condition) for condition in CONDITIONS}
        print(json.dumps(result, ensure_ascii=False, indent=2, default=legacy._json_default))
        return 0 if all(value["all_passed"] for value in result.values()) else 2
    result = run_suite()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "fresh_ab_complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
