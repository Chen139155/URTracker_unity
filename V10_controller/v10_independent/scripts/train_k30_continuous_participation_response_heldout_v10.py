"""Run the approved V10 participation-response-process holdout test."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_ability_axis_heldout_generalization_v10 as ability  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousTaskFirstSAC,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_CONTINUOUS_PARTICIPATION_RESPONSE_HELDOUT_CONTRACT.md"
PREFIX = ROOT / "reports" / "E1_K30_CONTINUOUS_PARTICIPATION_RESPONSE_HELDOUT"
REPORT = PREFIX.with_suffix(".json")
CHECKPOINT = PREFIX.with_suffix(".checkpoint.pt")
MANIFEST = PREFIX.with_suffix(".manifest.json")
PHYSICAL_NPZ = PREFIX.with_suffix(".physical_trace.npz")
PHYSICAL_JSONL = PREFIX.with_suffix(".physical_trace.jsonl.gz")
DECISION_NPZ = PREFIX.with_suffix(".decision_trace.npz")
DECISION_JSONL = PREFIX.with_suffix(".decision_trace.jsonl.gz")
EVENTS_CSV = PREFIX.with_suffix(".events.csv")
EPISODES_CSV = PREFIX.with_suffix(".episodes.csv")
TRAINING_CSV = PREFIX.with_suffix(".training.csv")
INVENTORY = PREFIX.with_suffix(".inventory.json")

OLD_REPORT = ROOT / "reports" / "E1_K30_CONTINUOUS_ABILITY_AXIS_HELDOUT_GENERALIZATION.json"
OLD_INVENTORY = ROOT / "reports" / "E1_K30_CONTINUOUS_ABILITY_AXIS_HELDOUT_GENERALIZATION.inventory.json"

TRAIN_ABILITIES = (0.20, 0.50, 0.80)
TRAIN_BRANCHES = (
    PatientResponseBranch.STABLE.value,
    PatientResponseBranch.PERSISTENT_LOW.value,
)
HELDOUT_BRANCH = PatientResponseBranch.CHALLENGE_RESPONSIVE.value
HELDOUT_ABILITY = 0.50
PHASES = tuple(float(value) for value in ability.PHASES)
TRAIN_GAZE = set(range(36))
VALIDATION_GAZE = set(range(36, 64))
TRAIN_SEED = 2026081031
TRAIN_SCHEDULER_SEED = 2026081032
TRAIN_SCENARIO_SEED = 2026081033
EXPLORATION_SEED = 2026081034
# These must match the immutable reference artifact exactly.
VALIDATION_SCHEDULER_SEED = ability.VALIDATION_SCHEDULER_SEED
VALIDATION_SCENARIO_SEED = ability.VALIDATION_SCENARIO_SEED
PAIRING_SEED = ability.PAIRING_SEED
HISTORY_STEPS = 8
TRAIN_EPISODES = 24
WARMUP_EPISODES = 6
UPDATES_PER_EPISODE = 32
EXPECTED_UPDATES = 608
PER_CELL_BATCH = 12
REPLAY_CAPACITY = 2048
VALIDATION_EPISODES = 4
TOLERANCE_M = 0.020

ARTIFACT_PATHS = (
    REPORT,
    CHECKPOINT,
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


def _configure_mechanism() -> None:
    mechanism.CONTRACT = CONTRACT
    mechanism.PREFIX = PREFIX
    mechanism.REPORT = REPORT
    mechanism.CHECKPOINT = CHECKPOINT
    mechanism.MANIFEST = MANIFEST
    mechanism.PHYSICAL_NPZ = PHYSICAL_NPZ
    mechanism.PHYSICAL_JSONL = PHYSICAL_JSONL
    mechanism.DECISION_NPZ = DECISION_NPZ
    mechanism.DECISION_JSONL = DECISION_JSONL
    mechanism.EVENTS_CSV = EVENTS_CSV
    mechanism.EPISODES_CSV = EPISODES_CSV
    mechanism.TRAINING_CSV = TRAINING_CSV
    mechanism.INVENTORY = INVENTORY
    mechanism.ARTIFACT_PATHS = ARTIFACT_PATHS
    mechanism.TRAIN_SEED = TRAIN_SEED
    mechanism.TRAIN_SCHEDULER_SEED = TRAIN_SCHEDULER_SEED
    mechanism.TRAIN_SCENARIO_SEED = TRAIN_SCENARIO_SEED
    mechanism.EXPLORATION_SEED = EXPLORATION_SEED
    mechanism.ABILITIES = TRAIN_ABILITIES
    mechanism.BRANCHES = TRAIN_BRANCHES
    mechanism.PHASES = PHASES
    mechanism.HISTORY_STEPS = HISTORY_STEPS
    mechanism.TRAIN_EPISODES = TRAIN_EPISODES
    mechanism.WARMUP_EPISODES = WARMUP_EPISODES
    mechanism.UPDATES_PER_EPISODE = UPDATES_PER_EPISODE
    mechanism.EXPECTED_UPDATES = EXPECTED_UPDATES
    mechanism.PER_CELL_BATCH = PER_CELL_BATCH
    mechanism.REPLAY_CAPACITY = REPLAY_CAPACITY
    mechanism.TOLERANCE_M = TOLERANCE_M


def _compact_episode(episode: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in episode.items() if key != "decision_trace"}


def _heldout_cell() -> str:
    return f"ability={HELDOUT_ABILITY:.2f}|branch={HELDOUT_BRANCH}"


def _canonical_provenance(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "cell_key": str(row["cell_key"]),
        "initial_phase_rad": float(row["initial_phase_rad"]),
        "episode_seed": int(row["episode_seed"]),
        "gaze_source_sequence_index": int(row["gaze_source_sequence_index"]),
        "gaze_source_start_index": int(row["gaze_source_start_index"]),
    }


def _old_reference_payload() -> dict[str, Any]:
    source = json.loads(OLD_REPORT.read_text(encoding="utf-8"))
    inventory = json.loads(OLD_INVENTORY.read_text(encoding="utf-8"))
    report_entry = next(
        (
            row
            for row in inventory["artifacts"]
            if Path(row["path"]).resolve() == OLD_REPORT.resolve()
        ),
        None,
    )
    selected: dict[str, Any] = {}
    for controller in ("fixed_k30", "rule_aan"):
        episodes = [
            dict(row)
            for row in source["validation"][controller]["episodes"]
            if row["response_branch"] == HELDOUT_BRANCH
            and math.isclose(float(row["cell_key"].split("|")[0].split("=")[1]), HELDOUT_ABILITY)
        ]
        provenance = [
            _canonical_provenance(row)
            for row in source["provenance"][controller]
            if row["cell_key"] == _heldout_cell()
        ]
        selected[controller] = {"episodes": episodes, "provenance": provenance}
    return {
        "source": source,
        "inventory": inventory,
        "report_entry": report_entry,
        "controllers": selected,
        "report_sha256": _sha256(OLD_REPORT),
        "inventory_sha256": _sha256(OLD_INVENTORY),
    }


def _validation_source_map(config: Any) -> list[dict[str, Any]]:
    env = ability._validation_env(config, record=False)
    rows: list[dict[str, Any]] = []
    try:
        for index in range(ability.VALIDATION_EPISODES):
            _, info = env.reset(
                seed=VALIDATION_SCHEDULER_SEED if index == 0 else None
            )
            if str(info["training_response_branch"]) != HELDOUT_BRANCH:
                continue
            rows.append(
                {
                    "cell_key": _heldout_cell(),
                    "initial_phase_rad": float(info["initial_phase_rad"]),
                    "episode_seed": int(info["training_episode_seed"]),
                    "gaze_source_sequence_index": int(
                        info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        info["training_gaze_source_start_index"]
                    ),
                    "candidate_recovery_candidate_count": int(
                        info["candidate_recovery_candidate_count"]
                    ),
                }
            )
    finally:
        env.close()
    return rows


class _HeldoutOnlyEnv:
    """Consume the immutable 12-scenario schedule but expose only held-out rows."""

    def __init__(self, config: Any, *, record: bool) -> None:
        self.env = ability._validation_env(config, record=record)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, *, seed: int | None = None):
        current_seed = seed
        while True:
            observation, info = self.env.reset(seed=current_seed)
            current_seed = None
            if str(info["training_response_branch"]) == HELDOUT_BRANCH:
                return observation, info

    def step(self, action: np.ndarray):
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


def preflight() -> dict[str, Any]:
    _configure_mechanism()
    mechanism_result = mechanism.preflight()
    config = k30._temporary_k30_config()
    first = _validation_source_map(config)
    second = _validation_source_map(config)
    old = _old_reference_payload()
    old_fixed = old["controllers"]["fixed_k30"]["provenance"]
    old_rule = old["controllers"]["rule_aan"]["provenance"]
    comparable_first = [
        {key: value for key, value in row.items() if key != "candidate_recovery_candidate_count"}
        for row in first
    ]
    phases = {round(row["initial_phase_rad"], 12) for row in first}
    report_entry = old["report_entry"]
    source = old["source"]
    gates = {
        "mechanism_interface_and_recording_preflight": mechanism_result["all_passed"],
        "six_training_cells_declared": len(mechanism._declared_cells()) == 6,
        "training_cells_exclude_heldout_response": all(
            HELDOUT_BRANCH not in cell for cell in mechanism._declared_cells()
        ),
        "training_cycles_cover_six_cells": all(
            len(mechanism._training_cycle_scenarios(cycle)) == 6
            for cycle in range(len(PHASES))
        ),
        "four_heldout_sessions_declared": len(first) == VALIDATION_EPISODES,
        "heldout_four_phases": phases == {round(value, 12) for value in PHASES},
        "heldout_sources_in_declared_range": all(
            row["gaze_source_sequence_index"] in VALIDATION_GAZE for row in first
        ),
        "heldout_recovery_candidates_exist": all(
            row["candidate_recovery_candidate_count"] > 0 for row in first
        ),
        "heldout_mapping_deterministic": first == second,
        "train_validation_sources_disjoint": TRAIN_GAZE.isdisjoint(VALIDATION_GAZE),
        "old_reference_report_passed": bool(source.get("all_gates_passed")),
        "old_reference_contract_compatible": source.get("configuration_revision") == CONFIGURATION_REVISION
        and source.get("observation_contract") == OBSERVATION_CONTRACT_VERSION
        and source.get("action_contract") == ACTION_CONTRACT_VERSION
        and source.get("observation_profile") == config.observation_profile
        and source.get("action_profile") == config.action_profile,
        "old_reference_report_hash_matches_inventory": report_entry is not None
        and report_entry.get("sha256") == old["report_sha256"],
        "old_references_exactly_paired": old_fixed == old_rule == comparable_first,
        "exact_four_reference_rows_per_controller": all(
            len(old["controllers"][name]["episodes"]) == VALIDATION_EPISODES
            for name in ("fixed_k30", "rule_aan")
        ),
    }
    return {
        "gates": gates,
        "all_passed": all(gates.values()),
        "mechanism_preflight": mechanism_result,
        "heldout_source_map": first,
        "reused_reference": {
            "report": str(OLD_REPORT.resolve()),
            "report_sha256": old["report_sha256"],
            "inventory": str(OLD_INVENTORY.resolve()),
            "inventory_sha256": old["inventory_sha256"],
        },
    }


def _evaluate_continuous(
    config: Any,
    learner: ContinuousTaskFirstSAC,
    recorder: mechanism.RunRecorder,
) -> list[dict[str, Any]]:
    env = _HeldoutOnlyEnv(config, record=True)
    episodes: list[dict[str, Any]] = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            episodes.append(
                mechanism._run_episode(
                    env=env,
                    config=config,
                    learner=learner,
                    replay=None,
                    recorder=recorder,
                    episode_index=episode_index,
                    split="validation_continuous_heldout_response",
                    exploration_targets=None,
                    deterministic=True,
                    reset_seed=(
                        VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
                    ),
                )
            )
    finally:
        env.close()
    return episodes


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate an empty outcome set")
    numeric = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and key
        not in {
            "episode_index",
            "episode_seed",
            "gaze_source_sequence_index",
            "gaze_source_start_index",
            "initial_phase_rad",
        }
    ]
    aggregate = {
        f"equal_weight_mean_{key}": float(np.mean([row[key] for row in rows]))
        for key in numeric
        if all(row.get(key) is not None for row in rows)
    }
    by_phase = {
        str(row["initial_phase_rad"]): {
            key: row[key]
            for key in (
                "effective_patient_task_support_n",
                "effective_robot_task_support_n",
                "qualified_fraction",
                "recovery_time_seconds",
                "normalized_excess_error_area_seconds",
                "speed_mean_mps",
                "speed_p95_mps",
            )
        }
        for row in rows
    }
    return {"episodes": rows, "aggregate": aggregate, "by_phase": by_phase}


def _save_checkpoint(config: Any, learner: ContinuousTaskFirstSAC, status: str) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "continuous participation-response-process holdout evidence",
            "status": status,
            "model_retained_for_deployment": False,
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "history_steps": HISTORY_STEPS,
            "train_abilities": TRAIN_ABILITIES,
            "train_branches": TRAIN_BRANCHES,
            "heldout_ability": HELDOUT_ABILITY,
            "heldout_branch": HELDOUT_BRANCH,
            "seeds": {
                "training": TRAIN_SEED,
                "scheduler": TRAIN_SCHEDULER_SEED,
                "scenario": TRAIN_SCENARIO_SEED,
                "exploration": EXPLORATION_SEED,
                "validation_scheduler": VALIDATION_SCHEDULER_SEED,
                "validation_scenario": VALIDATION_SCENARIO_SEED,
                "pairing": PAIRING_SEED,
            },
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )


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
    _configure_mechanism()
    existing = [str(path) for path in ARTIFACT_PATHS if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite artifacts: " + ", ".join(existing))
    preflight_result = preflight()
    if not preflight_result["all_passed"]:
        raise RuntimeError("preflight failed before formal collection")
    torch.set_num_threads(1)
    started = time.perf_counter()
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
        "seeds": {
            "training": TRAIN_SEED,
            "scheduler": TRAIN_SCHEDULER_SEED,
            "scenario": TRAIN_SCENARIO_SEED,
            "exploration": EXPLORATION_SEED,
            "validation_scheduler": VALIDATION_SCHEDULER_SEED,
            "validation_scenario": VALIDATION_SCENARIO_SEED,
            "pairing": PAIRING_SEED,
        },
        "reused_reference": preflight_result["reused_reference"],
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "preflight": preflight_result,
    }
    _write_json(MANIFEST, manifest)
    recorder = mechanism.RunRecorder()
    config = k30._temporary_k30_config()
    learner: ContinuousTaskFirstSAC | None = None
    try:
        learner, training = mechanism._train(config, recorder)
        training_passed = all(training["integrity_gates"].values())
        _save_checkpoint(
            config,
            learner,
            "training_structure_passed" if training_passed else "training_structure_failed",
        )
        if not training_passed:
            report = {
                "project": "V10",
                "status": "stopped_training_integrity_failure",
                "all_gates_passed": False,
                "preflight": preflight_result,
                "training": training,
            }
        else:
            continuous_episodes = _evaluate_continuous(config, learner, recorder)
            continuous_rows = [ability._episode_outcomes(row) for row in continuous_episodes]
            old = _old_reference_payload()
            fixed_rows = old["controllers"]["fixed_k30"]["episodes"]
            rule_rows = old["controllers"]["rule_aan"]["episodes"]
            outcomes = {
                "continuous": _aggregate_rows(continuous_rows),
                "fixed_k30_reused": _aggregate_rows(fixed_rows),
                "rule_aan_reused": _aggregate_rows(rule_rows),
            }
            continuous_provenance = [
                _canonical_provenance(row) for row in continuous_episodes
            ]
            fixed_provenance = old["controllers"]["fixed_k30"]["provenance"]
            rule_provenance = old["controllers"]["rule_aan"]["provenance"]
            audits = [row["candidate_response_audit"] for row in continuous_episodes]
            training_cells = set(training["cell_episode_counts"])
            training_gaze = set(training["gaze_sources"])
            validation_gaze = {
                row["gaze_source_sequence_index"] for row in continuous_rows
            }
            integrity = {
                "training_integrity_complete": training_passed,
                "exact_four_frozen_heldout_sessions": len(continuous_episodes)
                == VALIDATION_EPISODES,
                "all_validation_sessions_complete_finite": all(
                    row["completed_by_time_limit"]
                    and row["finite"]
                    and not row["numerical_failure"]
                    for row in continuous_episodes
                ),
                "no_validation_robot_force_limit": all(
                    row["robot_force_limit_count"] == 0
                    for row in continuous_episodes
                ),
                "new_policy_exactly_paired_to_reused_references": continuous_provenance
                == fixed_provenance
                == rule_provenance,
                "heldout_response_absent_from_training": all(
                    HELDOUT_BRANCH not in cell for cell in training_cells
                ),
                "all_three_abilities_represented_in_training": {
                    float(cell.split("|")[0].split("=")[1]) for cell in training_cells
                }
                == set(TRAIN_ABILITIES),
                "training_endpoints_have_no_false_response_trigger": bool(
                    training["response_coverage"][
                        "stable_and_persistent_have_no_false_trigger"
                    ]
                ),
                "training_validation_gaze_sources_disjoint": training_gaze.isdisjoint(
                    validation_gaze
                ),
                "validation_gaze_sources_in_declared_range": validation_gaze.issubset(
                    VALIDATION_GAZE
                ),
                "all_ordered_new_traces_complete": recorder.decision_count
                == (TRAIN_EPISODES + VALIDATION_EPISODES) * 50
                and recorder.physical_count
                == (TRAIN_EPISODES + VALIDATION_EPISODES) * 1250,
                "reused_reference_hash_still_matches_preflight": _sha256(OLD_REPORT)
                == preflight_result["reused_reference"]["report_sha256"],
            }
            response_coverage = {
                "all_audit_traces_present": all(
                    row["response_audit_trace_present"] for row in audits
                ),
                "all_sessions_response_eligible": all(
                    row["response_eligible"] for row in audits
                ),
                "all_sessions_response_triggered": all(
                    row["response_triggered"] for row in audits
                ),
                "all_recovery_splices_recorded": all(
                    row["recovery_splice_recorded"] for row in audits
                ),
                "all_recovery_splices_continuous": all(
                    row["recovery_splice_continuity_passed"] for row in audits
                ),
            }
            key = "equal_weight_mean_effective_patient_task_support_n"
            continuous_patient = outcomes["continuous"]["aggregate"][key]
            fixed_patient = outcomes["fixed_k30_reused"]["aggregate"][key]
            rule_patient = outcomes["rule_aan_reused"]["aggregate"][key]
            scientific = {
                "heldout_effective_patient_contribution_not_lower_than_stronger_reference": continuous_patient
                >= max(fixed_patient, rule_patient),
                "frozen_policy_recovers_and_executes_therapy_actor_in_every_session": all(
                    row["recovered_within_session"]
                    and row["entered_therapy"]
                    and row["executed_feasible_actor_proposal"]
                    for row in continuous_episodes
                ),
                "policy_continues_closed_loop_after_response": all(
                    any(event.get("response_triggered") for event in [row["candidate_response_audit"]])
                    and row["decision_count"] == 50
                    for row in continuous_episodes
                ),
            }
            all_declared = {**integrity, **response_coverage, **scientific}
            assert_patient_specific_primary_gates(all_declared)
            passed = all(all_declared.values())
            _save_checkpoint(
                config,
                learner,
                "participation_response_holdout_passed"
                if passed
                else "participation_response_holdout_failed",
            )
            report = {
                "project": "V10",
                "created_at": datetime.now().astimezone().isoformat(),
                "status": "passed" if passed else "stopped_scientific_failure",
                "scope": "continuous participation-response-process holdout",
                "contract": str(CONTRACT.resolve()),
                "contract_sha256": _sha256(CONTRACT),
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "preflight": preflight_result,
                "training": training,
                "validation": outcomes,
                "validation_response_audits": audits,
                "provenance": {
                    "continuous": continuous_provenance,
                    "fixed_k30_reused": fixed_provenance,
                    "rule_aan_reused": rule_provenance,
                },
                "reused_reference": preflight_result["reused_reference"],
                "integrity_gates": integrity,
                "response_coverage_gates": response_coverage,
                "scientific_gates": scientific,
                "all_training_gates_passed": training_passed,
                "all_validation_integrity_gates_passed": all(integrity.values()),
                "all_response_coverage_gates_passed": all(response_coverage.values()),
                "all_scientific_gates_passed": all(scientific.values()),
                "all_gates_passed": passed,
                "model_retained_for_deployment": False,
                "checkpoint_scope": "participation-response-process holdout evidence",
                "runtime_seconds": float(time.perf_counter() - started),
                "next_step_policy": (
                    "design small joint ability-response holdout confirmation"
                    if passed
                    else "stop; no tuning or scientific rerun"
                ),
            }
        _write_json(REPORT, report)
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
        recorder.close()
        if REPORT.exists():
            final = json.loads(REPORT.read_text(encoding="utf-8"))
            manifest.update(
                {
                    "status": final["status"],
                    "ended_at": datetime.now().astimezone().isoformat(),
                    "runtime_seconds": float(time.perf_counter() - started),
                    "all_gates_passed": bool(final.get("all_gates_passed", False)),
                }
            )
            _write_json(MANIFEST, manifest)
        _inventory(
            [
                REPORT,
                CHECKPOINT,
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
                "physical_rows": recorder.physical_count,
                "decision_rows": recorder.decision_count,
                "episode_rows": len(recorder.episodes),
                "training_rows": len(recorder.training),
                "event_rows": len(recorder.events),
                "reused_reference_episode_rows": 8,
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight()
        print(json.dumps(result, indent=2, default=_json_default))
        return 0 if result["all_passed"] else 2
    report = run()
    summary = {
        "status": report["status"],
        "all_gates_passed": report.get("all_gates_passed", False),
        "failed_training_gates": [
            name
            for name, passed in report.get("training", {})
            .get("integrity_gates", {})
            .items()
            if not passed
        ],
        "failed_integrity_gates": [
            name
            for name, passed in report.get("integrity_gates", {}).items()
            if not passed
        ],
        "failed_response_coverage_gates": [
            name
            for name, passed in report.get("response_coverage_gates", {}).items()
            if not passed
        ],
        "failed_scientific_gates": [
            name
            for name, passed in report.get("scientific_gates", {}).items()
            if not passed
        ],
        "report": str(REPORT),
        "checkpoint": str(CHECKPOINT),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report.get("all_gates_passed", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
