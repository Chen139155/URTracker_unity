"""Run the approved V10 response-confirmation-time interpolation experiment."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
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
import train_k30_continuous_participation_response_heldout_v10 as prior  # noqa: E402
import train_k30_nine_patient_shared_policy_pilot_v10 as previous  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import PatientResponseBranch  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    ActionConditionedScenario,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousTaskFirstSAC,
    EqualCellContinuousReplay,
)
from v10_candidates.cost_bearing_replay import TrackingCostActionRepeatWrapper  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.complete_session import decision_repeat_steps  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_CONTINUOUS_RESPONSE_TIME_INTERPOLATION_CONTRACT.md"
PREFIX = ROOT / "reports" / "E1_K30_CONTINUOUS_RESPONSE_TIME_INTERPOLATION"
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
CONTROLLABILITY_REPORT = ROOT / "reports" / "E0_K30_PARTICIPATION_RESPONSE_CONTROLLABILITY_PREFLIGHT.json"

TRAIN_ABILITIES = (0.20, 0.50, 0.80)
TRAIN_CONFIRMATIONS = (0.25, 0.75)
HELDOUT_ABILITY = 0.50
HELDOUT_CONFIRMATION = 0.50
BRANCH = PatientResponseBranch.CHALLENGE_RESPONSIVE.value
PHASES = tuple(float(value) for value in ability.PHASES)
TRAIN_GAZE = set(range(36))
VALIDATION_GAZE = set(range(36, 64))
TRAIN_SEED = 2026081041
TRAIN_SCHEDULER_SEED = 2026081042
TRAIN_SCENARIO_SEED = 2026081043
EXPLORATION_SEED = 2026081044
VALIDATION_SCHEDULER_SEED = ability.VALIDATION_SCHEDULER_SEED
VALIDATION_SCENARIO_SEED = ability.VALIDATION_SCENARIO_SEED
PAIRING_SEED = ability.PAIRING_SEED
HISTORY_STEPS = 8
TRAIN_EPISODES = 24
CAUSAL_COVERAGE_EPISODES = 12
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
    mechanism.HISTORY_STEPS = HISTORY_STEPS
    mechanism.TOLERANCE_M = TOLERANCE_M


def _cell_key(ability_value: float, confirmation: float) -> str:
    return mechanism._cell_key(ability_value, BRANCH, confirmation)


def _declared_cells() -> tuple[str, ...]:
    return tuple(
        _cell_key(ability_value, confirmation)
        for confirmation in TRAIN_CONFIRMATIONS
        for ability_value in TRAIN_ABILITIES
    )


def _all_training_scenarios() -> tuple[ActionConditionedScenario, ...]:
    scenarios: list[ActionConditionedScenario] = []
    scenario_id = 0
    for phase_index, phase in enumerate(PHASES):
        declared_seed = int(
            np.random.SeedSequence(
                [TRAIN_SCENARIO_SEED, phase_index]
            ).generate_state(1, dtype=np.uint64)[0]
            % np.uint64(np.iinfo(np.int64).max)
        )
        for confirmation in TRAIN_CONFIRMATIONS:
            for ability_value in TRAIN_ABILITIES:
                scenarios.append(
                    ActionConditionedScenario(
                        scenario_id=scenario_id,
                        group_id=4_001 + phase_index,
                        seed=declared_seed,
                        ability=ability_value,
                        response_branch=BRANCH,
                        low_recruitment_fraction=0.50,
                        initial_phase_rad=phase,
                        trajectory_period_seconds=previous.PERIOD_SECONDS,
                        response_confirmation_seconds=confirmation,
                        initial_tracking_error_m=previous.INITIAL_ERROR_M,
                        initial_endpoint_at_trajectory_center=True,
                    )
                )
                scenario_id += 1
    return tuple(scenarios)


def _training_cycle_scenarios(cycle_index: int) -> tuple[ActionConditionedScenario, ...]:
    all_scenarios = _all_training_scenarios()
    selected: list[ActionConditionedScenario] = []
    for cell_index, cell in enumerate(_declared_cells()):
        phase = float(PHASES[(cell_index + cycle_index) % len(PHASES)])
        matches = [
            scenario
            for scenario in all_scenarios
            if _cell_key(
                scenario.ability, float(scenario.response_confirmation_seconds)
            )
            == cell
            and np.isclose(scenario.initial_phase_rad, phase)
        ]
        if len(matches) != 1:
            raise RuntimeError("response-time cycle scenario mapping is not unique")
        selected.append(matches[0])
    return tuple(selected)


def _cycle_scheduler_seed(cycle_index: int) -> int:
    return int(
        np.random.SeedSequence(
            [TRAIN_SCHEDULER_SEED, cycle_index]
        ).generate_state(1, dtype=np.uint32)[0]
    )


def _cycle_env(config: Any, cycle_index: int, *, record: bool):
    wrapped = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=_cycle_scheduler_seed(cycle_index),
        scenarios=_training_cycle_scenarios(cycle_index),
        allowed_gaze_trials=TRAIN_GAZE,
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision, repeat_steps
        ),
        record_paper_physical_trace=record,
    )


def _source_map(config: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cycle_index in range(len(PHASES)):
        env = _cycle_env(config, cycle_index, record=False)
        try:
            for local_index in range(len(_declared_cells())):
                _, info = env.reset(
                    seed=(
                        _cycle_scheduler_seed(cycle_index)
                        if local_index == 0
                        else None
                    )
                )
                rows.append(
                    {
                        "cycle_index": cycle_index,
                        "cell_key": _cell_key(
                            float(info["episode_initial_ability"]),
                            float(info["training_response_confirmation_seconds"]),
                        ),
                        "initial_phase_rad": float(info["initial_phase_rad"]),
                        "episode_seed": int(info["training_episode_seed"]),
                        "source_sequence_index": int(
                            info["training_gaze_source_sequence_index"]
                        ),
                        "source_start_index": int(
                            info["training_gaze_source_start_index"]
                        ),
                        "recovery_candidate_count": int(
                            info["candidate_recovery_candidate_count"]
                        ),
                        "response_confirmation_seconds": float(
                            info["candidate_response_confirmation_seconds"]
                        ),
                    }
                )
        finally:
            env.close()
    return rows


def preflight() -> dict[str, Any]:
    _configure_mechanism()
    config = k30._temporary_k30_config()
    mapping = _source_map(config)
    cells = Counter(row["cell_key"] for row in mapping)
    phases = {
        cell: Counter(
            round(row["initial_phase_rad"], 12)
            for row in mapping
            if row["cell_key"] == cell
        )
        for cell in _declared_cells()
    }
    old = prior._old_reference_payload()
    old_fixed = old["controllers"]["fixed_k30"]["provenance"]
    old_rule = old["controllers"]["rule_aan"]["provenance"]
    validation_map = prior._validation_source_map(config)
    comparable_validation = [
        {
            key: value
            for key, value in row.items()
            if key != "candidate_recovery_candidate_count"
        }
        for row in validation_map
    ]
    controllability = json.loads(CONTROLLABILITY_REPORT.read_text(encoding="utf-8"))
    probe = _cycle_env(config, 0, record=False)
    observation_fields = tuple(probe.unwrapped.observation_contract.order)
    probe.close()
    gates = {
        "controllability_preflight_passed": bool(controllability["all_gates_passed"]),
        "exact_six_declared_cells": len(_declared_cells()) == 6,
        "exact_twenty_four_source_rows": len(mapping) == TRAIN_EPISODES,
        "every_cell_has_four_episodes": len(cells) == 6 and set(cells.values()) == {4},
        "every_cell_has_four_phases_once": all(
            len(counts) == 4 and set(counts.values()) == {1}
            for counts in phases.values()
        ),
        "training_sources_in_declared_pool": all(
            row["source_sequence_index"] in TRAIN_GAZE for row in mapping
        ),
        "all_training_sources_have_recovery_candidates": all(
            row["recovery_candidate_count"] > 0 for row in mapping
        ),
        "only_approved_endpoint_confirmations": {
            row["response_confirmation_seconds"] for row in mapping
        }
        == set(TRAIN_CONFIRMATIONS),
        "train_validation_sources_disjoint": TRAIN_GAZE.isdisjoint(VALIDATION_GAZE),
        "old_reference_contract_compatible": old["source"].get(
            "configuration_revision"
        )
        == CONFIGURATION_REVISION
        and old["source"].get("observation_contract")
        == OBSERVATION_CONTRACT_VERSION
        and old["source"].get("action_contract") == ACTION_CONTRACT_VERSION,
        "old_references_exactly_pair_validation": old_fixed
        == old_rule
        == comparable_validation,
        "network_observation_remains_thirteen_deployable_fields": len(
            observation_fields
        )
        == 13
        and all(
            token not in "|".join(observation_fields)
            for token in ("ability", "confirmation", "branch", "response_triggered")
        ),
        "causal_coverage_schedule_is_twelve_then_twelve": CAUSAL_COVERAGE_EPISODES
        == 12
        and TRAIN_EPISODES - CAUSAL_COVERAGE_EPISODES == 12,
        "registered_update_count_derived": (
            TRAIN_EPISODES - WARMUP_EPISODES + 1
        )
        * UPDATES_PER_EPISODE
        == EXPECTED_UPDATES,
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "gates": gates,
        "all_passed": all(gates.values()),
        "training_source_map": mapping,
        "observation_fields": observation_fields,
        "reused_reference": {
            "report": str(OLD_REPORT.resolve()),
            "report_sha256": old["report_sha256"],
            "inventory": str(prior.OLD_INVENTORY.resolve()),
            "inventory_sha256": old["inventory_sha256"],
        },
    }


def _compact_episode(episode: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in episode.items() if key != "decision_trace"}


def _train(
    config: Any, recorder: mechanism.RunRecorder
) -> tuple[ContinuousTaskFirstSAC, dict[str, Any]]:
    probe = _cycle_env(config, 0, record=False)
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    contract = ActionContract(config.action_profile)
    learner = ContinuousTaskFirstSAC(
        observation_dim,
        action_contract=contract,
        seed=TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
    )
    cells = _declared_cells()
    replay = EqualCellContinuousReplay(
        observation_dim,
        HISTORY_STEPS,
        cells,
        capacity=REPLAY_CAPACITY,
        seed=TRAIN_SEED,
    )
    episodes: list[dict[str, Any]] = []
    sampled_counts = Counter()
    update_rows: list[dict[str, Any]] = []
    first_update_after_episode: int | None = None
    for cycle_index in range(len(PHASES)):
        env = _cycle_env(config, cycle_index, record=True)
        try:
            for local_index in range(len(cells)):
                episode_index = cycle_index * len(cells) + local_index
                episode = mechanism._run_episode(
                    env=env,
                    config=config,
                    learner=learner,
                    replay=replay,
                    recorder=recorder,
                    episode_index=episode_index,
                    split="training",
                    exploration_targets=None,
                    deterministic=False,
                    reset_seed=(
                        _cycle_scheduler_seed(cycle_index)
                        if local_index == 0
                        else None
                    ),
                    causal_coverage=episode_index < CAUSAL_COVERAGE_EPISODES,
                )
                episodes.append(episode)
                if episode_index >= WARMUP_EPISODES - 1:
                    if first_update_after_episode is None:
                        first_update_after_episode = episode_index
                    for _ in range(UPDATES_PER_EPISODE):
                        batch = replay.sample_equal(PER_CELL_BATCH)
                        sampled_counts.update(batch.cell_keys)
                        update = learner.update(batch)
                        row = {
                            "update_index": learner.update_count,
                            "after_episode_index": episode_index,
                            **asdict(update),
                            **{
                                f"sample_count__{cell}": batch.cell_keys.count(cell)
                                for cell in cells
                            },
                        }
                        update_rows.append(row)
                        recorder.training.append(row)
                        if not update.all_finite:
                            raise RuntimeError("response-time learner update became non-finite")
        finally:
            env.close()

    cell_episode_counts = Counter(row["cell_key"] for row in episodes)
    cell_transition_counts = Counter(
        {
            cell: sum(
                row["decision_count"] for row in episodes if row["cell_key"] == cell
            )
            for cell in cells
        }
    )
    cell_phase_counts = {
        cell: Counter(
            round(float(row["initial_phase_rad"]), 12)
            for row in episodes
            if row["cell_key"] == cell
        )
        for cell in cells
    }
    warmup_cells = Counter(row["cell_key"] for row in episodes[:WARMUP_EPISODES])
    causal_episodes = episodes[:CAUSAL_COVERAGE_EPISODES]
    causal_audits = [row["candidate_response_audit"] for row in causal_episodes]
    causal_cell_counts = Counter(row["cell_key"] for row in causal_episodes)
    actor_episodes = episodes[CAUSAL_COVERAGE_EPISODES:]
    actor_trigger_counts = Counter(
        row["cell_key"]
        for row in actor_episodes
        if row["candidate_response_audit"]["response_triggered"]
    )
    gaze_sources = {int(row["gaze_source_sequence_index"]) for row in episodes}
    integrity = {
        "exact_complete_training_episodes": len(episodes) == TRAIN_EPISODES
        and all(row["completed_by_time_limit"] for row in episodes),
        "exact_training_decisions": sum(row["decision_count"] for row in episodes)
        == TRAIN_EPISODES * 50,
        "exact_training_physical_samples": sum(
            row["physical_step_count"] for row in episodes
        )
        == TRAIN_EPISODES * 1250,
        "all_training_values_finite": all(
            row["finite"] and not row["numerical_failure"] for row in episodes
        )
        and all(row["all_finite"] for row in update_rows),
        "no_training_robot_force_limit": all(
            row["robot_force_limit_count"] == 0 for row in episodes
        ),
        "six_cells_equal_four_episodes": len(cell_episode_counts) == 6
        and set(cell_episode_counts.values()) == {4},
        "six_cells_equal_two_hundred_transitions": len(cell_transition_counts) == 6
        and set(cell_transition_counts.values()) == {200},
        "four_phases_once_per_cell": all(
            len(counts) == 4 and set(counts.values()) == {1}
            for counts in cell_phase_counts.values()
        ),
        "warmup_zero_update_one_episode_per_cell": first_update_after_episode
        == WARMUP_EPISODES - 1
        and len(warmup_cells) == 6
        and set(warmup_cells.values()) == {1},
        "causal_coverage_two_episodes_per_cell": len(causal_cell_counts) == 6
        and set(causal_cell_counts.values()) == {2},
        "all_causal_coverage_episodes_realized_response": all(
            audit["response_eligible"]
            and audit["response_triggered"]
            and audit["recovery_splice_recorded"]
            and audit["recovery_splice_continuity_passed"]
            for audit in causal_audits
        ),
        "exact_joint_updates": learner.update_count == EXPECTED_UPDATES,
        "every_update_samples_twelve_per_cell": all(
            sampled_counts[cell] == EXPECTED_UPDATES * PER_CELL_BATCH
            for cell in cells
        ),
        "replay_contains_all_transitions": len(replay) == TRAIN_EPISODES * 50,
        "training_sources_isolated": gaze_sources.issubset(TRAIN_GAZE),
        "training_ordered_trace_complete": all(
            row["decision_count"] == 50
            and all(
                item["physical_trace_row_count"] == 25
                for item in row["decision_trace"]
            )
            for row in episodes
        ),
    }
    assert_patient_specific_primary_gates(integrity)
    return learner, {
        "episode_count": len(episodes),
        "decision_count": sum(row["decision_count"] for row in episodes),
        "physical_sample_count": sum(row["physical_step_count"] for row in episodes),
        "replay_size": len(replay),
        "joint_update_count": learner.update_count,
        "first_update_after_episode_index": first_update_after_episode,
        "cell_episode_counts": dict(cell_episode_counts),
        "cell_transition_counts": dict(cell_transition_counts),
        "cell_phase_counts": {
            cell: {str(key): value for key, value in counts.items()}
            for cell, counts in cell_phase_counts.items()
        },
        "replay_sample_counts": dict(sampled_counts),
        "gaze_sources": sorted(gaze_sources),
        "causal_coverage_episode_count": len(causal_episodes),
        "causal_coverage_cell_counts": dict(causal_cell_counts),
        "actor_only_trigger_counts": dict(actor_trigger_counts),
        "final_update": update_rows[-1],
        "integrity_gates": integrity,
        "episodes": [_compact_episode(row) for row in episodes],
    }


def _save_checkpoint(config: Any, learner: ContinuousTaskFirstSAC, status: str) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "continuous response-confirmation-time interpolation evidence",
            "status": status,
            "model_retained_for_deployment": False,
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "history_steps": HISTORY_STEPS,
            "train_abilities": TRAIN_ABILITIES,
            "train_confirmations": TRAIN_CONFIRMATIONS,
            "heldout_ability": HELDOUT_ABILITY,
            "heldout_confirmation": HELDOUT_CONFIRMATION,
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
        raise RuntimeError("response-time preflight failed before formal collection")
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
        "preflight": preflight_result,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    _write_json(MANIFEST, manifest)
    recorder = mechanism.RunRecorder()
    config = k30._temporary_k30_config()
    try:
        learner, training = _train(config, recorder)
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
            continuous_episodes = prior._evaluate_continuous(config, learner, recorder)
            continuous_rows = [ability._episode_outcomes(row) for row in continuous_episodes]
            old = prior._old_reference_payload()
            fixed_rows = old["controllers"]["fixed_k30"]["episodes"]
            rule_rows = old["controllers"]["rule_aan"]["episodes"]
            outcomes = {
                "continuous": prior._aggregate_rows(continuous_rows),
                "fixed_k30_reused": prior._aggregate_rows(fixed_rows),
                "rule_aan_reused": prior._aggregate_rows(rule_rows),
            }
            continuous_provenance = [
                prior._canonical_provenance(row) for row in continuous_episodes
            ]
            fixed_provenance = old["controllers"]["fixed_k30"]["provenance"]
            rule_provenance = old["controllers"]["rule_aan"]["provenance"]
            audits = [row["candidate_response_audit"] for row in continuous_episodes]
            training_gaze = set(training["gaze_sources"])
            validation_gaze = {
                row["gaze_source_sequence_index"] for row in continuous_rows
            }
            integrity = {
                "training_integrity_complete": training_passed,
                "exact_four_frozen_intermediate_sessions": len(continuous_episodes)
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
                "heldout_confirmation_absent_from_training": all(
                    f"confirmation={HELDOUT_CONFIRMATION:.2f}" not in cell
                    for cell in training["cell_episode_counts"]
                ),
                "all_three_abilities_represented_in_training": {
                    float(cell.split("|")[0].split("=")[1])
                    for cell in training["cell_episode_counts"]
                }
                == set(TRAIN_ABILITIES),
                "training_validation_gaze_sources_disjoint": training_gaze.isdisjoint(
                    validation_gaze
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
                "intermediate_effective_patient_contribution_not_lower_than_stronger_reference": continuous_patient
                >= max(fixed_patient, rule_patient),
                "frozen_policy_recovers_and_executes_therapy_actor_in_every_session": all(
                    row["recovered_within_session"]
                    and row["entered_therapy"]
                    and row["executed_feasible_actor_proposal"]
                    for row in continuous_episodes
                ),
                "policy_continues_closed_loop_after_response": all(
                    row["candidate_response_audit"]["response_triggered"]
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
                "response_time_interpolation_passed"
                if passed
                else "response_time_interpolation_failed",
            )
            report = {
                "project": "V10",
                "created_at": datetime.now().astimezone().isoformat(),
                "status": "passed" if passed else "stopped_scientific_failure",
                "scope": "continuous response-confirmation-time interpolation",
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
                "integrity_gates": integrity,
                "response_coverage_gates": response_coverage,
                "scientific_gates": scientific,
                "all_training_gates_passed": training_passed,
                "all_validation_integrity_gates_passed": all(integrity.values()),
                "all_response_coverage_gates_passed": all(response_coverage.values()),
                "all_scientific_gates_passed": all(scientific.values()),
                "all_gates_passed": passed,
                "model_retained_for_deployment": False,
                "checkpoint_scope": "response-confirmation-time interpolation evidence",
                "runtime_seconds": float(time.perf_counter() - started),
                "next_step_policy": (
                    "design small joint ability-response combination training"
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
