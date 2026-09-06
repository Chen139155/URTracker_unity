"""Train and evaluate the approved complete 10 Hz mechanical-only condition B."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_v10_10hz_parallel as parallel  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_policy.outer_10hz_replay import Outer10HzLevelReplay  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.approved_simulation import (  # noqa: E402
    ACTION_PROFILE,
    OBSERVATION_PROFILES,
    PARAMETER_MAPPING,
    SOURCE_CONFIG,
    assert_approved_simulation_config,
    effective_simulation_manifest,
)


CONTRACT = ROOT / "docs" / "V10_10HZ_FINAL_AB_TRAINING_CONTRACT.md"
EXECUTION_AMENDMENT = ROOT / "docs" / "V10_10HZ_FINAL_B_THEN_A_EXECUTION_AMENDMENT_0814.md"
OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_FINAL_B_ACTOR_ROUTE_20260814"
EPOCHS = 12
LEVELS = 72
UPDATES_PER_EPOCH = 11_520
EXPECTED_UPDATES = EPOCHS * UPDATES_PER_EPOCH
REPLAY_CAPACITY = 262_144
GRID_STEP = 0.025
HISTORICAL_ENDPOINT_COLLAPSE_MAX_FRACTION = 0.937607
HISTORICAL_ENDPOINT_COLLAPSE_REPORT = (
    ROOT / "reports" / "V10_10HZ_FINAL_B_CORRECT_CONFIG_20260814" / "report.json"
)


class ScientificEarlyStop(RuntimeError):
    """Stop formal training after a persisted phase-correct scientific failure."""


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value).__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _compatibility(config: Any) -> dict[str, Any]:
    source_paths = {
        "runner": Path(__file__).resolve(),
        "training_contract": CONTRACT.resolve(),
        "execution_amendment": EXECUTION_AMENDMENT.resolve(),
        "source_config": SOURCE_CONFIG.resolve(),
        "approved_simulation": (ROOT / "src" / "v10_env" / "approved_simulation.py").resolve(),
        "ten_hz_common": (ROOT / "scripts" / "train_v10_10hz_common.py").resolve(),
    }
    return {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "parameter_mapping": config.impedance_parameter_mapping,
        "timing": common.TIMING.manifest(),
        "simulation_safety_layer_enabled": bool(config.simulation_safety_layer_enabled),
        "seeds": {
            "training": legacy72.TRAIN_SEED,
            "exploration": legacy72.EXPLORATION_SEED,
            "scheduler": legacy72.SCHEDULER_SEED,
            "scenario": legacy72.SCENARIO_SEED,
            "validation": legacy72.VALIDATION_SEED,
            "test": legacy72.TEST_SEED,
            "long": legacy72.LONG_SEED,
        },
        "source_hashes": {
            name: _sha256(path) for name, path in source_paths.items()
        },
    }


def _new_b(config: Any, *, device: str):
    probe_scenario = legacy72.declared_training_scenarios(0)[0]
    probe = common.single_scenario_env(
        config,
        probe_scenario,
        scheduler_seed=legacy72.SCHEDULER_SEED,
        allowed_gaze_trials=legacy72.TRAIN_GAZE,
        record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    if observation_dim != 12:
        raise RuntimeError(f"condition B must have 12 observations, got {observation_dim}")
    import run_v10_10hz_stage1_small_ab as stage1

    return stage1._new_learner(config, observation_dim, device=device)


def preflight() -> dict[str, Any]:
    config = no_gaze._no_gaze_config()
    simulation_config = assert_approved_simulation_config(config, "B")
    scenarios = legacy72.declared_training_scenarios(0)
    levels = tuple(legacy72.level_key(item) for item in scenarios)
    learner = _new_b(config, device="cuda")
    compatibility = _compatibility(config)
    gates = {
        "approved_contract_present": CONTRACT.is_file(),
        "cuda_available": torch.cuda.is_available(),
        "true_twelve_dimensional_no_gaze_B": int(learner.observation_dim) == 12,
        "exact_72_unique_levels": len(levels) == LEVELS and len(set(levels)) == LEVELS,
        "exact_ten_hz_timing": common.TIMING.policy_hz == 10.0,
        "four_second_history": common.TIMING.history_steps == 40,
        "half_second_outcome": common.TIMING.evidence_decisions == 5,
        "exact_episode_counts": common.TIMING.episode_decisions == 250
        and common.TIMING.replay_decisions == 246
        and common.TIMING.physical_samples_per_episode == 1250,
        "formal_budget_exact": (
            EPOCHS * LEVELS == 864
            and EPOCHS * LEVELS * 250 == 216_000
            and EPOCHS * LEVELS * 246 == 212_544
            and EXPECTED_UPDATES == 138_240
            and REPLAY_CAPACITY >= 212_544
        ),
        "approved_effective_simulation_config": simulation_config["all_passed"],
        "configuration_revision_exact": compatibility["configuration_revision"]
        == "V10-R20260807-04",
        "observation_contract_exact": compatibility["observation_contract_version"]
        == "1.0-immediate-task-frame-observable",
        "observation_profile_exact": compatibility["observation_profile"]
        == OBSERVATION_PROFILES["B"],
        "action_contract_exact": compatibility["action_contract_version"]
        == "0.5-upper-range-calibrated",
        "action_profile_exact": compatibility["action_profile"] == ACTION_PROFILE,
        "parameter_mapping_exact": compatibility["parameter_mapping"] == PARAMETER_MAPPING,
        "simulator_safety_layer_disabled": not compatibility[
            "simulation_safety_layer_enabled"
        ],
        "execution_amendment_present": EXECUTION_AMENDMENT.is_file(),
        "all_compatibility_sources_hashed": all(
            len(value) == 64 for value in compatibility["source_hashes"].values()
        ),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "contract": str(CONTRACT.resolve()),
        "timing": common.TIMING.manifest(),
        "observation_profile": config.observation_profile,
        "simulation_config": simulation_config,
        "compatibility": compatibility,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def _save_resume(
    output: Path,
    *,
    epoch_completed: int,
    learner: Any,
    replay: Outer10HzLevelReplay,
    epochs: list[dict[str, Any]],
) -> None:
    path = output / "resume_state.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "condition": "B",
            "compatibility": _compatibility(no_gaze._no_gaze_config()),
            "epoch_completed": epoch_completed,
            "learner": learner.state_dict(),
            "replay": replay.serializable_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
            "epochs": epochs,
        },
        temporary,
    )
    temporary.replace(path)


def _train(output: Path, workers: int) -> tuple[Any, dict[str, Any]]:
    config = no_gaze._no_gaze_config()
    levels = tuple(legacy72.level_key(item) for item in legacy72.declared_training_scenarios(0))
    learner = _new_b(config, device="cuda")
    replay = Outer10HzLevelReplay(
        12,
        levels,
        condition="B",
        seed=legacy72.TRAIN_SEED,
        capacity=REPLAY_CAPACITY,
    )
    epoch_rows: list[dict[str, Any]] = []
    start_epoch = 0
    resume = output / "resume_state.pt"
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state.get("condition") != "B" or state.get("compatibility") != _compatibility(config):
            raise RuntimeError("resume condition or compatibility mismatch")
        learner.load_training_state(state["learner"])
        replay.load_serializable_state(state["replay"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        epoch_rows = list(state["epochs"])
        start_epoch = int(state["epoch_completed"]) + 1

    for epoch in range(start_epoch, EPOCHS):
        epoch_started = time.perf_counter()
        scenarios = legacy72.ordered_training_scenarios(epoch)
        items = parallel.build_work_items(
            scenarios=scenarios,
            global_episode_start=epoch * LEVELS,
            shard_root=output / "training_shards" / f"epoch_{epoch + 1:02d}",
            split=f"complete_10hz_B_epoch_{epoch + 1:02d}",
            exploration=epoch == 0,
        )
        collection = parallel.collect_parallel(
            config=config,
            learner=learner,
            replay=replay,
            items=items,
            allowed_gaze_trials=legacy72.TRAIN_GAZE,
            worker_count=workers,
        )
        if replay.counts_by_role()["gaze_actionable"] or replay.counts_by_role()["gaze_consequence"]:
            raise RuntimeError("condition B replay contains gaze roles")
        scientific_gate = None
        if epoch >= 1:
            scientific_gate = _epoch_scientific_gate(collection)
            _persist_and_enforce_epoch_scientific_gate(
                output,
                epoch_number=epoch + 1,
                result=scientific_gate,
            )
        replay.reset_sample_cycles()
        sampled: Counter[str] = Counter()
        snapshots = []
        for local_update in range(UPDATES_PER_EPOCH):
            batch = replay.sample_equal(1)
            sampled.update(batch.cell_keys)
            update = learner.update(batch)
            if not update.all_finite:
                raise RuntimeError("condition B produced a non-finite CUDA update")
            if local_update in {0, UPDATES_PER_EPOCH - 1} or (local_update + 1) % 480 == 0:
                snapshots.append(
                    {
                        "local_update": local_update + 1,
                        "global_update": learner.update_count,
                        **asdict(update),
                    }
                )
        epoch_gate = {
            "exact_72_episodes": collection["episode_count"] == LEVELS,
            "exact_18000_decisions": collection["logged_decision_count"] == 18_000,
            "exact_17712_replay_transitions": collection["replay_transition_count"] == 17_712,
            "exact_90000_physical_samples": collection["physical_sample_count"] == 90_000,
            "all_complete_finite": all(
                row["finite"] and not row["numerical_failure"] and row["decision_count"] == 250
                for row in collection["episodes"]
            ),
            "all_levels_sampled_equally": len(sampled) == LEVELS
            and set(sampled.values()) == {UPDATES_PER_EPOCH},
            "zero_gaze_roles": replay.counts_by_role()["gaze_actionable"] == 0
            and replay.counts_by_role()["gaze_consequence"] == 0,
        }
        assert_patient_specific_primary_gates(epoch_gate)
        row = {
            "epoch": epoch + 1,
            "collection": collection,
            "updates_after_epoch": learner.update_count,
            "replay_size": len(replay),
            "sample_counts_by_level": dict(sampled),
            "update_snapshots": snapshots,
            "pre_update_scientific_gate": scientific_gate,
            "runtime_seconds": time.perf_counter() - epoch_started,
            "gates": epoch_gate,
            "all_passed": all(epoch_gate.values()),
        }
        epoch_rows.append(row)
        _write_json(output / "progress.json", {"epoch_completed": epoch + 1, "updates": learner.update_count, "replay_size": len(replay), "epochs": epoch_rows})
        _save_resume(output, epoch_completed=epoch, learner=learner, replay=replay, epochs=epoch_rows)
        if not row["all_passed"]:
            raise RuntimeError(f"complete B epoch {epoch + 1} integrity gate failed")

    gates = {
        "exact_twelve_epochs": len(epoch_rows) == EPOCHS,
        "all_epoch_integrity_gates_passed": all(row["all_passed"] for row in epoch_rows),
        "exact_864_episodes": sum(row["collection"]["episode_count"] for row in epoch_rows) == 864,
        "exact_216000_decisions": sum(row["collection"]["logged_decision_count"] for row in epoch_rows) == 216_000,
        "exact_1080000_physical_samples": sum(row["collection"]["physical_sample_count"] for row in epoch_rows) == 1_080_000,
        "exact_212544_replay_transitions": len(replay) == 212_544,
        "exact_138240_cuda_updates": learner.update_count == EXPECTED_UPDATES,
        "zero_gaze_roles_full_replay": replay.counts_by_role()["gaze_actionable"] == 0
        and replay.counts_by_role()["gaze_consequence"] == 0,
    }
    assert_patient_specific_primary_gates(gates)
    return learner, {"epochs": epoch_rows, "gates": gates, "all_passed": all(gates.values())}


def _load_decisions(shard: str) -> list[dict[str, Any]]:
    with gzip.open(Path(shard) / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _is_phase_correct_therapy_selection(row: dict[str, Any]) -> bool:
    selection = str(row.get("selection_mode", ""))
    return selection.startswith("qualified_continuous_actor") or selection == "therapy_reduction_hold"


def _distribution(actions: Sequence[float]) -> dict[str, Any]:
    values = np.asarray(actions, dtype=np.float64)
    if values.size == 0:
        return {
            "count": 0,
            "quantiles": None,
            "exact_minimum_count": 0,
            "exact_minimum_fraction": None,
            "exact_maximum_count": 0,
            "exact_maximum_fraction": None,
            "headroom_count": 0,
            "headroom_fraction": None,
        }
    at_minimum = np.isclose(values, -0.8, atol=1e-12, rtol=0.0)
    at_maximum = np.isclose(values, 1.2, atol=1e-12, rtol=0.0)
    return {
        "count": int(values.size),
        "quantiles": {
            str(quantile): float(np.quantile(values, quantile))
            for quantile in (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0)
        },
        "exact_minimum_count": int(np.sum(at_minimum)),
        "exact_minimum_fraction": float(np.mean(at_minimum)),
        "exact_maximum_count": int(np.sum(at_maximum)),
        "exact_maximum_fraction": float(np.mean(at_maximum)),
        "headroom_count": int(np.sum(~at_maximum)),
        "headroom_fraction": float(np.mean(~at_maximum)),
    }


def _scientific_gate_from_episode_rows(
    episode_rows: Sequence[tuple[dict[str, Any], Sequence[dict[str, Any]]]],
) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    per_episode: list[dict[str, Any]] = []
    for episode, rows in episode_rows:
        therapy = [row for row in rows if _is_phase_correct_therapy_selection(row)]
        selected.extend(therapy)
        actions = [float(row["requested_delta_k"]) for row in therapy]
        duration = sum(
            float(row["end_time_seconds"]) - float(row["start_time_seconds"])
            for row in therapy
        )
        at_maximum_seconds = sum(
            float(row["end_time_seconds"]) - float(row["start_time_seconds"])
            for row in therapy
            if np.isclose(float(row["requested_delta_k"]), 1.2, atol=1e-12, rtol=0.0)
        )
        per_episode.append(
            {
                "ability": float(episode["ability"]),
                "response_branch": str(episode["response_branch"]),
                "initial_phase_rad": float(episode["initial_phase_rad"]),
                "trajectory_period_seconds": float(episode.get("trajectory_period_seconds", math.nan)),
                "distribution": _distribution(actions),
                "therapy_seconds": duration,
                "exact_maximum_seconds": at_maximum_seconds,
                "headroom_seconds": duration - at_maximum_seconds,
                "actor_path_count": sum(
                    str(row.get("selection_mode", "")).startswith("qualified_continuous_actor")
                    for row in therapy
                ),
                "reduction_hold_count": sum(
                    str(row.get("selection_mode", "")) == "therapy_reduction_hold"
                    for row in therapy
                ),
            }
        )

    actions = [float(row["requested_delta_k"]) for row in selected]
    distribution = _distribution(actions)
    actor_path_count = sum(
        str(row.get("selection_mode", "")).startswith("qualified_continuous_actor")
        for row in selected
    )
    strata = {}
    for axis, key in (("ability", "ability"), ("participation", "response_branch")):
        axis_rows = {}
        for value in sorted({str(row[key]) for row in per_episode}):
            members = [
                item
                for episode, rows in episode_rows
                if str(episode[key]) == value
                for item in rows
                if _is_phase_correct_therapy_selection(item)
            ]
            axis_rows[value] = _distribution(
                [float(item["requested_delta_k"]) for item in members]
            )
        strata[axis] = axis_rows

    median = None if distribution["quantiles"] is None else distribution["quantiles"]["0.5"]
    endpoint_collapse = bool(
        distribution["exact_maximum_fraction"] is not None
        and distribution["exact_maximum_fraction"] >= HISTORICAL_ENDPOINT_COLLAPSE_MAX_FRACTION
        and np.isclose(median, 1.2, atol=1e-12, rtol=0.0)
    )
    gates = {
        "phase_correct_qualified_maintenance_present": distribution["count"] > 0,
        "actor_path_present": actor_path_count > 0,
        "qualified_maintenance_leaves_assistance_headroom": distribution["headroom_count"] > 0,
        "historical_endpoint_collapse_not_reproduced": not endpoint_collapse,
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "selection_definition": {
            "included": ["qualified_continuous_actor*", "therapy_reduction_hold"],
            "excluded": ["measured_recovery", "measured_confirmation_hold", "therapy_tracking_override"],
            "basis": "selection-time branch; post-action error is not used",
        },
        "historical_endpoint_collapse_reference": {
            "report": str(HISTORICAL_ENDPOINT_COLLAPSE_REPORT.resolve()),
            "exact_maximum_fraction": HISTORICAL_ENDPOINT_COLLAPSE_MAX_FRACTION,
            "comparison": "stop only when this occupancy is reached or exceeded and the median is the physical maximum",
        },
        "distribution": distribution,
        "actor_path_count": actor_path_count,
        "selection_modes": dict(Counter(str(row.get("selection_mode", "")) for row in selected)),
        "per_episode": per_episode,
        "strata": strata,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def _epoch_scientific_gate(collection: dict[str, Any]) -> dict[str, Any]:
    episodes = collection["episodes"]
    shards = collection["episode_shards"]
    if len(episodes) != len(shards):
        raise RuntimeError("scientific gate episode/shard count mismatch")
    return _scientific_gate_from_episode_rows(
        [
            (episode, _load_decisions(shard))
            for episode, shard in zip(episodes, shards, strict=True)
        ]
    )


def _persist_and_enforce_epoch_scientific_gate(
    output: Path,
    *,
    epoch_number: int,
    result: dict[str, Any],
) -> None:
    path = output / f"epoch_{epoch_number:02d}_pre_update_scientific_gate.json"
    _write_json(path, result)
    if result["all_passed"]:
        return
    stop = {
        "status": "complete_10hz_B_scientific_early_stop",
        "epoch": epoch_number,
        "updates_after_last_completed_epoch": (epoch_number - 1) * UPDATES_PER_EPOCH,
        "gate_report": str(path.resolve()),
        "gates": result["gates"],
        "compatibility": _compatibility(no_gaze._no_gaze_config()),
    }
    _write_json(output / "scientific_stop.json", stop)
    raise ScientificEarlyStop(
        f"complete B epoch {epoch_number} pre-update scientific gate failed: {result['gates']}"
    )


def _episode_metrics(shard: str, episode: dict[str, Any]) -> dict[str, Any]:
    rows = _load_decisions(shard)
    therapy = [row for row in rows if row["mode"] == "therapy"]
    modes = [row["mode"] for row in rows]
    recurrence_indices = [
        index for index in range(1, len(rows))
        if modes[index] == "recovery" and modes[index - 1] == "therapy"
    ]
    recurrence_responses = []
    for index in recurrence_indices:
        before = [float(row["requested_delta_k"]) for row in rows[max(0, index - 5):index]]
        after = [float(row["requested_delta_k"]) for row in rows[index:min(len(rows), index + 5)]]
        recurrence_responses.append(bool(before and after and max(after) > float(np.median(before)) + GRID_STEP - 1e-12))
    duration = max(sum(float(row["end_time_seconds"]) - float(row["start_time_seconds"]) for row in therapy), 1e-12)
    actions = [float(row["requested_delta_k"]) for row in therapy]
    return {
        "ability": float(episode["ability"]),
        "branch": str(episode["response_branch"]),
        "phase": float(episode["initial_phase_rad"]),
        "decision_count": len(rows),
        "finite": bool(episode["finite"]),
        "recovered": bool(episode["recovered_within_session"]),
        "therapy_decisions": len(therapy),
        "therapy_median_delta_k": None if not actions else float(np.median(actions)),
        "therapy_mean_delta_k": None if not actions else float(np.mean(actions)),
        "therapy_maximum_assistance_fraction": None if not actions else float(
            np.mean(np.isclose(actions, 1.2, atol=1e-12, rtol=0.0))
        ),
        "therapy_delta_k_quantiles": None if not actions else {
            str(value): float(np.quantile(actions, value))
            for value in (0.10, 0.25, 0.50, 0.75, 0.90)
        },
        "therapy_action_bin_count": len({int(np.rint(value / GRID_STEP)) for value in actions}),
        "patient_support_n": None if not therapy else float(np.mean([row["block_mean_patient_active_task_support_n"] for row in therapy])),
        "robot_support_n": None if not therapy else float(np.mean([row["block_mean_robot_task_support_n"] for row in therapy])),
        "patient_positive_power_w": None if not therapy else float(sum(float(row["block_patient_active_task_positive_work_j"]) for row in therapy) / duration),
        "robot_positive_power_w": None if not therapy else float(sum(float(row["block_robot_task_positive_work_j"]) for row in therapy) / duration),
        "patient_support_share": None if not therapy else float(np.mean([row["block_patient_active_support_share_by_impulse"] for row in therapy])),
        "recurrence_count": len(recurrence_indices),
        "recurrence_assistance_responses": recurrence_responses,
        "force_limit_count": int(episode["robot_force_limit_count"]),
        "selection_modes": dict(Counter(row["selection_mode"] for row in rows)),
        "shard": shard,
    }


def _personalization(metrics: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ability_ranges = []
    participation_ranges = []
    for branch in legacy72.BRANCHES:
        for phase in sorted({round(float(row["phase"]), 12) for row in metrics}):
            selected = [row for row in metrics if row["branch"] == branch and round(float(row["phase"]), 12) == phase]
            if len(selected) == 3:
                values = [
                    float(row["therapy_maximum_assistance_fraction"])
                    for row in selected
                ]
                ability_ranges.append(max(values) - min(values))
    for ability in legacy72.ABILITIES:
        for phase in sorted({round(float(row["phase"]), 12) for row in metrics}):
            selected = [row for row in metrics if np.isclose(row["ability"], ability) and round(float(row["phase"]), 12) == phase]
            if len(selected) == 3:
                values = [
                    float(row["therapy_maximum_assistance_fraction"])
                    for row in selected
                ]
                participation_ranges.append(max(values) - min(values))
    return {
        "ability_matched_context_ranges": ability_ranges,
        "participation_matched_context_ranges": participation_ranges,
        "ability_axis_changes_action_at_grid_resolution": bool(ability_ranges and max(ability_ranges) >= GRID_STEP - 1e-12),
        "participation_axis_changes_action_at_grid_resolution": bool(participation_ranges and max(participation_ranges) >= GRID_STEP - 1e-12),
    }


def _evaluate_subset(
    output: Path,
    *,
    learner: Any,
    config: Any,
    scenarios: Sequence[Any],
    split: str,
    sources: frozenset[int],
    workers: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    levels = tuple(legacy72.level_key(item) for item in scenarios)
    replay = Outer10HzLevelReplay(12, levels, condition="B", seed=legacy72.TEST_SEED, capacity=max(8192, len(scenarios) * 246 + 1))
    items = parallel.build_work_items(
        scenarios=scenarios,
        global_episode_start=0,
        shard_root=output,
        split=split,
        exploration=False,
        deterministic=True,
    )
    result = parallel.collect_parallel(config=config, learner=learner, replay=replay, items=items, allowed_gaze_trials=sources, worker_count=workers)
    return result["episodes"], result["episode_shards"]


def _short_evaluation(output: Path, learner: Any, workers: int, *, split: str) -> dict[str, Any]:
    config = no_gaze._no_gaze_config()
    if split == "validation":
        scenarios = legacy72._evaluation_scenarios(phases=legacy72.VALIDATION_PHASES, period=legacy72.VALIDATION_PERIOD, seed_namespace=legacy72.VALIDATION_SEED)
        stable = tuple(item for item in scenarios if item.response_branch == "stable")
        lapse = tuple(item for item in scenarios if item.response_branch != "stable")
        first = _evaluate_subset(output / "stable", learner=learner, config=config, scenarios=stable, split="validation_B_stable", sources=legacy72.VALIDATION_STABLE_GAZE, workers=workers)
        second = _evaluate_subset(output / "lapse", learner=learner, config=config, scenarios=lapse, split="validation_B_lapse", sources=legacy72.VALIDATION_LAPSE_GAZE, workers=workers)
        episodes, shards = [*first[0], *second[0]], [*first[1], *second[1]]
    else:
        scenarios = legacy72._evaluation_scenarios(phases=legacy72.TEST_PHASES, period=legacy72.TEST_PERIOD, seed_namespace=legacy72.TEST_SEED)
        episodes, shards = _evaluate_subset(output, learner=learner, config=config, scenarios=scenarios, split="test_B", sources=legacy72.TEST_GAZE, workers=workers)
    metrics = [_episode_metrics(shard, episode) for shard, episode in zip(shards, episodes, strict=True)]
    personalization = _personalization(metrics)
    recurrence = [value for row in metrics for value in row["recurrence_assistance_responses"]]
    gates = {
        "exact_18_complete_finite_sessions": len(metrics) == 18 and all(row["decision_count"] == 250 and row["finite"] for row in metrics),
        "all_patient_conditions_recover": all(row["recovered"] for row in metrics),
        "all_enter_qualified_maintenance": all(row["therapy_decisions"] > 0 for row in metrics),
        "maintenance_not_single_fixed_action": all(row["therapy_action_bin_count"] >= 2 for row in metrics),
        "ability_axis_changes_assistance": personalization["ability_axis_changes_action_at_grid_resolution"],
        "participation_axis_changes_assistance": personalization["participation_axis_changes_action_at_grid_resolution"],
        "renewed_assistance_after_any_observed_recurrence": not recurrence or all(recurrence),
        "zero_force_limit": all(row["force_limit_count"] == 0 for row in metrics),
    }
    assert_patient_specific_primary_gates(gates)
    return {"split": split, "metrics": metrics, "personalization": personalization, "gates": gates, "all_passed": all(gates.values())}


def _long_evaluation(output: Path, learner: Any) -> dict[str, Any]:
    from v10_policy.outer_timing import OuterTimingProfile

    timing = OuterTimingProfile(
        name="outer10hz_history4s_outcome0p5s_long300s",
        physical_hz=50.0,
        policy_hz=10.0,
        episode_seconds=300.0,
        history_seconds=4.0,
        evidence_seconds=0.5,
        exploration_hold_seconds=2.0,
    )
    config = replace(no_gaze._no_gaze_config(), episode_seconds=300.0)
    scenarios = legacy72._evaluation_scenarios(phases=(legacy72.TEST_PHASES[0],), period=legacy72.TEST_PERIOD, seed_namespace=legacy72.LONG_SEED)
    scenarios = tuple(replace(item, initial_phase_rad=legacy72.TEST_PHASES[index % 2]) for index, item in enumerate(scenarios))
    metrics = []
    for index, scenario in enumerate(scenarios):
        shard = output / f"patient_{index:02d}"
        shard.mkdir(parents=True, exist_ok=False)
        recorder = mechanism.RunRecorder(root=shard)
        env = common.single_scenario_env(config, scenario, scheduler_seed=legacy72._seed(legacy72.LONG_SEED, index), allowed_gaze_trials=legacy72.TEST_GAZE, record=True, timing=timing)
        try:
            episode = common.run_episode(env=env, config=config, learner=learner, replay=None, recorder=recorder, episode_index=index, split="long300s_B", exploration_targets=None, deterministic=True, reset_seed=legacy72._seed(legacy72.LONG_SEED, index), timing=timing)
        finally:
            env.close()
            recorder.close()
        metrics.append(_episode_metrics(str(shard.resolve()), mechanism._compact_episode(episode)))
    recurrence = [value for row in metrics for value in row["recurrence_assistance_responses"]]
    gates = {
        "exact_nine_complete_300s_sessions": len(metrics) == 9 and all(row["decision_count"] == 3000 and row["finite"] for row in metrics),
        "all_enter_qualified_maintenance": all(row["therapy_decisions"] > 0 for row in metrics),
        "maintenance_not_single_fixed_action": all(row["therapy_action_bin_count"] >= 2 for row in metrics),
        "at_least_one_later_recurrence_observed": bool(recurrence),
        "assistance_renews_after_every_recurrence": bool(recurrence and all(recurrence)),
        "zero_force_limit": all(row["force_limit_count"] == 0 for row in metrics),
    }
    assert_patient_specific_primary_gates(gates)
    return {"timing": timing.manifest(), "metrics": metrics, "gates": gates, "all_passed": all(gates.values())}


def run(output: Path, workers: int) -> dict[str, Any]:
    before = preflight()
    if not before["all_passed"]:
        raise RuntimeError(f"complete B preflight failed: {before['gates']}")
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    manifest = {"project": "V10", "condition": "B", "status": "running", "started_at": datetime.now().astimezone().isoformat(), "contract": str(CONTRACT.resolve()), "contract_sha256": _sha256(CONTRACT), "execution_amendment": str(EXECUTION_AMENDMENT.resolve()), "execution_amendment_sha256": _sha256(EXECUTION_AMENDMENT), "runner": str(Path(__file__).resolve()), "compatibility": before["compatibility"], "simulation_config": before["simulation_config"], "preflight": before, "workers": workers}
    _write_json(output / "manifest.json", manifest)
    started = time.perf_counter()
    try:
        learner, training = _train(output, workers)
    except ScientificEarlyStop:
        manifest.update({"status": "complete_10hz_B_scientific_early_stop", "ended_at": datetime.now().astimezone().isoformat(), "runtime_seconds": time.perf_counter() - started})
        _write_json(output / "manifest.json", manifest)
        raise
    if not training["all_passed"]:
        raise RuntimeError("complete B training integrity failed")
    checkpoint = output / "final_B_10hz.checkpoint.pt"
    torch.save({"project": "V10", "condition": "B", "compatibility": before["compatibility"], "observation_dim": 12, "observation_profile": no_gaze._no_gaze_config().observation_profile, "simulation_config": effective_simulation_manifest(no_gaze._no_gaze_config()), "updates": learner.update_count, "learner": learner.state_dict(), "contract_sha256": _sha256(CONTRACT), "execution_amendment_sha256": _sha256(EXECUTION_AMENDMENT)}, checkpoint)
    cpu_learner = _new_b(no_gaze._no_gaze_config(), device="cpu")
    cpu_learner.load_inference_state(torch.load(checkpoint, map_location="cpu", weights_only=False)["learner"])
    validation = _short_evaluation(output / "validation", cpu_learner, workers, split="validation")
    test = _short_evaluation(output / "test", cpu_learner, workers, split="test")
    long = _long_evaluation(output / "long", cpu_learner)
    status = "complete_10hz_B_candidate" if validation["all_passed"] and test["all_passed"] and long["all_passed"] else "complete_10hz_B_scientific_gate_failed"
    report = {"project": "V10", "condition": "B", "status": status, "runtime_seconds": time.perf_counter() - started, "compatibility": before["compatibility"], "simulation_config": before["simulation_config"], "training": training, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": _sha256(checkpoint), "validation": validation, "test": test, "long": long, "all_passed": status == "complete_10hz_B_candidate"}
    _write_json(report_path, report)
    manifest.update({"status": status, "ended_at": datetime.now().astimezone().isoformat(), "runtime_seconds": report["runtime_seconds"]})
    _write_json(output / "manifest.json", manifest)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        report = preflight()
    else:
        report = run(args.output.resolve(), args.workers)
    print(json.dumps(report if args.preflight else {"status": report["status"], "training_gates": report["training"]["gates"], "validation_gates": report["validation"]["gates"], "test_gates": report["test"]["gates"], "long_gates": report["long"]["gates"], "all_passed": report["all_passed"]}, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
