"""Build and audit constrained complete-session replay without training."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import CONFIGURATION_REVISION
from v10_env.behavior import BEHAVIOR_PROFILE_NAMES
from v10_env.config import V10EnvConfig
from v10_policy.constrained_session_replay import (
    LOCK_REASON_NAMES,
    collect_constrained_session_replay,
)
from v10_policy.replay_testbench import (
    JOINT_STATE_NAMES,
    ReplayScenario,
    ReplayTestbench,
    _sampling_weights,
    enumerate_replay_scenarios,
    load_replay_testbench,
)
from v10_policy.session_learnability import compressed_path


EXPECTED_PATHS = {
    "stable_high_participation": ("high",),
    "stable_low_participation": ("low",),
    "single_lapse_then_recovery": ("high", "low", "high"),
    "single_lapse_then_persistent_low": ("high", "low"),
    "recurrent_lapse_and_recovery": (
        "high", "low", "high", "low", "high"
    ),
}


def _smoke_scenarios(group_id: int, seed_namespace: int) -> tuple[ReplayScenario, ...]:
    candidates = enumerate_replay_scenarios(
        group_ids=(group_id,), periods_seconds=(8.0,), seed_namespace=seed_namespace
    )
    selected: list[ReplayScenario] = []
    for ability in (0.2, 0.5, 0.8):
        for profile in BEHAVIOR_PROFILE_NAMES:
            matches = [
                scenario
                for scenario in candidates
                if np.isclose(scenario.ability, ability)
                and scenario.behavior_profile == profile
                and np.isclose(scenario.initial_phase_rad, 0.0)
                and np.isclose(scenario.low_recruitment_fraction, 0.5)
            ]
            if len(matches) != 1:
                raise RuntimeError("smoke scenario selection is not unique")
            selected.append(matches[0])
    return tuple(selected)


def _lock_window_violations(
    arrays: dict[str, np.ndarray],
    trigger_field: str,
    *,
    hold_blocks: int,
) -> int:
    violations = 0
    for episode_id in np.unique(arrays["episode_ids"]):
        indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        changed = arrays["action_changed"][indices]
        triggers = np.flatnonzero(arrays[trigger_field][indices])
        for trigger in triggers:
            stop = min(len(indices), trigger + hold_blocks)
            violations += int(np.any(changed[trigger:stop]))
    return violations


def _audit(
    dataset: ReplayTestbench,
    *,
    require_action_directions: bool = True,
) -> dict[str, Any]:
    validation = dataset.validate()
    arrays = dataset.arrays
    reason_codes = {
        name: index for index, name in enumerate(LOCK_REASON_NAMES)
    }
    episode_ids = arrays["episode_ids"]
    completed_run_lengths: list[int] = []
    final_censored_run_lengths: list[int] = []
    action_changes_per_episode: list[int] = []
    path_counts: Counter[str] = Counter()
    scheduled_path_failures = 0
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        run_ids = arrays["action_run_ids"][indices]
        boundaries = np.concatenate((
            [0], np.flatnonzero(run_ids[1:] != run_ids[:-1]) + 1, [len(indices)]
        ))
        lengths = np.diff(boundaries)
        completed_run_lengths.extend(lengths[:-1].tolist())
        final_censored_run_lengths.append(int(lengths[-1]))
        action_changes_per_episode.append(int(np.sum(arrays["action_changed"][indices])))
        participation = np.where(arrays["participation_low"][indices], "low", "high")
        path = compressed_path(participation)
        profile = BEHAVIOR_PROFILE_NAMES[
            int(arrays["behavior_profile_codes"][indices[0]])
        ]
        path_counts[" -> ".join(path)] += 1
        expected = EXPECTED_PATHS.get(profile)
        if expected is not None and path != expected:
            scheduled_path_failures += 1

    changed = arrays["action_changed"]
    reasons = arrays["action_lock_reason_codes"]
    locked_codes = np.asarray([
        reason_codes["minimum_hold"], reason_codes["gaze_abnormal"],
        reason_codes["gaze_recovery"], reason_codes["participation_response"],
    ])
    locked = np.isin(reasons, locked_codes)
    abnormal = arrays["gaze_grade_codes"] > 0
    first_block = arrays["step_indices"] == 0
    action_sign = np.sign(arrays["commanded_actions"][:, 0])
    direction_coverage: dict[str, dict[str, int]] = {}
    for code, name in enumerate(JOINT_STATE_NAMES):
        mask = arrays["joint_state_codes"] == code
        direction_coverage[name] = {
            "sample_count": int(np.sum(mask)),
            "lower_count": int(np.sum(mask & (action_sign < 0))),
            "reference_count": int(np.sum(mask & (action_sign == 0))),
            "higher_count": int(np.sum(mask & (action_sign > 0))),
        }

    hold_blocks = int(dataset.manifest["minimum_action_hold_blocks"])
    gates = {
        "complete_50_block_sessions": bool(
            all(
                np.sum(episode_ids == episode_id) == 50
                for episode_id in np.unique(episode_ids)
            )
        ),
        "completed_action_runs_at_least_2s": bool(
            not completed_run_lengths
            or min(completed_run_lengths) >= hold_blocks
        ),
        "action_changes_only_at_free_boundaries": bool(np.all(
            ~changed | (reasons == reason_codes["free_change"])
        )),
        "locked_blocks_never_change_action": bool(not np.any(changed & locked)),
        "abnormal_gaze_never_changes_existing_action": bool(not np.any(
            changed & abnormal & ~first_block
        )),
        "gaze_recovery_has_2s_hold": (
            _lock_window_violations(
                arrays, "gaze_event_recovered", hold_blocks=hold_blocks
            ) == 0
        ),
        "participation_transition_has_2s_hold": (
            _lock_window_violations(
                arrays, "participation_changed", hold_blocks=hold_blocks
            ) == 0
        ),
        "all_scheduled_behavior_paths_match": scheduled_path_failures == 0,
        "all_blocks_reach_command_target": bool(np.all(arrays["block_target_reached"])),
        "observation_continuity": validation["continuity_failures"] == 0,
        "no_numerical_failure": validation["numerical_failure_count"] == 0,
        "no_robot_force_limit": validation["robot_force_limited_count"] == 0,
        "all_joint_states_present": all(
            row["sample_count"] > 0 for row in direction_coverage.values()
        ),
        "all_joint_states_have_action_directions": bool(
            not require_action_directions
            or all(
                row["sample_count"] == 0
                or all(
                    row[key] > 0
                    for key in ("lower_count", "reference_count", "higher_count")
                )
                for row in direction_coverage.values()
            )
        ),
    }
    return {
        "validation": validation,
        "episode_count": int(len(np.unique(episode_ids))),
        "action_changes_per_episode": {
            "minimum": int(np.min(action_changes_per_episode)),
            "median": float(np.median(action_changes_per_episode)),
            "maximum": int(np.max(action_changes_per_episode)),
        },
        "completed_action_run_blocks": (
            {
                "minimum": int(np.min(completed_run_lengths)),
                "median": float(np.median(completed_run_lengths)),
                "maximum": int(np.max(completed_run_lengths)),
            }
            if completed_run_lengths
            else {"minimum": None, "median": None, "maximum": None}
        ),
        "final_censored_run_blocks": {
            "minimum": int(np.min(final_censored_run_lengths)),
            "median": float(np.median(final_censored_run_lengths)),
            "maximum": int(np.max(final_censored_run_lengths)),
        },
        "lock_reason_counts": {
            name: int(np.sum(reasons == code)) for name, code in reason_codes.items()
        },
        "deferred_proposal_count": int(np.sum(arrays["action_proposal_deferred"])),
        "gaze_event_start_count": int(np.sum(arrays["gaze_event_started"])),
        "gaze_event_recovery_count": int(np.sum(arrays["gaze_event_recovered"])),
        "participation_transition_count": int(np.sum(arrays["participation_changed"])),
        "participation_path_counts": dict(path_counts),
        "direction_coverage": direction_coverage,
        "action_direction_requirement_applied": require_action_directions,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def _build(
    *,
    config: V10EnvConfig,
    config_path: Path,
    scenarios: tuple[ReplayScenario, ...],
    split: str,
    gaze_trials: set[int],
    destination: Path,
    workers: int,
    fixed_reference: bool = False,
    require_action_directions: bool = True,
) -> dict[str, Any]:
    if workers <= 1:
        dataset = collect_constrained_session_replay(
            config,
            scenarios,
            split_name=split,
            allowed_gaze_trials=gaze_trials,
            config_path=config_path,
            fixed_reference=fixed_reference,
        )
    else:
        chunks = tuple(
            tuple(chunk.tolist())
            for chunk in np.array_split(np.asarray(scenarios, dtype=object), workers)
            if len(chunk)
        )
        tasks = [
            (
                str(config_path), chunk, split, tuple(sorted(gaze_trials)),
                fixed_reference,
            )
            for chunk in chunks
        ]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            parts = list(executor.map(_collect_chunk, tasks))
        dataset = _merge_chunks(parts, workers=workers)
    audit = _audit(
        dataset, require_action_directions=require_action_directions
    )
    artifacts = dataset.save(destination)
    return {
        "scenario_count": len(scenarios),
        "gaze_trials_used": sorted(set(
            int(value) for value in dataset.arrays["episode_gaze_source_sequence_indices"]
        )),
        "artifacts": artifacts,
        **audit,
    }


def _reuse_existing(path: Path) -> dict[str, Any]:
    dataset = load_replay_testbench(path)
    manifest_path = path.with_suffix(".manifest.json")
    return {
        "scenario_count": int(len(dataset.arrays["episode_episode_ids"])),
        "gaze_trials_used": sorted(set(
            int(value)
            for value in dataset.arrays["episode_gaze_source_sequence_indices"]
        )),
        "artifacts": {
            "dataset": str(path.resolve()),
            "dataset_sha256": str(dataset.manifest["dataset_sha256"]),
            "manifest": str(manifest_path.resolve()),
        },
        "reused_without_recollection": True,
        **_audit(dataset),
    }


def _collect_chunk(
    task: tuple[
        str, tuple[ReplayScenario, ...], str, tuple[int, ...], bool
    ],
) -> ReplayTestbench:
    config_path_text, scenarios, split, gaze_trials, fixed_reference = task
    config_path = Path(config_path_text)
    config = V10EnvConfig.from_yaml(config_path)
    return collect_constrained_session_replay(
        config,
        scenarios,
        split_name=split,
        allowed_gaze_trials=set(gaze_trials),
        config_path=config_path,
        fixed_reference=fixed_reference,
    )


def _merge_chunks(
    chunks: list[ReplayTestbench], *, workers: int
) -> ReplayTestbench:
    if not chunks:
        raise ValueError("at least one collected replay chunk is required")
    names = set(chunks[0].arrays)
    if any(set(chunk.arrays) != names for chunk in chunks[1:]):
        raise ValueError("parallel replay chunks do not share one schema")
    adjusted: list[dict[str, np.ndarray]] = []
    episode_offset = 0
    for chunk in chunks:
        arrays = {name: values.copy() for name, values in chunk.arrays.items()}
        arrays["episode_ids"] += episode_offset
        arrays["episode_episode_ids"] += episode_offset
        episode_offset += len(arrays["episode_episode_ids"])
        adjusted.append(arrays)
    merged = {
        name: np.concatenate([arrays[name] for arrays in adjusted], axis=0)
        for name in names
        if name != "sampling_weights"
    }
    merged["sampling_weights"] = _sampling_weights(merged["joint_state_codes"])
    manifest = dict(chunks[0].manifest)
    manifest["collector_worker_count"] = workers
    manifest["parallel_merge_semantics"] = (
        "ordered scenario chunks; episode ids offset before concatenation"
    )
    return ReplayTestbench(arrays=merged, manifest=manifest)


def _combine_strata(
    exploratory: ReplayTestbench,
    fixed_reference: ReplayTestbench,
) -> ReplayTestbench:
    exploratory.validate()
    fixed_reference.validate()

    def tagged(dataset: ReplayTestbench, code: int) -> dict[str, np.ndarray]:
        arrays = {name: values.copy() for name, values in dataset.arrays.items()}
        arrays["collection_stratum_codes"] = np.full(
            dataset.size, code, dtype=np.int8
        )
        arrays["episode_collection_stratum_codes"] = np.full(
            len(arrays["episode_episode_ids"]), code, dtype=np.int8
        )
        return arrays

    first = tagged(exploratory, 0)
    second = tagged(fixed_reference, 1)
    episode_offset = len(first["episode_episode_ids"])
    second["episode_ids"] += episode_offset
    second["episode_episode_ids"] += episode_offset
    if set(first) != set(second):
        raise ValueError("exploration and fixed-reference schemas do not align")
    merged = {
        name: np.concatenate((first[name], second[name]), axis=0)
        for name in first
        if name != "sampling_weights"
    }
    merged["sampling_weights"] = _sampling_weights(merged["joint_state_codes"])
    manifest = dict(exploratory.manifest)
    manifest.update({
        "action_schedule_mode": "constrained_exploration_plus_fixed_zero_reference",
        "collection_stratum_names": [
            "constrained_exploration", "fixed_zero_reference"
        ],
        "collection_stratum_episode_counts": {
            "constrained_exploration": int(len(first["episode_episode_ids"])),
            "fixed_zero_reference": int(len(second["episode_episode_ids"])),
        },
        "lock_reason_names": list(LOCK_REASON_NAMES),
        "component_dataset_sha256": {
            "constrained_exploration": exploratory.manifest.get("dataset_sha256"),
            "fixed_zero_reference": fixed_reference.manifest.get("dataset_sha256"),
        },
    })
    return ReplayTestbench(arrays=merged, manifest=manifest)


def _run_fixed_reference_augmentation(
    *,
    config: V10EnvConfig,
    config_path: Path,
    output: Path,
    workers: int,
) -> int:
    train_scenarios = enumerate_replay_scenarios(
        group_ids=(1, 2), periods_seconds=(8.0, 11.0), seed_namespace=20260804
    )
    validation_scenarios = enumerate_replay_scenarios(
        group_ids=(101, 102), periods_seconds=(9.5,), seed_namespace=20260805
    )
    fixed_train_path = (
        output / "E1_CONSTRAINED_COMPLETE_SESSION_FIXED_REFERENCE_TRAIN_FULL.npz"
    )
    fixed_validation_path = (
        output
        / "E1_CONSTRAINED_COMPLETE_SESSION_FIXED_REFERENCE_VALIDATION_2GROUP_FULL.npz"
    )
    fixed_train = _build(
        config=config,
        config_path=config_path,
        scenarios=train_scenarios,
        split="train_fixed_reference",
        gaze_trials=set(range(48)),
        destination=fixed_train_path,
        workers=workers,
        fixed_reference=True,
        require_action_directions=False,
    )
    fixed_validation = _build(
        config=config,
        config_path=config_path,
        scenarios=validation_scenarios,
        split="validation_fixed_reference",
        gaze_trials=set(range(48, 64)),
        destination=fixed_validation_path,
        workers=workers,
        fixed_reference=True,
        require_action_directions=False,
    )

    exploratory_train = load_replay_testbench(
        output / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_TRAIN_FULL.npz"
    )
    exploratory_validation = load_replay_testbench(
        output
        / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_VALIDATION_2GROUP_FULL.npz"
    )
    combined_train = _combine_strata(
        exploratory_train, load_replay_testbench(fixed_train_path)
    )
    combined_validation = _combine_strata(
        exploratory_validation, load_replay_testbench(fixed_validation_path)
    )
    combined_train_path = (
        output
        / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_TRAIN_REFERENCE_AUGMENTED_FULL.npz"
    )
    combined_validation_path = (
        output
        / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_VALIDATION_2GROUP_REFERENCE_AUGMENTED_FULL.npz"
    )
    combined_train_artifacts = combined_train.save(combined_train_path)
    combined_validation_artifacts = combined_validation.save(
        combined_validation_path
    )
    combined_train_audit = _audit(combined_train)
    combined_validation_audit = _audit(combined_validation)
    cross_split_gates = {
        "fixed_reference_train_passed": bool(fixed_train["all_gates_passed"]),
        "fixed_reference_validation_passed": bool(
            fixed_validation["all_gates_passed"]
        ),
        "combined_train_passed": bool(combined_train_audit["all_gates_passed"]),
        "combined_validation_passed": bool(
            combined_validation_audit["all_gates_passed"]
        ),
        "train_validation_gaze_sources_disjoint": not bool(
            set(fixed_train["gaze_trials_used"])
            & set(fixed_validation["gaze_trials_used"])
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "fixed-zero stable-operation reference augmentation",
        "training_started": False,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "sac_updates": 0,
        "gaze_mechanism_changed": False,
        "patient_mechanism_changed": False,
        "reward_changed": False,
        "observation_changed": False,
        "action_contract_changed": False,
        "fixed_reference_train": fixed_train,
        "fixed_reference_validation": fixed_validation,
        "combined_train": {
            "artifacts": combined_train_artifacts,
            **combined_train_audit,
        },
        "combined_validation": {
            "artifacts": combined_validation_artifacts,
            **combined_validation_audit,
        },
        "cross_split_gates": cross_split_gates,
        "all_gates_passed": all(cross_split_gates.values()),
    }
    report_path = (
        output / "E1_CONSTRAINED_COMPLETE_SESSION_REFERENCE_AUGMENTATION_AUDIT.json"
    )
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "report": str(report_path),
        "all_gates_passed": report["all_gates_passed"],
        "fixed_train_episodes": fixed_train["episode_count"],
        "fixed_validation_episodes": fixed_validation["episode_count"],
        "combined_train_episodes": combined_train_audit["episode_count"],
        "combined_validation_episodes": combined_validation_audit["episode_count"],
        "combined_train_direction_coverage": (
            combined_train_audit["direction_coverage"]
        ),
        "combined_validation_direction_coverage": (
            combined_validation_audit["direction_coverage"]
        ),
        "cross_split_gates": cross_split_gates,
    }, indent=2))
    return 0 if report["all_gates_passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validation-two-group", action="store_true")
    parser.add_argument("--fixed-reference-augmentation", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    config_path = args.config.resolve()
    config = V10EnvConfig.from_yaml(config_path)
    selected_modes = sum(bool(value) for value in (
        args.smoke,
        args.validation_two_group,
        args.fixed_reference_augmentation,
    ))
    if selected_modes > 1:
        parser.error(
            "--smoke, --validation-two-group, and "
            "--fixed-reference-augmentation are mutually exclusive"
        )
    output = ROOT / "reports"
    if args.fixed_reference_augmentation:
        return _run_fixed_reference_augmentation(
            config=config,
            config_path=config_path,
            output=output,
            workers=args.workers,
        )
    if args.smoke:
        train_scenarios = _smoke_scenarios(1, 20260804)
        validation_scenarios = _smoke_scenarios(101, 20260805)
        suffix = "SMOKE"
    elif args.validation_two_group:
        train_scenarios = ()
        validation_scenarios = enumerate_replay_scenarios(
            group_ids=(101, 102),
            periods_seconds=(9.5,),
            seed_namespace=20260805,
        )
        suffix = "2GROUP_FULL"
    else:
        train_scenarios = enumerate_replay_scenarios(
            group_ids=(1, 2), periods_seconds=(8.0, 11.0), seed_namespace=20260804
        )
        validation_scenarios = enumerate_replay_scenarios(
            group_ids=(101,), periods_seconds=(9.5,), seed_namespace=20260805
        )
        suffix = "FULL"
    if args.validation_two_group:
        train = _reuse_existing(
            output / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_TRAIN_FULL.npz"
        )
    else:
        train = _build(
            config=config,
            config_path=config_path,
            scenarios=train_scenarios,
            split="train",
            gaze_trials=set(range(48)),
            destination=output / f"E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_TRAIN_{suffix}.npz",
            workers=args.workers,
        )
    validation = _build(
        config=config,
        config_path=config_path,
        scenarios=validation_scenarios,
        split="validation",
        gaze_trials=set(range(48, 64)),
        destination=output / f"E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_VALIDATION_{suffix}.npz",
        workers=args.workers,
    )
    cross_split_gates = {
        "train_validation_gaze_sources_disjoint": not bool(
            set(train["gaze_trials_used"]) & set(validation["gaze_trials_used"])
        ),
        "train_passed": bool(train["all_gates_passed"]),
        "validation_passed": bool(validation["all_gates_passed"]),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "constrained complete-session replay collection and audit",
        "smoke": bool(args.smoke),
        "training_started": False,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "sac_updates": 0,
        "gaze_mechanism_changed": False,
        "patient_mechanism_changed": False,
        "reward_changed": False,
        "observation_changed": False,
        "action_contract_changed": False,
        "train": train,
        "validation": validation,
        "cross_split_gates": cross_split_gates,
        "all_gates_passed": all(cross_split_gates.values()),
    }
    report_path = output / f"E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_{suffix}_AUDIT.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "report": str(report_path),
        "all_gates_passed": report["all_gates_passed"],
        "train": {
            "episodes": train["episode_count"],
            "action_changes": train["action_changes_per_episode"],
            "run_blocks": train["completed_action_run_blocks"],
            "gates": train["gates"],
        },
        "validation": {
            "episodes": validation["episode_count"],
            "action_changes": validation["action_changes_per_episode"],
            "run_blocks": validation["completed_action_run_blocks"],
            "gates": validation["gates"],
        },
        "cross_split_gates": cross_split_gates,
    }, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
