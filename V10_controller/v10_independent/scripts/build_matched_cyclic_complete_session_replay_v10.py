"""Build matched cyclic complete-session replay without learner updates."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_constrained_complete_session_replay_v10 import (  # noqa: E402
    _audit as _constrained_audit,
    _merge_chunks,
    _smoke_scenarios,
)
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import CONFIGURATION_REVISION  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.constrained_session_replay import (  # noqa: E402
    collect_constrained_session_replay,
)
from v10_policy.replay_testbench import (  # noqa: E402
    ReplayScenario,
    ReplayTestbench,
    enumerate_replay_scenarios,
)


CONTRACT = (
    ROOT / "docs" / "V10_MATCHED_CYCLIC_COMPLETE_SESSION_REPLAY_CONTRACT.md"
)
GRID_ROTATION_COUNT = 7
SMOKE_DATASET = (
    ROOT / "reports" / "E1_MATCHED_CYCLIC_COMPLETE_SESSION_REPLAY_TRAIN_SMOKE.npz"
)
SMOKE_REPORT = (
    ROOT / "reports" / "E1_MATCHED_CYCLIC_COMPLETE_SESSION_REPLAY_SMOKE_AUDIT.json"
)
FULL_DATASET = (
    ROOT / "reports" / "E1_MATCHED_CYCLIC_COMPLETE_SESSION_REPLAY_TRAIN_FULL.npz"
)
FULL_REPORT = (
    ROOT / "reports" / "E1_MATCHED_CYCLIC_COMPLETE_SESSION_REPLAY_FULL_AUDIT.json"
)


def _expand_matched_scenarios(
    base_scenarios: Sequence[ReplayScenario],
) -> tuple[tuple[ReplayScenario, ...], tuple[int, ...], tuple[int, ...]]:
    episodes: list[ReplayScenario] = []
    rotations: list[int] = []
    base_ids: list[int] = []
    for scenario in base_scenarios:
        for rotation in range(GRID_ROTATION_COUNT):
            episodes.append(scenario)
            rotations.append(rotation)
            base_ids.append(scenario.scenario_id)
    return tuple(episodes), tuple(rotations), tuple(base_ids)


def _collect_chunk(
    task: tuple[str, tuple[ReplayScenario, ...], str, tuple[int, ...]],
) -> ReplayTestbench:
    config_path_text, base_scenarios, split, gaze_trials = task
    config_path = Path(config_path_text)
    scenarios, rotations, base_ids = _expand_matched_scenarios(base_scenarios)
    return collect_constrained_session_replay(
        V10EnvConfig.from_yaml(config_path),
        scenarios,
        split_name=split,
        allowed_gaze_trials=set(gaze_trials),
        config_path=config_path,
        cyclic_grid_rotations=rotations,
        base_scenario_ids=base_ids,
        additional_provenance_paths=(Path(__file__), CONTRACT),
    )


def _collect(
    *,
    config_path: Path,
    base_scenarios: tuple[ReplayScenario, ...],
    workers: int,
) -> ReplayTestbench:
    if workers <= 1:
        return _collect_chunk((
            str(config_path), base_scenarios, "train_matched_cyclic",
            tuple(range(48)),
        ))
    chunks = tuple(
        tuple(chunk.tolist())
        for chunk in np.array_split(
            np.asarray(base_scenarios, dtype=object), workers
        )
        if len(chunk)
    )
    tasks = [
        (str(config_path), chunk, "train_matched_cyclic", tuple(range(48)))
        for chunk in chunks
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        parts = list(executor.map(_collect_chunk, tasks))
    return _merge_chunks(parts, workers=workers)


def _one_value(values: np.ndarray) -> bool:
    if np.issubdtype(values.dtype, np.floating):
        return bool(np.allclose(values, values[0], rtol=0.0, atol=1e-7))
    return bool(np.all(values == values[0]))


def _matched_audit(
    dataset: ReplayTestbench,
    *,
    config: V10EnvConfig,
) -> dict[str, Any]:
    arrays = dataset.arrays
    action_contract = ActionContract(config.action_profile)
    residual_grid = np.asarray(
        action_contract.calibration_residual_grid, dtype=np.float64
    )
    normalized_grid = np.asarray([
        action_contract.residual_to_normalized([value])[0]
        for value in residual_grid
    ])
    episode_base_ids = arrays["episode_base_scenario_ids"].astype(np.int64)
    episode_ids = arrays["episode_episode_ids"].astype(np.int64)
    base_ids = np.unique(episode_base_ids)
    metadata_names = (
        "episode_scenario_ids",
        "episode_group_ids",
        "episode_seeds",
        "episode_abilities",
        "episode_behavior_profile_codes",
        "episode_low_recruitment_fractions",
        "episode_initial_phases_rad",
        "episode_trajectory_periods_seconds",
        "episode_gaze_source_sequence_indices",
        "episode_gaze_source_start_indices",
    )
    rotation_failures = 0
    metadata_failures = 0
    initial_observation_failures = 0
    time_grid_failures = 0
    run_action_constancy_failures = 0
    balanced_run_failures = 0
    common_run_counts: list[int] = []
    maximum_initial_observation_difference = 0.0

    for base_id in base_ids:
        episode_rows = np.flatnonzero(episode_base_ids == base_id)
        rotations = arrays["episode_action_schedule_rotations"][episode_rows]
        if not (
            len(episode_rows) == GRID_ROTATION_COUNT
            and np.array_equal(np.sort(rotations), np.arange(GRID_ROTATION_COUNT))
        ):
            rotation_failures += 1
        if any(not _one_value(arrays[name][episode_rows]) for name in metadata_names):
            metadata_failures += 1

        transition_groups = [
            np.flatnonzero(arrays["episode_ids"] == episode_ids[row])
            for row in episode_rows
        ]
        initial_observations = np.stack([
            arrays["observations"][indices[0]] for indices in transition_groups
        ])
        initial_difference = float(np.max(np.abs(
            initial_observations - initial_observations[0]
        )))
        maximum_initial_observation_difference = max(
            maximum_initial_observation_difference, initial_difference
        )
        if initial_difference > 1e-7:
            initial_observation_failures += 1
        reference_steps = arrays["step_indices"][transition_groups[0]]
        reference_times = arrays["time_seconds"][transition_groups[0]]
        if any(
            not np.array_equal(arrays["step_indices"][indices], reference_steps)
            or not np.allclose(
                arrays["time_seconds"][indices], reference_times,
                rtol=0.0, atol=1e-7,
            )
            for indices in transition_groups[1:]
        ):
            time_grid_failures += 1

        run_sets = [
            set(arrays["action_run_ids"][indices].astype(int).tolist())
            for indices in transition_groups
        ]
        common_runs = sorted(set.intersection(*run_sets))
        common_run_counts.append(len(common_runs))
        for run_id in common_runs:
            commands: list[float] = []
            for indices in transition_groups:
                run_indices = indices[arrays["action_run_ids"][indices] == run_id]
                values = arrays["commanded_actions"][run_indices, 0]
                if not np.allclose(values, values[0], rtol=0.0, atol=1e-7):
                    run_action_constancy_failures += 1
                commands.append(float(values[0]))
            if not np.allclose(
                np.sort(commands), np.sort(normalized_grid),
                rtol=0.0, atol=1e-6,
            ):
                balanced_run_failures += 1

    commanded = arrays["commanded_actions"][:, 0].astype(np.float64)
    command_is_grid = np.any(
        np.isclose(
            commanded[:, None], normalized_grid[None, :],
            rtol=0.0, atol=1e-6,
        ),
        axis=1,
    )
    gates = {
        "seven_rotations_exactly_once_per_base_scenario": rotation_failures == 0,
        "matched_patient_seed_gaze_and_trajectory_metadata": metadata_failures == 0,
        "identical_initial_observation_across_rotations": (
            initial_observation_failures == 0
        ),
        "matched_learner_time_grid_across_rotations": time_grid_failures == 0,
        "commands_only_use_calibration_grid": bool(np.all(command_is_grid)),
        "one_command_per_action_run": run_action_constancy_failures == 0,
        "common_run_positions_cover_full_grid": balanced_run_failures == 0,
    }
    return {
        "base_scenario_count": int(len(base_ids)),
        "expected_episode_count": int(len(base_ids) * GRID_ROTATION_COUNT),
        "rotation_failures": rotation_failures,
        "metadata_failures": metadata_failures,
        "initial_observation_failures": initial_observation_failures,
        "maximum_initial_observation_difference": (
            maximum_initial_observation_difference
        ),
        "time_grid_failures": time_grid_failures,
        "run_action_constancy_failures": run_action_constancy_failures,
        "balanced_run_failures": balanced_run_failures,
        "common_balanced_run_positions": {
            "minimum": int(np.min(common_run_counts)),
            "median": float(np.median(common_run_counts)),
            "maximum": int(np.max(common_run_counts)),
            "per_base_scenario": common_run_counts,
        },
        "calibration_residual_grid": residual_grid.tolist(),
        "calibration_normalized_grid": normalized_grid.tolist(),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def _run(*, full: bool, workers: int, config_path: Path) -> int:
    destination = FULL_DATASET if full else SMOKE_DATASET
    report_path = FULL_REPORT if full else SMOKE_REPORT
    if destination.exists() or destination.with_suffix(".manifest.json").exists():
        raise FileExistsError(f"replay artifact already exists: {destination}")
    if report_path.exists():
        raise FileExistsError(f"audit report already exists: {report_path}")
    if full:
        if not SMOKE_REPORT.exists():
            raise FileNotFoundError("matched-cyclic smoke audit must run first")
        smoke = json.loads(SMOKE_REPORT.read_text(encoding="utf-8"))
        if not smoke.get("all_gates_passed", False):
            raise RuntimeError("matched-cyclic smoke audit did not pass")
        base_scenarios = enumerate_replay_scenarios(
            group_ids=(1, 2),
            periods_seconds=(8.0, 11.0),
            seed_namespace=20260804,
        )
    else:
        base_scenarios = _smoke_scenarios(1, 20260804)

    config = V10EnvConfig.from_yaml(config_path)
    dataset = _collect(
        config_path=config_path,
        base_scenarios=base_scenarios,
        workers=workers,
    )
    constrained = _constrained_audit(dataset)
    matched = _matched_audit(dataset, config=config)
    artifacts = dataset.save(destination)
    gates = {
        "constrained_session_audit_passed": bool(constrained["all_gates_passed"]),
        "matched_cyclic_audit_passed": bool(matched["all_gates_passed"]),
        "episode_count_matches_contract": (
            constrained["episode_count"] == matched["expected_episode_count"]
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "matched cyclic complete-session replay collection and audit",
        "contract": str(CONTRACT.resolve()),
        "smoke": not full,
        "excluded_from_training": not full,
        "training_started": False,
        "optimizer_steps": 0,
        "critic_updates": 0,
        "actor_updates": 0,
        "sac_updates": 0,
        "gaze_mechanism_changed": False,
        "patient_mechanism_changed": False,
        "reward_changed": False,
        "observation_changed": False,
        "action_contract_changed": False,
        "artifacts": artifacts,
        "constrained_session_audit": constrained,
        "matched_cyclic_audit": matched,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "report": str(report_path),
        "dataset": str(destination),
        "base_scenarios": matched["base_scenario_count"],
        "episodes": constrained["episode_count"],
        "common_balanced_run_positions": (
            matched["common_balanced_run_positions"]
        ),
        "gates": gates,
        "all_gates_passed": report["all_gates_passed"],
    }, indent=2))
    return 0 if report["all_gates_passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    return _run(
        full=bool(args.full),
        workers=args.workers,
        config_path=args.config.resolve(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
