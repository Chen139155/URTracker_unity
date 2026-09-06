"""Recollect the approved single-timeline replay under observation contract 0.9."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_constrained_complete_session_replay_v10 import (  # noqa: E402
    _audit as constrained_audit,
    _smoke_scenarios,
)
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.constrained_session_replay import (  # noqa: E402
    collect_constrained_session_replay,
)
from v10_policy.replay_testbench import (  # noqa: E402
    ReplayTestbench,
    _sampling_weights,
    _sha256,
    load_replay_testbench,
)
from v10_policy.sequential_replay import (  # noqa: E402
    eligible_sequence_start_mask,
    previous_actions_by_episode,
    select_rotating_timeline_positions,
)


SOURCE = ROOT / "reports" / "E1_ACTION_IDENTIFYING_COMPLETE_SESSION_SMOKE.npz"
DATASET = ROOT / "reports" / "E1_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_SMOKE.npz"
REPORT = ROOT / "reports" / "E1_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_AUDIT.json"
CONTRACT = ROOT / "docs" / "V10_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_CONTRACT.md"
CONFIG = ROOT / "configs" / "v10_default.yaml"
SEQUENCE_STEPS = 12
RESPONSE_STEPS = 4
EXPECTED_SELECTION_ROWS = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3]


def _maximum_absolute_difference(left: np.ndarray, right: np.ndarray) -> float:
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.shape != right_array.shape:
        return float("inf")
    if left_array.size == 0:
        return 0.0
    return float(np.max(np.abs(left_array.astype(np.float64) - right_array.astype(np.float64))))


def _action_indices(actions: np.ndarray, config: V10EnvConfig) -> np.ndarray:
    contract = ActionContract(config.action_profile)
    grid = np.asarray(
        [
            contract.residual_to_normalized([value])[0]
            for value in contract.calibration_residual_grid
        ],
        dtype=np.float64,
    )
    values = np.asarray(actions, dtype=np.float64).reshape(-1)
    matches = np.isclose(values[:, None], grid[None, :], rtol=0.0, atol=1e-6)
    if not np.all(np.sum(matches, axis=1) == 1):
        raise ValueError("commanded action outside the registered grid")
    return np.argmax(matches, axis=1)


def _directed_transition_counts(
    arrays: dict[str, np.ndarray], config: V10EnvConfig
) -> np.ndarray:
    counts = np.zeros((7, 7), dtype=np.int64)
    action_indices = _action_indices(arrays["commanded_actions"], config)
    for episode_id in np.unique(arrays["episode_ids"]):
        indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        indices = indices[np.argsort(arrays["step_indices"][indices])]
        for local_index in np.flatnonzero(arrays["action_changed"][indices]):
            if local_index == 0:
                continue
            previous = action_indices[indices[local_index - 1]]
            current = action_indices[indices[local_index]]
            counts[previous, current] += 1
    return counts


def _selected_source(source: ReplayTestbench) -> tuple[np.ndarray, np.ndarray]:
    positions = select_rotating_timeline_positions(
        source.arrays["episode_base_scenario_ids"],
        source.arrays["episode_action_schedule_rows"],
    )
    episode_ids = source.arrays["episode_episode_ids"][positions]
    transition_indices = np.concatenate(
        [
            np.flatnonzero(source.arrays["episode_ids"] == episode_id)
            for episode_id in episode_ids
        ]
    )
    return positions, transition_indices


def _collect() -> tuple[ReplayTestbench, dict[str, Any]]:
    source = load_replay_testbench(SOURCE)
    source_positions, source_transition_indices = _selected_source(source)
    source_arrays = source.arrays
    config = V10EnvConfig.from_yaml(CONFIG)

    base_scenarios = _smoke_scenarios(group_id=11, seed_namespace=20260815)
    selected_rows = tuple(EXPECTED_SELECTION_ROWS)
    base_ids = tuple(scenario.scenario_id for scenario in base_scenarios)
    collected = collect_constrained_session_replay(
        config,
        base_scenarios,
        split_name="single_timeline_sequential_training_pool_smoke",
        allowed_gaze_trials=set(range(48)),
        config_path=CONFIG,
        transition_balanced_grid_rows=selected_rows,
        base_scenario_ids=base_ids,
        additional_provenance_paths=(Path(__file__), CONTRACT, SOURCE),
        include_reward_components=True,
    )
    arrays = collected.arrays
    arrays["previous_commanded_actions"] = previous_actions_by_episode(
        arrays["episode_ids"], arrays["commanded_actions"]
    )
    arrays["sequence_start_eligible"] = eligible_sequence_start_mask(
        arrays["episode_ids"],
        arrays["step_indices"],
        arrays["commanded_actions"],
        arrays["action_changed"],
        sequence_steps=SEQUENCE_STEPS,
        response_steps=RESPONSE_STEPS,
    )
    arrays["sampling_weights"] = _sampling_weights(arrays["joint_state_codes"])

    selected_source_transitions = {
        name: values[source_transition_indices]
        for name, values in source_arrays.items()
        if not name.startswith("episode_") and len(values) == len(source_arrays["rewards"])
    }
    transition_comparisons = {
        name: _maximum_absolute_difference(arrays[name], selected_source_transitions[name])
        for name in (
            "commanded_actions",
            "actions",
            "residual_actions",
            "rewards",
            "r_tracking",
            "r_robot_contribution",
            "r_action_smoothness",
        )
    }
    episode_comparisons = {
        name: _maximum_absolute_difference(
            arrays[name], source_arrays[name][source_positions]
        )
        for name in (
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
            "episode_base_scenario_ids",
            "episode_action_schedule_rows",
        )
    }
    reward_component_error = np.abs(
        arrays["rewards"]
        - arrays["r_tracking"]
        - arrays["r_robot_contribution"]
        - arrays["r_action_smoothness"]
    )
    validation = collected.validate()
    constrained = constrained_audit(collected)
    transition_counts = _directed_transition_counts(arrays, config)
    nonself_counts = transition_counts.copy()
    np.fill_diagonal(nonself_counts, 0)
    eligible_by_episode = {
        str(int(episode_id)): int(
            np.sum(
                arrays["sequence_start_eligible"]
                & (arrays["episode_ids"] == episode_id)
            )
        )
        for episode_id in np.unique(arrays["episode_ids"])
    }
    observation_finite_and_bounded = bool(
        np.isfinite(arrays["observations"]).all()
        and np.isfinite(arrays["next_observations"]).all()
        and np.max(np.abs(arrays["observations"])) <= 1.0
        and np.max(np.abs(arrays["next_observations"])) <= 1.0
    )
    gates = {
        "source_contract_is_0p8": (
            source.manifest.get("observation_contract")
            == "0.8-task-kinematics-observable"
        ),
        "current_contract_is_0p9": (
            OBSERVATION_CONTRACT_VERSION == "0.9-mixed-task-frame-observable"
        ),
        "selected_rows_match_contract": list(selected_rows) == EXPECTED_SELECTION_ROWS,
        "eighteen_complete_episodes": (
            validation["episode_count"] == 18
            and validation["incomplete_episodes"] == 0
        ),
        "nine_hundred_ordered_transitions": validation["transition_count"] == 900,
        "observation_dimension_is_19": arrays["observations"].shape == (900, 19),
        "observations_finite_and_bounded": observation_finite_and_bounded,
        "observation_continuity": validation["continuity_failures"] == 0,
        "gaze_source_and_start_exact": (
            episode_comparisons["episode_gaze_source_sequence_indices"] == 0.0
            and episode_comparisons["episode_gaze_source_start_indices"] == 0.0
        ),
        "scenario_metadata_exact": all(
            difference == 0.0
            for name, difference in episode_comparisons.items()
            if name
            not in {
                "episode_gaze_source_sequence_indices",
                "episode_gaze_source_start_indices",
            }
        ),
        "commanded_and_executed_actions_exact": all(
            transition_comparisons[name] == 0.0
            for name in ("commanded_actions", "actions", "residual_actions")
        ),
        "reward_and_decomposition_match_source": all(
            transition_comparisons[name] <= 1e-12
            for name in (
                "rewards",
                "r_tracking",
                "r_robot_contribution",
                "r_action_smoothness",
            )
        ),
        "reward_components_exact": float(np.max(reward_component_error)) <= 1e-10,
        "all_seven_actions_present": len(np.unique(_action_indices(arrays["commanded_actions"], config))) == 7,
        "all_42_directed_nonself_transitions": int(np.count_nonzero(nonself_counts)) == 42,
        "eligible_window_in_every_episode": min(eligible_by_episode.values()) > 0,
        "expected_eligible_window_count": int(np.sum(arrays["sequence_start_eligible"])) == 583,
        "constrained_session_contract_passed": bool(constrained["all_gates_passed"]),
        "no_numerical_failure": validation["numerical_failure_count"] == 0,
        "no_robot_force_limit": validation["robot_force_limited_count"] == 0,
    }
    audit = {
        "source_observation_contract": source.manifest["observation_contract"],
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "selected_source_episode_ids": source_arrays["episode_episode_ids"][source_positions].astype(int).tolist(),
        "selected_schedule_rows": list(selected_rows),
        "episode_metadata_maximum_absolute_differences": episode_comparisons,
        "transition_maximum_absolute_differences": transition_comparisons,
        "directed_action_transition_counts": transition_counts.tolist(),
        "eligible_sequence_start_count": int(np.sum(arrays["sequence_start_eligible"])),
        "eligible_sequence_starts_by_episode": eligible_by_episode,
        "sequence_steps": SEQUENCE_STEPS,
        "response_steps": RESPONSE_STEPS,
        "validation": validation,
        "constrained_session_audit": constrained,
        "maximum_reward_decomposition_error": float(np.max(reward_component_error)),
        "maximum_observation_absolute_value": float(
            max(np.max(np.abs(arrays["observations"])), np.max(np.abs(arrays["next_observations"])))
        ),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    manifest = dict(collected.manifest)
    manifest.update(
        {
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "split": "single_timeline_sequential_training_pool_smoke",
            "source_dataset": str(SOURCE.resolve()),
            "source_dataset_sha256": _sha256(SOURCE),
            "source_manifest_sha256": _sha256(SOURCE.with_suffix(".manifest.json")),
            "timeline_selection": "one row per base; row equals sorted base offset modulo seven",
            "sequence_steps": SEQUENCE_STEPS,
            "response_steps": RESPONSE_STEPS,
            "learner_visible_fields": [
                "observations",
                "previous_commanded_actions",
                "commanded_actions",
                "rewards",
                "next_observations",
                "terminated",
                "truncated",
            ],
            "audit_only_metadata_retained": True,
            "matched_seven_branch_role": "counterfactual diagnostics only",
            "simulator_outer_steps": int(np.sum(arrays["block_outer_step_count"])),
            "optimizer_steps": 0,
        }
    )
    return ReplayTestbench(arrays=arrays, manifest=manifest), audit


def run() -> dict[str, Any]:
    existing = [
        path
        for path in (DATASET, DATASET.with_suffix(".manifest.json"), REPORT)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "standard single-timeline artifacts already exist: "
            + ", ".join(str(path) for path in existing)
        )
    dataset, audit = _collect()
    if not audit["all_gates_passed"]:
        failed = [name for name, passed in audit["gates"].items() if not passed]
        raise RuntimeError(
            "recollection audit failed before artifact write: " + ", ".join(failed)
        )
    saved = dataset.save(DATASET)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "source_dataset": str(SOURCE.resolve()),
        "dataset": saved,
        "scope": "exact single-timeline recollection and data-interface audit",
        "simulator_outer_steps": int(np.sum(dataset.arrays["block_outer_step_count"])),
        "optimizer_steps": 0,
        "critic_training_started": False,
        "actor_training_started": False,
        "sac_training_started": False,
        "audit": audit,
        "all_gates_passed": True,
        "decision": "eligible for the approved small sequential Critic audit",
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "dataset": str(DATASET),
                "all_gates_passed": report["all_gates_passed"],
                "eligible_sequence_start_count": report["audit"]["eligible_sequence_start_count"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
