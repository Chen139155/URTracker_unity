"""Build the approved one-timeline sequential replay without simulator steps."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.replay_testbench import (  # noqa: E402
    ReplayTestbench,
    _sampling_weights,
    _sha256,
    load_replay_testbench,
)
from v10_policy.sequential_replay import (  # noqa: E402
    GAZE_COLUMNS,
    LEGACY_GAZE_TASK_PLANE_SCALE,
    subset_single_timeline_arrays,
)


SOURCE = ROOT / "reports" / "E1_ACTION_IDENTIFYING_COMPLETE_SESSION_SMOKE.npz"
DATASET = ROOT / "reports" / "E1_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_SMOKE.npz"
REPORT = ROOT / "reports" / "E1_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_AUDIT.json"
CONTRACT = ROOT / "docs" / "V10_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_CONTRACT.md"
CONFIG = ROOT / "configs" / "v10_default.yaml"
SEQUENCE_STEPS = 12
RESPONSE_STEPS = 4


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


def _build() -> tuple[ReplayTestbench, dict[str, Any]]:
    source = load_replay_testbench(SOURCE)
    source_manifest = source.manifest
    if source_manifest.get("observation_contract") != "0.8-task-kinematics-observable":
        raise ValueError("source replay does not use the expected 0.8 observation")
    source_errors = np.concatenate(
        (
            source.arrays["observations"][:, 5:7],
            source.arrays["next_observations"][:, 5:7],
        ),
        axis=0,
    )
    if np.any(np.abs(source_errors) >= 1.0 - 1e-7):
        raise RuntimeError(
            "the 0.8 source clipped global error components before storage; "
            "task-local errors require recollecting the selected episodes"
        )
    arrays = subset_single_timeline_arrays(source.arrays)
    arrays["sampling_weights"] = _sampling_weights(arrays["joint_state_codes"])
    config = V10EnvConfig.from_yaml(CONFIG)
    manifest = dict(source_manifest)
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
            "source_observation_contract": source_manifest["observation_contract"],
            "observation_projection": "global_target_with_task_local_velocity_and_error",
            "legacy_gaze_scale_correction": {
                "source_scale": LEGACY_GAZE_TASK_PLANE_SCALE,
                "operation": (
                    "divide e_c and gaze-history moments by source scale, "
                    "then clip to [0,1]"
                ),
            },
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
            "simulator_steps": 0,
            "optimizer_steps": 0,
            "source_hashes": {
                str(path.resolve()): _sha256(path)
                for path in (
                    SOURCE,
                    SOURCE.with_suffix(".manifest.json"),
                    CONFIG,
                    CONTRACT,
                    ROOT / "src" / "v10_policy" / "sequential_replay.py",
                    Path(__file__),
                )
            },
        }
    )
    dataset = ReplayTestbench(arrays=arrays, manifest=manifest)
    validation = dataset.validate()
    counts = _directed_transition_counts(arrays, config)
    nonself = counts.copy()
    np.fill_diagonal(nonself, 0)
    component_error = np.abs(
        arrays["rewards"]
        - arrays["r_tracking"]
        - arrays["r_robot_contribution"]
        - arrays["r_action_smoothness"]
    )
    eligible_by_episode = {
        str(int(episode_id)): int(
            np.sum(
                arrays["sequence_start_eligible"]
                & (arrays["episode_ids"] == episode_id)
            )
        )
        for episode_id in np.unique(arrays["episode_ids"])
    }
    selected_rows = arrays["episode_action_schedule_rows"].astype(int).tolist()
    selected_positions = [
        int(
            np.flatnonzero(
                (source.arrays["episode_base_scenario_ids"] == base_id)
                & (source.arrays["episode_action_schedule_rows"] == offset % 7)
            )[0]
        )
        for offset, base_id in enumerate(
            np.unique(source.arrays["episode_base_scenario_ids"])
        )
    ]
    selected_source_episode_ids = source.arrays["episode_episode_ids"][
        selected_positions
    ]
    source_transition_mask = np.isin(
        source.arrays["episode_ids"], selected_source_episode_ids
    )
    source_selected = source.arrays["observations"][source_transition_mask]
    source_selected_next = source.arrays["next_observations"][
        source_transition_mask
    ]
    unchanged_columns = np.asarray(
        [index for index in np.r_[0:3, 7:19] if index not in GAZE_COLUMNS]
    )
    expected_gaze = np.clip(
        source_selected[:, GAZE_COLUMNS] / LEGACY_GAZE_TASK_PLANE_SCALE,
        0.0,
        1.0,
    )
    source_gaze_max = float(
        max(
            np.max(source_selected[:, GAZE_COLUMNS]),
            np.max(source_selected_next[:, GAZE_COLUMNS]),
        )
    )
    gates = {
        "one_timeline_per_base_scenario": (
            len(np.unique(arrays["base_scenario_ids"]))
            == len(arrays["episode_episode_ids"])
            == 18
        ),
        "eighteen_complete_episodes": validation["episode_count"] == 18,
        "nine_hundred_ordered_transitions": validation["transition_count"] == 900,
        "rotating_rows_match_contract": selected_rows
        == [index % 7 for index in range(18)],
        "all_seven_actions_present": len(np.unique(_action_indices(arrays["commanded_actions"], config))) == 7,
        "all_42_directed_nonself_transitions": int(np.count_nonzero(nonself)) == 42,
        "eligible_window_in_every_episode": min(eligible_by_episode.values()) > 0,
        "observation_dimension_is_19": arrays["observations"].shape[1] == 19,
        "observation_projection_preserves_other_fields": float(
            np.max(np.abs(arrays["observations"][:, unchanged_columns] - source_selected[:, unchanged_columns]))
        ) == 0.0,
        "legacy_gaze_fields_not_preclipped": source_gaze_max < 1.0,
        "legacy_gaze_scale_corrected": bool(
            np.allclose(
                arrays["observations"][:, GAZE_COLUMNS],
                expected_gaze,
                rtol=0.0,
                atol=1e-7,
            )
        ),
        "observations_finite_and_bounded": bool(
            np.isfinite(arrays["observations"]).all()
            and np.isfinite(arrays["next_observations"]).all()
            and np.max(np.abs(arrays["observations"])) <= 1.0
            and np.max(np.abs(arrays["next_observations"])) <= 1.0
        ),
        "observation_continuity": validation["continuity_failures"] == 0,
        "reward_components_exact": float(np.max(component_error)) <= 1e-10,
        "no_numerical_failure": validation["numerical_failure_count"] == 0,
        "no_robot_force_limit": validation["robot_force_limited_count"] == 0,
        "no_simulator_or_optimizer_steps": True,
    }
    audit = {
        "source_observation_contract": source_manifest["observation_contract"],
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "selected_schedule_rows": selected_rows,
        "directed_action_transition_counts": counts.tolist(),
        "eligible_sequence_start_count": int(np.sum(arrays["sequence_start_eligible"])),
        "eligible_sequence_starts_by_episode": eligible_by_episode,
        "sequence_steps": SEQUENCE_STEPS,
        "response_steps": RESPONSE_STEPS,
        "validation": validation,
        "maximum_reward_decomposition_error": float(np.max(component_error)),
        "legacy_gaze_source_scale": LEGACY_GAZE_TASK_PLANE_SCALE,
        "legacy_gaze_source_maximum_before_correction": source_gaze_max,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    return dataset, audit


def run() -> dict[str, Any]:
    if DATASET.exists() or DATASET.with_suffix(".manifest.json").exists() or REPORT.exists():
        raise FileExistsError("single-timeline smoke artifact already exists")
    dataset, audit = _build()
    saved = dataset.save(DATASET)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "source_dataset": str(SOURCE.resolve()),
        "dataset": saved,
        "scope": "single-timeline sequential replay data/interface audit",
        "simulator_steps": 0,
        "optimizer_steps": 0,
        "critic_training_started": False,
        "actor_training_started": False,
        "sac_training_started": False,
        "audit": audit,
        "all_gates_passed": audit["all_gates_passed"],
        "decision": (
            "data interface eligible for a separately approved learner audit"
            if audit["all_gates_passed"]
            else "stop before any learner update"
        ),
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
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
