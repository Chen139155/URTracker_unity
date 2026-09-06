"""Collect the formal 72-episode current-contract closed-loop dataset.

This collector is deliberately separate from the nine-case smoke collector.
It reuses the already audited episode runner and records one complete episode
for every task group (8) crossed with the nine patient cases (3 abilities x 3
response branches).  No learner or network update is performed.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_dk120_nine_case_closed_loop_smoke_v10 as smoke  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decisions_per_episode,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
DATASET = ROOT / "reports" / "E1_DK120_FORMAL_72_EPISODE_DATASET.npz"
REPORT = ROOT / "reports" / "E1_DK120_FORMAL_72_EPISODE_DATASET.json"
SMOKE_DATASET = ROOT / "reports" / "E1_DK120_NINE_CASE_CLOSED_LOOP_SMOKE_R2.npz"
SMOKE_REPORT = ROOT / "reports" / "E1_DK120_NINE_CASE_CLOSED_LOOP_SMOKE_R2.json"
SCHEDULE_SEED = smoke.SCHEDULE_SEED
TRAINING_GAZE_TRIALS = frozenset(range(48))
VALIDATION_GAZE_TRIALS = frozenset(range(48, 56))
TEST_GAZE_TRIALS = frozenset(range(56, 64))
EXPECTED_SCENARIO_COUNT = 72
EXPECTED_GROUP_COUNT = 8
EXPECTED_CASES_PER_GROUP = 9
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050
SMOKE_METADATA_ARRAYS = frozenset(
    {
        "scenario_ids",
        "scenario_group_ids",
        "abilities",
        "response_branches",
        "residual_grid",
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _all_numeric_finite(payload: dict[str, np.ndarray]) -> bool:
    return all(
        np.all(np.isfinite(value))
        for value in payload.values()
        if value.dtype.kind not in "USOb"
    )


def _case_key(summary: dict[str, Any]) -> tuple[float, str]:
    return float(summary["ability"]), str(summary["response_branch"])


def _build_payload(
    episode_arrays: list[dict[str, np.ndarray]],
    summaries: list[dict[str, Any]],
    residual_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    names = tuple(episode_arrays[0])
    payload = {
        name: np.stack([arrays[name] for arrays in episode_arrays])
        for name in names
    }
    payload.update(
        {
            "scenario_ids": np.asarray(
                [row["scenario_id"] for row in summaries], dtype=np.int64
            ),
            "scenario_group_ids": np.asarray(
                [row["scenario_group_id"] for row in summaries], dtype=np.int64
            ),
            "abilities": np.asarray(
                [row["ability"] for row in summaries], dtype=np.float64
            ),
            "response_branches": np.asarray(
                [row["response_branch"] for row in summaries]
            ),
            "episode_seeds": np.asarray(
                [row["episode_seed"] for row in summaries], dtype=np.int64
            ),
            "declared_scenario_seeds": np.asarray(
                [row["declared_scenario_seed"] for row in summaries],
                dtype=np.int64,
            ),
            "gaze_source_sequence_indices": np.asarray(
                [row["gaze_source_sequence_index"] for row in summaries],
                dtype=np.int64,
            ),
            "gaze_source_start_indices": np.asarray(
                [row["gaze_source_start_index"] for row in summaries],
                dtype=np.int64,
            ),
            "initial_phases_rad": np.asarray(
                [row["initial_phase_rad"] for row in summaries], dtype=np.float64
            ),
            "trajectory_periods_seconds": np.asarray(
                [row["trajectory_period_seconds"] for row in summaries],
                dtype=np.float64,
            ),
            "source_partition": np.asarray(["train"] * len(summaries)),
            "reused_from_nine_case_smoke": np.asarray(
                [row["reused_from_nine_case_smoke"] for row in summaries],
                dtype=bool,
            ),
            "allowed_gaze_trial_min": np.asarray(min(TRAINING_GAZE_TRIALS), dtype=np.int64),
            "allowed_gaze_trial_max": np.asarray(max(TRAINING_GAZE_TRIALS), dtype=np.int64),
            "schedule_seed": np.asarray(SCHEDULE_SEED, dtype=np.int64),
            "residual_grid": np.asarray(residual_grid, dtype=np.float64),
        }
    )
    return payload


def _gates(
    config: V10EnvConfig,
    payload: dict[str, np.ndarray],
    summaries: list[dict[str, Any]],
    residual_grid: np.ndarray,
) -> dict[str, bool]:
    residuals = payload["commanded_residual_actions"][..., 0]
    counts = np.asarray(
        [
            np.sum(np.isclose(residuals, value, rtol=0.0, atol=1e-12))
            for value in residual_grid
        ],
        dtype=np.int64,
    )
    per_episode_counts = np.asarray(
        [
            [
                np.sum(np.isclose(row, value, rtol=0.0, atol=1e-12))
                for value in residual_grid
            ]
            for row in residuals
        ],
        dtype=np.int64,
    )
    group_ids = payload["scenario_group_ids"]
    group_counts = {
        int(group): int(np.sum(group_ids == group))
        for group in sorted(set(group_ids.tolist()))
    }
    cases = {
        (float(ability), str(branch))
        for ability, branch in zip(
            payload["abilities"], payload["response_branches"], strict=True
        )
    }
    expected_cases = {
        (ability, branch)
        for ability in (0.2, 0.5, 0.8)
        for branch in ("stable", "challenge_responsive", "persistent_low")
    }
    complete = all(
        row["decision_count"] == decisions_per_episode(config)
        and row["physical_step_count"] == config.max_steps
        and row["ended_by_time_limit"]
        for row in summaries
    )
    return {
        "current_configuration_and_contract_exact": (
            CONFIGURATION_REVISION == "V10-R20260807-03"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and ACTION_CONTRACT_VERSION == "0.5-upper-range-calibrated"
            and config.action_profile == "k_coupled_d_fixed_m_dk_m080_p120"
        ),
        "exact_72_complete_episodes": len(summaries) == EXPECTED_SCENARIO_COUNT,
        "exact_eight_task_groups": (
            len(group_counts) == EXPECTED_GROUP_COUNT
            and all(count == EXPECTED_CASES_PER_GROUP for count in group_counts.values())
        ),
        "each_group_has_all_nine_patient_cases": all(
            {
                _case_key(row)
                for row in summaries
                if int(row["scenario_group_id"]) == group
            }
            == expected_cases
            for group in group_counts
        )
        and cases == expected_cases,
        "training_gaze_partition_is_explicit": (
            np.all(payload["source_partition"] == "train")
            and int(payload["allowed_gaze_trial_min"]) == 0
            and int(payload["allowed_gaze_trial_max"]) == 47
            and set(np.unique(payload["physical_gaze_source_sequence_index"]).tolist())
            <= TRAINING_GAZE_TRIALS
            and not (TRAINING_GAZE_TRIALS & VALIDATION_GAZE_TRIALS)
            and not (TRAINING_GAZE_TRIALS & TEST_GAZE_TRIALS)
            and not (VALIDATION_GAZE_TRIALS & TEST_GAZE_TRIALS)
        ),
        "nine_smoke_episodes_reused_exactly": bool(
            np.sum(payload["reused_from_nine_case_smoke"]) == 9
            and np.all(payload["reused_from_nine_case_smoke"][:9])
            and not np.any(payload["reused_from_nine_case_smoke"][9:])
        ),
        "all_sessions_complete": complete,
        "all_values_finite": _all_numeric_finite(payload)
        and all(row["all_finite"] for row in summaries),
        "all_eight_actions_in_every_episode": bool(np.all(per_episode_counts >= 6)),
        "aggregate_action_counts_exactly_balanced": bool(
            np.max(counts) - np.min(counts) <= 1
        ),
        "decision_end_actions_reach_commands": bool(
            np.allclose(
                payload["commanded_residual_actions"],
                payload["executed_residual_actions"],
                rtol=0.0,
                atol=5e-8,
            )
        ),
        "physical_gaze_trace_consistent": bool(
            smoke.trace_tools._gaze_trace_is_consistent(payload)
        ),
        "action_changes_applied_stiffness": bool(
            np.ptp(payload["physical_applied_k"]) > 100.0
        ),
        "tracking_and_robot_outcomes_vary": bool(
            np.all(np.ptp(payload["mean_tracking_error_m"], axis=1) > 0.0)
            and np.all(np.ptp(payload["robot_force_impulse_n_s"], axis=1) > 0.0)
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in summaries
        ),
        "zero_network_updates": True,
    }


def run() -> dict[str, Any]:
    if DATASET.exists() or REPORT.exists():
        raise FileExistsError("formal 72-episode artifact already exists; refusing to overwrite")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    scenarios = pilot._training_scenarios()
    if len(scenarios) != EXPECTED_SCENARIO_COUNT:
        raise RuntimeError(f"expected 72 training scenarios, got {len(scenarios)}")
    residual_grid = np.asarray(
        ActionContract(config.action_profile).calibration_residual_grid,
        dtype=np.float64,
    )
    episode_arrays: list[dict[str, np.ndarray]] = []
    summaries: list[dict[str, Any]] = []
    if not SMOKE_DATASET.exists() or not SMOKE_REPORT.exists():
        raise FileNotFoundError("repaired nine-case smoke artifacts are required")
    smoke_report = json.loads(SMOKE_REPORT.read_text(encoding="utf-8"))
    if (
        not smoke_report.get("all_gates_passed")
        or smoke_report.get("configuration_revision") != CONFIGURATION_REVISION
        or smoke_report.get("observation_contract") != OBSERVATION_CONTRACT_VERSION
        or smoke_report.get("action_contract") != ACTION_CONTRACT_VERSION
    ):
        raise RuntimeError("repaired nine-case smoke report is not current-contract eligible")
    with np.load(SMOKE_DATASET, allow_pickle=False) as source:
        if source["scenario_ids"].tolist() != list(range(9)):
            raise RuntimeError("repaired smoke does not contain scenarios 0 through 8")
        if not np.array_equal(source["residual_grid"], residual_grid):
            raise RuntimeError("repaired smoke residual grid is incompatible")
        source_episode_names = tuple(
            name for name in source.files if name not in SMOKE_METADATA_ARRAYS
        )
        for episode_index, scenario in enumerate(scenarios[:9]):
            arrays = {
                name: np.asarray(source[name][episode_index]).copy()
                for name in source_episode_names
            }
            summary = dict(smoke_report["episodes"][episode_index])
            summary.update(
                {
                    "declared_scenario_seed": int(scenario.seed),
                    "initial_phase_rad": float(scenario.initial_phase_rad),
                    "trajectory_period_seconds": float(
                        scenario.trajectory_period_seconds
                    ),
                    "reused_from_nine_case_smoke": True,
                }
            )
            episode_arrays.append(arrays)
            summaries.append(summary)
    for episode_index, scenario in enumerate(scenarios[9:], start=9):
        arrays, summary = smoke._run_episode(
            config,
            scenario,
            episode_index=episode_index,
            residual_grid=residual_grid,
        )
        summary.update(
            {
                "declared_scenario_seed": int(scenario.seed),
                "initial_phase_rad": float(scenario.initial_phase_rad),
                "trajectory_period_seconds": float(
                    scenario.trajectory_period_seconds
                ),
                "reused_from_nine_case_smoke": False,
            }
        )
        episode_arrays.append(arrays)
        summaries.append(summary)
    payload = _build_payload(episode_arrays, summaries, residual_grid)
    gates = _gates(config, payload, summaries, residual_grid)
    if not all(gates.values()):
        failed = [name for name, passed in gates.items() if not passed]
        raise RuntimeError(f"formal collection integrity gates failed: {failed}")
    np.savez_compressed(DATASET, **payload)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "formal 72 complete current-contract balanced-action training episodes",
        "network_updates": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "dataset": str(DATASET.resolve()),
        "dataset_sha256": _sha256(DATASET),
        "schedule_seed": SCHEDULE_SEED,
        "source_partition": "train",
        "allowed_gaze_trials": sorted(TRAINING_GAZE_TRIALS),
        "reserved_validation_gaze_trials": sorted(VALIDATION_GAZE_TRIALS),
        "reserved_test_gaze_trials": sorted(TEST_GAZE_TRIALS),
        "reused_nine_case_smoke_episode_count": int(
            np.sum(payload["reused_from_nine_case_smoke"])
        ),
        "residual_grid": residual_grid.tolist(),
        "episodes": summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "formal_collection_complete": bool(all(gates.values())),
        "interpretation_boundary": (
            "This artifact is complete-session training replay under the current "
            "contract. It records outcomes for balanced scheduled actions; no "
            "within-episode action is an optimal-action label. Validation and test "
            "sources must be collected separately and remain source-disjoint."
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONFIG,
                Path(__file__),
                Path(smoke.__file__),
                SMOKE_DATASET,
                SMOKE_REPORT,
                ROOT / "scripts" / "train_action_conditioned_small_recurrent_sac_v10.py",
                ROOT / "scripts" / "collect_training_reference_cost_to_go_v10.py",
                ROOT / "src" / "v10_bridge" / "action_contract.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "assets" / "gaze_error_sequences_25hz.npz",
            )
        },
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
                "runtime_seconds": report["runtime_seconds"],
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name for name, value in report["gates"].items() if not value
                ],
                "episode_count": len(report["episodes"]),
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
