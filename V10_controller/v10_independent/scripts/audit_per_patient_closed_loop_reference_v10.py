"""Build patient-specific complete-session action references after one probe."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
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

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONTRACT = ROOT / "docs" / "V10_PER_PATIENT_CLOSED_LOOP_REFERENCE_CONTRACT.md"
REPORT = (
    ROOT
    / "reports"
    / "E1_PER_PATIENT_CLOSED_LOOP_REFERENCE_CORRECTED_PROVENANCE.json"
)
ROOT_SEED = 20261007
PHASE_RAD = float(np.pi / 2.0)
PERIOD_SECONDS = 8.0
INITIAL_JOINT_OFFSET = (0.01, -0.01)
LOW_RECRUITMENT = 0.50
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = tuple(PatientResponseBranch)
ACTION_GRID = (-0.80, -0.60, -0.40, -0.20, 0.00, 0.50, 1.00)
PREFIX_RESIDUALS = (1.00,) + (-0.80,) * 8
NUMERICAL_TOLERANCE = 1e-9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class EpisodeAccumulator:
    episode_return: float = 0.0
    physical_steps: int = 0
    decision_count: int = 0
    robot_force_limit_count: int = 0
    tracking_error_sum_m: float = 0.0
    tracking_within_20mm_count: int = 0
    robot_force_sum_n: float = 0.0
    patient_force_sum_n: float = 0.0
    gaze_abnormal_count: int = 0
    response_triggered: bool = False
    event_time_seconds: float | None = None
    all_finite: bool = True

    def summary(self) -> dict[str, Any]:
        denominator = max(self.physical_steps, 1)
        return {
            "episode_return": float(self.episode_return),
            "decision_count": int(self.decision_count),
            "physical_step_count": int(self.physical_steps),
            "robot_force_limit_count": int(self.robot_force_limit_count),
            "mean_tracking_error_m": float(
                self.tracking_error_sum_m / denominator
            ),
            "tracking_within_20mm_fraction": float(
                self.tracking_within_20mm_count / denominator
            ),
            "mean_robot_force_n": float(self.robot_force_sum_n / denominator),
            "mean_patient_active_force_n": float(
                self.patient_force_sum_n / denominator
            ),
            "gaze_abnormal_fraction": float(
                self.gaze_abnormal_count / denominator
            ),
            "response_triggered": bool(self.response_triggered),
            "event_time_seconds": self.event_time_seconds,
            "all_finite": bool(self.all_finite),
        }


def _normalized_action(env: ActionConditionedPatientEnv, residual: float) -> np.ndarray:
    return env.action_contract.residual_to_normalized(
        np.asarray([residual], dtype=np.float64)
    ).astype(np.float32)


def _macro_step(
    env: ActionConditionedPatientEnv,
    action: np.ndarray,
    accumulator: EpisodeAccumulator,
    *,
    repeat_steps: int,
    micro_gamma: float,
) -> tuple[np.ndarray, dict[str, Any], bool, bool]:
    macro_return = 0.0
    discount = 1.0
    observation: np.ndarray | None = None
    info: dict[str, Any] = {}
    terminated = False
    truncated = False
    for _ in range(repeat_steps):
        observation, reward, terminated, truncated, info = env.step(action)
        macro_return += discount * float(reward)
        discount *= micro_gamma
        target = np.asarray(info["target_position_m"], dtype=np.float64)
        endpoint = np.asarray(info["endpoint_position_m"], dtype=np.float64)
        tracking_error = float(np.linalg.norm(target - endpoint))
        robot_force = float(
            np.linalg.norm(np.asarray(info["robot_command_force_n"], dtype=np.float64))
        )
        patient_force = float(
            np.linalg.norm(
                np.asarray(
                    info["patient_active_endpoint_force_n"], dtype=np.float64
                )
            )
        )
        values = np.asarray(
            [reward, tracking_error, robot_force, patient_force, *observation],
            dtype=np.float64,
        )
        accumulator.physical_steps += 1
        accumulator.robot_force_limit_count += int(
            bool(info["robot_force_limited"])
        )
        accumulator.tracking_error_sum_m += tracking_error
        accumulator.tracking_within_20mm_count += int(tracking_error <= 0.02)
        accumulator.robot_force_sum_n += robot_force
        accumulator.patient_force_sum_n += patient_force
        accumulator.gaze_abnormal_count += int(
            info["gaze_attention_state"] != "normal"
        )
        accumulator.response_triggered |= bool(
            info["candidate_response_triggered"]
        )
        if (
            accumulator.event_time_seconds is None
            and info["gaze_deviation_event_onset"]
        ):
            accumulator.event_time_seconds = float(info["time_seconds"])
        accumulator.all_finite &= bool(np.all(np.isfinite(values)))
        if terminated or truncated:
            break
    accumulator.episode_return += macro_return
    accumulator.decision_count += 1
    if observation is None:
        raise RuntimeError("macro step executed no physical steps")
    return observation, info, terminated, truncated


def _patient_key(ability: float, branch: PatientResponseBranch) -> str:
    return f"ability_{ability:.2f}__{branch.value}"


def _collect_patient(
    config: V10EnvConfig,
    *,
    ability: float,
    branch: PatientResponseBranch,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    env = ActionConditionedPatientEnv(
        config,
        response_branch=branch,
        ability=ability,
        low_participation_recruitment_fraction=LOW_RECRUITMENT,
        seed=ROOT_SEED,
    )
    repeat_steps = decision_repeat_steps(config)
    total_decisions = decisions_per_episode(config)
    observation, reset_info = env.reset(
        seed=ROOT_SEED,
        options={
            "trajectory_period_seconds": PERIOD_SECONDS,
            "initial_phase_rad": PHASE_RAD,
            "initial_joint_offset_rad": list(INITIAL_JOINT_OFFSET),
        },
    )
    prefix = EpisodeAccumulator()
    prefix_observations = [np.asarray(observation, dtype=np.float32).copy()]
    prefix_actions = []
    info = reset_info
    terminated = False
    truncated = False
    try:
        for residual in PREFIX_RESIDUALS:
            action = _normalized_action(env, residual)
            observation, info, terminated, truncated = _macro_step(
                env,
                action,
                prefix,
                repeat_steps=repeat_steps,
                micro_gamma=config.reward_discount_gamma,
            )
            prefix_actions.append(action.copy())
            prefix_observations.append(
                np.asarray(observation, dtype=np.float32).copy()
            )
            if terminated or truncated:
                raise RuntimeError("patient prefix ended before the checkpoint")

        checkpoint_observation = np.asarray(observation, dtype=np.float32).copy()
        checkpoint_info = dict(info)
        remaining_decisions = total_decisions - len(PREFIX_RESIDUALS)
        outcomes = []
        for residual in ACTION_GRID:
            branch_env = copy.deepcopy(env)
            accumulator = copy.deepcopy(prefix)
            branch_info = checkpoint_info
            branch_terminated = False
            branch_truncated = False
            try:
                action = _normalized_action(branch_env, residual)
                for _ in range(remaining_decisions):
                    _, branch_info, branch_terminated, branch_truncated = _macro_step(
                        branch_env,
                        action,
                        accumulator,
                        repeat_steps=repeat_steps,
                        micro_gamma=config.reward_discount_gamma,
                    )
                    if branch_terminated or branch_truncated:
                        break
            finally:
                branch_env.close()
            summary = accumulator.summary()
            summary.update(
                {
                    "residual_action": float(residual),
                    "terminated": bool(branch_terminated),
                    "truncated": bool(branch_truncated),
                    "final_response_time_seconds": branch_info.get(
                        "candidate_response_time_seconds"
                    ),
                }
            )
            outcomes.append(summary)
    finally:
        env.close()

    returns = np.asarray(
        [item["episode_return"] for item in outcomes], dtype=np.float64
    )
    reference_index = int(np.argmax(returns))
    reference_return = float(returns[reference_index])
    gaps = reference_return - returns
    for index, item in enumerate(outcomes):
        item["gap_to_patient_reference"] = float(gaps[index])
    row = {
        "patient_key": _patient_key(ability, branch),
        "ability": float(ability),
        "response_branch": branch.value,
        "root_seed": ROOT_SEED,
        "gaze_source_sequence_index": int(
            reset_info["candidate_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["candidate_source_start_index"]
        ),
        "event_time_seconds": prefix.event_time_seconds,
        "checkpoint_time_seconds": float(checkpoint_info["time_seconds"]),
        "checkpoint_response_triggered": bool(
            checkpoint_info["candidate_response_triggered"]
        ),
        "checkpoint_response_time_seconds": checkpoint_info[
            "candidate_response_time_seconds"
        ],
        "checkpoint_gaze_state": str(checkpoint_info["gaze_attention_state"]),
        "checkpoint_observation": checkpoint_observation.tolist(),
        "prefix": prefix.summary(),
        "patient_reference_action": float(ACTION_GRID[reference_index]),
        "patient_reference_return": reference_return,
        "return_spread": float(np.ptp(returns)),
        "outcomes": outcomes,
    }
    arrays = {
        "prefix_observations": np.stack(prefix_observations),
        "prefix_actions": np.stack(prefix_actions),
    }
    return row, arrays


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"report already exists: {REPORT}")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    rows = []
    histories: dict[str, dict[str, np.ndarray]] = {}
    for branch in BRANCHES:
        for ability in ABILITIES:
            row, arrays = _collect_patient(
                config,
                ability=ability,
                branch=branch,
            )
            rows.append(row)
            histories[row["patient_key"]] = arrays

    paired_rows = []
    for ability in ABILITIES:
        responsive = next(
            row
            for row in rows
            if row["ability"] == ability
            and row["response_branch"]
            == PatientResponseBranch.CHALLENGE_RESPONSIVE.value
        )
        persistent = next(
            row
            for row in rows
            if row["ability"] == ability
            and row["response_branch"]
            == PatientResponseBranch.PERSISTENT_LOW.value
        )
        left = histories[responsive["patient_key"]]["prefix_observations"]
        right = histories[persistent["patient_key"]]["prefix_observations"]
        response_time = responsive["checkpoint_response_time_seconds"]
        if response_time is None:
            common_prefix_max_difference = None
        else:
            times = np.arange(left.shape[0], dtype=np.float64) * 0.5
            mask = times <= float(response_time) + 1e-12
            common_prefix_max_difference = float(
                np.max(np.abs(left[mask] - right[mask]))
            )
        paired_rows.append(
            {
                "ability": float(ability),
                "source_equal": (
                    responsive["gaze_source_sequence_index"]
                    == persistent["gaze_source_sequence_index"]
                    and responsive["gaze_source_start_index"]
                    == persistent["gaze_source_start_index"]
                ),
                "event_time_equal": (
                    responsive["event_time_seconds"]
                    == persistent["event_time_seconds"]
                ),
                "common_observable_prefix_max_difference": (
                    common_prefix_max_difference
                ),
                "checkpoint_observation_l2_difference": float(
                    np.linalg.norm(
                        np.asarray(responsive["checkpoint_observation"])
                        - np.asarray(persistent["checkpoint_observation"])
                    )
                ),
            }
        )

    action_summary = []
    for action_index, residual in enumerate(ACTION_GRID):
        action_returns = np.asarray(
            [row["outcomes"][action_index]["episode_return"] for row in rows],
            dtype=np.float64,
        )
        action_gaps = np.asarray(
            [
                row["outcomes"][action_index]["gap_to_patient_reference"]
                for row in rows
            ],
            dtype=np.float64,
        )
        action_summary.append(
            {
                "residual_action": float(residual),
                "equal_weight_mean_return": float(np.mean(action_returns)),
                "equal_weight_mean_gap": float(np.mean(action_gaps)),
                "worst_patient_gap": float(np.max(action_gaps)),
            }
        )
    shared_index = int(
        np.argmax([item["equal_weight_mean_return"] for item in action_summary])
    )
    shared = action_summary[shared_index]
    reference_mean = float(
        np.mean([row["patient_reference_return"] for row in rows])
    )
    reference_counts = {
        f"{residual:+.2f}": int(
            sum(
                np.isclose(row["patient_reference_action"], residual)
                for row in rows
            )
        )
        for residual in ACTION_GRID
    }
    outcomes = [outcome for row in rows for outcome in row["outcomes"]]
    stable_rows = [
        row
        for row in rows
        if row["response_branch"] == PatientResponseBranch.STABLE.value
    ]
    responsive_rows = [
        row
        for row in rows
        if row["response_branch"]
        == PatientResponseBranch.CHALLENGE_RESPONSIVE.value
    ]
    persistent_rows = [
        row
        for row in rows
        if row["response_branch"] == PatientResponseBranch.PERSISTENT_LOW.value
    ]
    all_gaps = np.asarray(
        [item["gap_to_patient_reference"] for item in outcomes],
        dtype=np.float64,
    )
    gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "nine_patients_and_sixty_three_continuations": (
            len(rows) == 9 and len(outcomes) == 63
        ),
        "all_continuations_complete_and_finite": all(
            item["decision_count"] == decisions_per_episode(config)
            and item["physical_step_count"] == config.max_steps
            and not item["terminated"]
            and item["truncated"]
            and item["all_finite"]
            for item in outcomes
        ),
        "zero_robot_force_limits": all(
            item["robot_force_limit_count"] == 0 for item in outcomes
        ),
        "paired_gaze_and_event_provenance": all(
            item["source_equal"] and item["event_time_equal"]
            for item in paired_rows
        ),
        "exact_common_observable_prefix_before_response": all(
            item["common_observable_prefix_max_difference"] == 0.0
            for item in paired_rows
        ),
        "responsive_recovers_before_checkpoint": all(
            row["checkpoint_response_triggered"] for row in responsive_rows
        ),
        "persistent_and_stable_do_not_recover": all(
            not row["checkpoint_response_triggered"]
            for row in (*persistent_rows, *stable_rows)
        ),
        "post_probe_response_is_observable": all(
            item["checkpoint_observation_l2_difference"] > 0.0
            for item in paired_rows
        ),
        "every_patient_has_action_consequence": all(
            row["return_spread"] > NUMERICAL_TOLERANCE for row in rows
        ),
        "all_patient_specific_gaps_nonnegative": bool(
            np.all(all_gaps >= -NUMERICAL_TOLERANCE)
        ),
        "patient_references_are_not_universal": (
            sum(count > 0 for count in reference_counts.values()) >= 2
        ),
    }
    source_paths = (
        config_path,
        CONTRACT,
        ROOT / "assets" / "gaze_error_sequences_25hz.npz",
        ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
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
        "scope": "patient-specific closed-loop fixed-continuation reference",
        "contract": str(CONTRACT.resolve()),
        "network_updates": 0,
        "retained_model": False,
        "retained_replay": False,
        "scenario": {
            "root_seed": ROOT_SEED,
            "phase_rad": PHASE_RAD,
            "period_seconds": PERIOD_SECONDS,
            "initial_joint_offset_rad": list(INITIAL_JOINT_OFFSET),
            "allowed_gaze_trials": "all_64_measured_trials",
            "episode_seconds": config.episode_seconds,
            "probe_prefix_residuals": list(PREFIX_RESIDUALS),
            "checkpoint_seconds": len(PREFIX_RESIDUALS) * 0.5,
            "action_grid": list(ACTION_GRID),
        },
        "patients": rows,
        "paired_response_checks": paired_rows,
        "per_action_equal_weight_summary": action_summary,
        "patient_reference_action_counts": reference_counts,
        "patient_reference_equal_weight_mean_return": reference_mean,
        "secondary_shared_fixed_baseline": {
            **shared,
            "mean_gap_to_patient_references": float(
                reference_mean - shared["equal_weight_mean_return"]
            ),
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "training_authorized_by_this_report": False,
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_gates_passed": report["all_gates_passed"],
                "patient_reference_action_counts": reference_counts,
                "patient_reference_mean_return": reference_mean,
                "secondary_shared_fixed_baseline": report[
                    "secondary_shared_fixed_baseline"
                ],
                "gates": gates,
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    args = parser.parse_args()
    report = run(args.config.resolve())
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
