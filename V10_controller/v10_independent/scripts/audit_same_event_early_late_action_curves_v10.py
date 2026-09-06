"""Compare one event's early and persistent action-response curves."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.behavior import BehaviorProfile  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402


ACTION_GRID = (-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.00)
DECISION_SECONDS = 0.5
FOLLOWUP_SECONDS = 4.0
PERSISTENCE_SECONDS = 4.0
SCENARIO_SEED = 2026080561


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _action(env: V10AssistEnv, residual: float) -> np.ndarray:
    return env.action_contract.residual_to_normalized([residual]).astype(np.float32)


def _options(
    *,
    ability: float = 0.8,
    initial_phase_rad: float = 0.0,
) -> dict[str, Any]:
    return {
        "ability": ability,
        "behavior_profile": BehaviorProfile.SUSTAINED_LAPSE.value,
        "low_participation_recruitment_fraction": 0.50,
        "initial_phase_rad": initial_phase_rad,
        "trajectory_period_seconds": 8.0,
        "initial_joint_offset_rad": np.asarray([0.01, -0.01]),
        "allowed_gaze_source_indices": set(range(48)),
    }


def _checkpoint_reached(name: str, info: dict[str, Any]) -> bool:
    if name == "event_onset":
        return bool(info["gaze_deviation_event_onset"])
    if name == "persistent_4s":
        return bool(
            info["gaze_attention_state"] != "normal"
            and float(info["gaze_event_elapsed_seconds"])
            >= PERSISTENCE_SECONDS
        )
    raise ValueError(f"unknown checkpoint: {name}")


def _run_branch(
    config: V10EnvConfig,
    *,
    checkpoint_name: str,
    residual: float,
    ability: float = 0.8,
    initial_phase_rad: float = 0.0,
    scenario_seed: int = SCENARIO_SEED,
) -> dict[str, Any]:
    env = V10AssistEnv(config, seed=scenario_seed)
    observation, info = env.reset(
        seed=scenario_seed,
        options=_options(
            ability=ability,
            initial_phase_rad=initial_phase_rad,
        ),
    )
    baseline = _action(env, 0.0)
    candidate = _action(env, residual)
    try:
        while True:
            observation, _, terminated, truncated, info = env.step(baseline)
            if terminated or truncated:
                raise RuntimeError(
                    f"episode ended before checkpoint {checkpoint_name}"
                )
            if _checkpoint_reached(checkpoint_name, info):
                break

        checkpoint = {
            "time_seconds": float(info["time_seconds"]),
            "observation": np.asarray(observation, dtype=np.float64).tolist(),
            "endpoint_position_m": np.asarray(
                info["endpoint_position_m"], dtype=np.float64
            ).tolist(),
            "target_position_m": np.asarray(
                info["target_position_m"], dtype=np.float64
            ).tolist(),
            "gaze_state": str(info["gaze_attention_state"]),
            "gaze_event_elapsed_seconds": float(
                info["gaze_event_elapsed_seconds"]
            ),
            "gaze_source_sequence_index": int(env.gaze.source_sequence_index),
            "gaze_source_start_index": int(env.gaze.source_start_index),
            "participation_state": str(info["participation_state"]),
            "recruitment_fraction": float(info["patient_recruitment_fraction"]),
        }

        decision_steps = int(round(DECISION_SECONDS / config.outer_dt))
        followup_steps = int(round(FOLLOWUP_SECONDS / config.outer_dt))
        discounted_total = 0.0
        discounted_tracking = 0.0
        discounted_robot = 0.0
        discounted_smoothness = 0.0
        errors: list[float] = []
        robot_forces: list[float] = []
        patient_forces: list[float] = []
        robot_force_limit_count = 0
        numerical_failure = False
        for step_index in range(decision_steps + followup_steps):
            chosen = candidate if step_index < decision_steps else baseline
            observation, reward, terminated, truncated, info = env.step(chosen)
            discount = config.reward_discount_gamma**step_index
            discounted_total += discount * float(reward)
            discounted_tracking += discount * float(info["r_tracking"])
            discounted_robot += discount * float(info["r_robot_contribution"])
            discounted_smoothness += discount * float(info["r_action_smoothness"])
            errors.append(float(np.linalg.norm(
                info["target_position_m"] - info["endpoint_position_m"]
            )))
            robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
            patient_forces.append(float(np.linalg.norm(
                info["patient_active_endpoint_force_n"]
            )))
            robot_force_limit_count += int(bool(info["robot_force_limited"]))
            numerical_failure |= bool(terminated)
            if terminated or truncated:
                break

        return {
            "checkpoint": checkpoint,
            "residual": residual,
            "discounted_action_plus_followup_return": discounted_total,
            "discounted_tracking_return": discounted_tracking,
            "discounted_robot_contribution_return": discounted_robot,
            "discounted_action_smoothness_return": discounted_smoothness,
            "mean_tracking_error_m": float(np.mean(errors)),
            "final_tracking_error_m": float(errors[-1]),
            "mean_robot_force_n": float(np.mean(robot_forces)),
            "mean_patient_active_force_n": float(np.mean(patient_forces)),
            "executed_steps": len(errors),
            "numerical_failure": numerical_failure,
            "robot_force_limit_count": robot_force_limit_count,
        }
    finally:
        env.close()


def _audit_checkpoint(
    config: V10EnvConfig,
    checkpoint_name: str,
    *,
    ability: float = 0.8,
    initial_phase_rad: float = 0.0,
    scenario_seed: int = SCENARIO_SEED,
) -> dict[str, Any]:
    branches = [
        _run_branch(
            config,
            checkpoint_name=checkpoint_name,
            residual=residual,
            ability=ability,
            initial_phase_rad=initial_phase_rad,
            scenario_seed=scenario_seed,
        )
        for residual in ACTION_GRID
    ]
    returns = np.asarray(
        [branch["discounted_action_plus_followup_return"] for branch in branches],
        dtype=np.float64,
    )
    best_index = int(np.argmax(returns))
    baseline_return = float(returns[ACTION_GRID.index(0.0)])
    prefix = branches[0]["checkpoint"]
    prefix_match = all(
        branch["checkpoint"] == prefix for branch in branches[1:]
    )
    return {
        "checkpoint_name": checkpoint_name,
        "best_residual": ACTION_GRID[best_index],
        "best_return": float(returns[best_index]),
        "best_gain_over_baseline": float(returns[best_index] - baseline_return),
        "return_range": float(np.ptp(returns)),
        "shared_prefix": prefix,
        "branches": branches,
        "gates": {
            "all_seven_actions_present": len(branches) == len(ACTION_GRID),
            "all_action_prefixes_identical": prefix_match,
            "complete_action_plus_four_second_followup": all(
                branch["executed_steps"]
                == int(
                    round(
                        (DECISION_SECONDS + FOLLOWUP_SECONDS) / config.outer_dt
                    )
                )
                for branch in branches
            ),
            "finite_action_curve": bool(np.all(np.isfinite(returns))),
            "no_numerical_failure": not any(
                branch["numerical_failure"] for branch in branches
            ),
            "no_robot_force_limit": not any(
                branch["robot_force_limit_count"] for branch in branches
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "reports" / "E0_SAME_EVENT_EARLY_LATE_ACTION_CURVES.json"
        ),
    )
    args = parser.parse_args()
    config = V10EnvConfig.from_yaml(args.config)
    early = _audit_checkpoint(config, "event_onset")
    persistent = _audit_checkpoint(config, "persistent_4s")
    gates = {
        **{f"early.{key}": value for key, value in early["gates"].items()},
        **{
            f"persistent.{key}": value
            for key, value in persistent["gates"].items()
        },
        "persistent_best_action_above_early_best_action": (
            persistent["best_residual"] > early["best_residual"]
        ),
        "persistent_checkpoint_has_more_participation_loss": (
            persistent["shared_prefix"]["recruitment_fraction"]
            < early["shared_prefix"]["recruitment_fraction"]
        ),
    }
    source_paths = (
        args.config,
        ROOT / "src" / "v10_env" / "behavior.py",
        ROOT / "src" / "v10_env" / "gaze_generator.py",
        ROOT / "src" / "v10_env" / "patient.py",
        ROOT / "src" / "v10_env" / "env.py",
        ROOT / "src" / "v10_env" / "reward.py",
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
        "scope": "same-event early-versus-persistent action curves, no learning",
        "learner_training_steps": 0,
        "optimizer_steps": 0,
        "scenario_seed": SCENARIO_SEED,
        "candidate_action_seconds": DECISION_SECONDS,
        "common_followup_seconds": FOLLOWUP_SECONDS,
        "early": early,
        "persistent": persistent,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "all_gates_passed": report["all_gates_passed"],
        "early_best_residual": early["best_residual"],
        "persistent_best_residual": persistent["best_residual"],
        "early_return_range": early["return_range"],
        "persistent_return_range": persistent["return_range"],
        "gates": gates,
    }, indent=2, ensure_ascii=True))
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
