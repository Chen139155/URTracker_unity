"""Audit complete 0.5 s closed-loop sessions without learner updates."""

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

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.behavior import BehaviorProfile
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import (
    DECISION_INTERVAL_SECONDS,
    decision_repeat_steps,
    decisions_per_episode,
    make_complete_session_env,
)
from v10_policy.controllers import FixedController, RuleAANController
from v10_policy.replay_testbench import ReplayScenario


EXPECTED_SCHEDULED_PATHS = {
    BehaviorProfile.STABLE_HIGH.value: ("high",),
    BehaviorProfile.STABLE_LOW.value: ("low",),
    BehaviorProfile.LAPSE_RECOVERY.value: ("high", "low", "high"),
    BehaviorProfile.LAPSE_PERSISTENT.value: ("high", "low"),
    BehaviorProfile.RECURRENT.value: ("high", "low", "high", "low", "high"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit_scenarios() -> tuple[ReplayScenario, ...]:
    scenarios: list[ReplayScenario] = []
    scenario_id = 0
    for ability_index, ability in enumerate((0.2, 0.5, 0.8)):
        for profile_index, profile in enumerate(BehaviorProfile):
            scenarios.append(
                ReplayScenario(
                    scenario_id=scenario_id,
                    group_id=ability_index,
                    seed=2026080400 + scenario_id,
                    ability=ability,
                    behavior_profile=profile.value,
                    low_recruitment_fraction=0.5,
                    initial_phase_rad=float((profile_index % 4) * np.pi / 2.0),
                    trajectory_period_seconds=(8.0, 11.0)[profile_index % 2],
                )
            )
            scenario_id += 1
    return tuple(scenarios)


def _compress(states: list[str]) -> tuple[str, ...]:
    compressed = [states[0]]
    compressed.extend(
        state
        for previous, state in zip(states, states[1:])
        if state != previous
    )
    return tuple(compressed)


def _controller(name: str, contract: ActionContract):
    if name == "fixed":
        return FixedController(contract.dimension)
    if name == "rule_aan":
        return RuleAANController(contract)
    raise ValueError(f"unknown audit controller: {name}")


def _run_episode(
    config: V10EnvConfig,
    scenario: ReplayScenario,
    *,
    controller_name: str,
    scheduler_seed: int,
) -> dict[str, Any]:
    contract = ActionContract(config.action_profile)
    controller = _controller(controller_name, contract)
    environment = make_complete_session_env(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=(scenario,),
        allowed_gaze_trials=set(range(48)),
    )
    controller.reset()
    observation, info = environment.reset(seed=scheduler_seed)
    participation_states = [str(info["participation_state"])]
    gaze_grades = [str(info.get("gaze_attention_state", "normal"))]
    rewards: list[float] = []
    errors: list[float] = []
    robot_forces: list[float] = []
    actions: list[float] = []
    decision_indices: list[int] = []
    physical_steps = 0
    numerical_termination = False
    robot_force_limit_count = 0
    try:
        while True:
            action = np.asarray(
                controller.predict(observation, info), dtype=np.float32
            )
            next_observation, reward, terminated, truncated, next_info = (
                environment.step(action)
            )
            decision_index = len(decision_indices)
            decision_indices.append(decision_index)
            physical_steps += int(next_info["macro_executed_outer_steps"])
            rewards.append(float(reward))
            errors.append(float(next_info["raw_observation"]["e_current_m"]))
            robot_forces.append(
                float(np.linalg.norm(next_info["robot_command_force_n"]))
            )
            actions.append(float(next_info["normalized_policy_action"][0]))
            participation_states.append(str(next_info["participation_state"]))
            gaze_grades.append(str(next_info["gaze_attention_state"]))
            robot_force_limit_count += int(next_info["robot_force_limited"])
            numerical_termination = numerical_termination or bool(terminated)
            if not (
                np.all(np.isfinite(observation))
                and np.all(np.isfinite(action))
                and np.isfinite(reward)
                and np.all(np.isfinite(next_observation))
            ):
                raise RuntimeError("non-finite complete-session transition")
            observation = next_observation
            info = next_info
            if terminated or truncated:
                break
    finally:
        environment.close()

    path = _compress(participation_states)
    expected_path = EXPECTED_SCHEDULED_PATHS.get(scenario.behavior_profile)
    return {
        "controller": controller_name,
        "scenario_id": scenario.scenario_id,
        "ability": scenario.ability,
        "behavior_profile": scenario.behavior_profile,
        "low_recruitment_fraction": scenario.low_recruitment_fraction,
        "trajectory_phase_rad": scenario.initial_phase_rad,
        "trajectory_period_seconds": scenario.trajectory_period_seconds,
        "decision_count": len(decision_indices),
        "physical_step_count": physical_steps,
        "decision_indices_contiguous": decision_indices == list(range(len(decision_indices))),
        "participation_path": list(path),
        "scheduled_path_matches": expected_path is None or path == expected_path,
        "gaze_grades_seen": sorted(set(gaze_grades)),
        "mean_block_reward": float(np.mean(rewards)),
        "mean_tracking_error_m": float(np.mean(errors)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "action_boundary_fraction": float(
            np.mean(np.abs(np.asarray(actions)) >= 0.99)
        ),
        "action_minimum": float(np.min(actions)),
        "action_maximum": float(np.max(actions)),
        "robot_force_limit_count": robot_force_limit_count,
        "numerical_termination": numerical_termination,
        "ended_by_time_limit": bool(truncated and not terminated),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_COMPLETE_CLOSED_LOOP_SESSION_AUDIT.json",
    )
    parser.add_argument("--seed", type=int, default=2026080403)
    args = parser.parse_args()

    config = V10EnvConfig.from_yaml(args.config)
    scenarios = _audit_scenarios()
    rows = [
        _run_episode(
            config,
            scenario,
            controller_name=controller_name,
            scheduler_seed=args.seed + scenario.scenario_id,
        )
        for controller_name in ("fixed", "rule_aan")
        for scenario in scenarios
    ]
    expected_decisions = decisions_per_episode(config)
    expected_physical_steps = config.max_steps
    gates = {
        "both_controllers_complete_every_scenario": len(rows) == 2 * len(scenarios),
        "all_six_behavior_profiles_covered": {
            row["behavior_profile"] for row in rows
        } == {profile.value for profile in BehaviorProfile},
        "all_three_ability_anchors_covered": {
            row["ability"] for row in rows
        } == {0.2, 0.5, 0.8},
        "exact_learner_decision_count": all(
            row["decision_count"] == expected_decisions for row in rows
        ),
        "exact_physical_step_count": all(
            row["physical_step_count"] == expected_physical_steps for row in rows
        ),
        "decision_indices_contiguous": all(
            row["decision_indices_contiguous"] for row in rows
        ),
        "declared_scheduled_paths_match": all(
            row["scheduled_path_matches"] for row in rows
        ),
        "all_episodes_end_by_time_limit": all(
            row["ended_by_time_limit"] for row in rows
        ),
        "no_numerical_termination": not any(
            row["numerical_termination"] for row in rows
        ),
    }
    source_paths = (
        args.config.resolve(),
        Path(__file__).resolve(),
        ROOT / "src" / "v10_policy" / "complete_session.py",
        ROOT / "src" / "v10_policy" / "behavior_training_env.py",
        ROOT / "src" / "v10_env" / "behavior.py",
        ROOT / "src" / "v10_env" / "macro_action.py",
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "complete 25 second closed-loop session audit",
        "learner_training_steps": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "sac_updates": 0,
        "episode_seconds": config.episode_seconds,
        "decision_interval_seconds": DECISION_INTERVAL_SECONDS,
        "physical_outer_steps_per_decision": decision_repeat_steps(config),
        "learner_decisions_per_episode": expected_decisions,
        "scenario_count": len(scenarios),
        "controller_names": ["fixed", "rule_aan"],
        "gaze_generator_mode": config.gaze.mode,
        "gaze_sequence_stitching": False,
        "rows": rows,
        "descriptive_summary": {
            controller_name: {
                "mean_tracking_error_m": float(np.mean([
                    row["mean_tracking_error_m"]
                    for row in rows
                    if row["controller"] == controller_name
                ])),
                "mean_robot_force_n": float(np.mean([
                    row["mean_robot_force_n"]
                    for row in rows
                    if row["controller"] == controller_name
                ])),
                "mean_action_boundary_fraction": float(np.mean([
                    row["action_boundary_fraction"]
                    for row in rows
                    if row["controller"] == controller_name
                ])),
                "robot_force_limit_count": int(sum(
                    row["robot_force_limit_count"]
                    for row in rows
                    if row["controller"] == controller_name
                )),
            }
            for controller_name in ("fixed", "rule_aan")
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "source_hashes": {
            str(path.resolve()): _sha256(path.resolve()) for path in source_paths
        },
    }
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "all_gates_passed": report["all_gates_passed"],
        "gates": gates,
        "descriptive_summary": report["descriptive_summary"],
    }, indent=2))
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
