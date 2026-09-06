"""Paired complete-session action-signal audit for the candidate patient."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import PatientResponseBranch
from v10_candidates.action_conditioned_training import (
    ActionConditionedPatientScenarioEnv,
    ActionConditionedScenario,
    action_conditioned_training_scenarios,
)
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import decision_repeat_steps, decisions_per_episode
from v10_policy.controllers import ConstantResidualController, RuleAANController


AUDIT_SEED = 2026080619
TRAINING_GAZE_TRIALS = set(range(48))
FIXED_RESIDUALS = {
    "fixed_low": -0.80,
    "fixed_zero": 0.00,
    "fixed_high": 1.00,
}
CONTROLLER_NAMES = (*FIXED_RESIDUALS, "block_random", "rule_aan")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scenarios() -> tuple[ActionConditionedScenario, ...]:
    return action_conditioned_training_scenarios(
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
    )


class PairedBlockRandomController:
    name = "block_random"

    def __init__(self, *, group_id: int, decision_count: int) -> None:
        rng = np.random.default_rng(
            np.random.SeedSequence([AUDIT_SEED, int(group_id)])
        )
        block_count = int(np.ceil(decision_count / 4))
        self.actions = np.repeat(
            rng.uniform(-1.0, 1.0, size=block_count), 4
        )[:decision_count].astype(np.float32)
        self.index = 0

    def reset(self) -> None:
        self.index = 0

    def predict(self, observation, info) -> np.ndarray:
        del observation, info
        action = np.asarray([self.actions[self.index]], dtype=np.float32)
        self.index += 1
        return action


def _controller(name: str, env, reset_info: dict[str, Any], decisions: int):
    if name in FIXED_RESIDUALS:
        return ConstantResidualController(
            env.unwrapped.action_contract,
            np.asarray([FIXED_RESIDUALS[name]], dtype=np.float64),
            name=name,
        )
    if name == "block_random":
        return PairedBlockRandomController(
            group_id=int(reset_info["training_scenario_group_id"]),
            decision_count=decisions,
        )
    if name == "rule_aan":
        return RuleAANController(env.unwrapped.action_contract)
    raise ValueError(f"unknown controller: {name}")


def _evaluate_controller(
    config: V10EnvConfig,
    scenarios: tuple[ActionConditionedScenario, ...],
    controller_name: str,
) -> list[dict[str, Any]]:
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=AUDIT_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=TRAINING_GAZE_TRIALS,
    )
    repeat_steps = decision_repeat_steps(config)
    decisions = decisions_per_episode(config)
    rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=AUDIT_SEED if episode_index == 0 else None
            )
            controller = _controller(
                controller_name, env, reset_info, decisions
            )
            controller.reset()
            info = reset_info
            episode_return = 0.0
            tracking_errors = []
            robot_forces = []
            patient_forces = []
            commanded_actions = []
            executed_residuals = []
            gaze_abnormal = []
            participation_low = []
            response_triggered = False
            robot_force_limit_count = 0
            terminated = False
            truncated = False
            physical_steps = 0
            for _ in range(decisions):
                action = np.asarray(
                    controller.predict(observation, info), dtype=np.float32
                )
                commanded_actions.append(float(action[0]))
                macro_reward = 0.0
                discount = 1.0
                for _ in range(repeat_steps):
                    observation, reward, terminated, truncated, info = env.step(
                        action
                    )
                    macro_reward += discount * float(reward)
                    discount *= config.reward_discount_gamma
                    tracking_errors.append(
                        float(info["raw_observation"]["e_current_m"])
                    )
                    robot_forces.append(
                        float(np.linalg.norm(info["robot_command_force_n"]))
                    )
                    patient_forces.append(
                        float(
                            np.linalg.norm(
                                info["patient_active_endpoint_force_n"]
                            )
                        )
                    )
                    executed_residuals.append(
                        float(np.asarray(info["policy_action"])[0])
                    )
                    gaze_abnormal.append(
                        info["gaze_attention_state"] != "normal"
                    )
                    participation_low.append(
                        info["participation_state"] == "low"
                    )
                    response_triggered |= bool(
                        info["candidate_response_triggered"]
                    )
                    robot_force_limit_count += int(
                        bool(info["robot_force_limited"])
                    )
                    physical_steps += 1
                    if terminated or truncated:
                        break
                episode_return += macro_reward
                if terminated or truncated:
                    break
            numeric = (
                tracking_errors,
                robot_forces,
                patient_forces,
                commanded_actions,
                executed_residuals,
                [episode_return],
            )
            rows.append(
                {
                    "controller": controller_name,
                    "scenario_id": int(reset_info["training_scenario_id"]),
                    "group_id": int(reset_info["training_scenario_group_id"]),
                    "episode_seed": int(reset_info["training_episode_seed"]),
                    "gaze_source": int(
                        reset_info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_start": int(
                        reset_info["training_gaze_source_start_index"]
                    ),
                    "branch": str(reset_info["training_response_branch"]),
                    "ability": float(reset_info["episode_initial_ability"]),
                    "phase_rad": float(reset_info["initial_phase_rad"]),
                    "period_seconds": float(
                        reset_info["trajectory_period_seconds"]
                    ),
                    "decision_count": len(commanded_actions),
                    "physical_step_count": physical_steps,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "finite": bool(
                        all(np.all(np.isfinite(values)) for values in numeric)
                    ),
                    "episode_return": float(episode_return),
                    "mean_tracking_error_m": float(np.mean(tracking_errors)),
                    "tracking_within_20mm_fraction": float(
                        np.mean(np.asarray(tracking_errors) <= 0.02)
                    ),
                    "mean_robot_force_n": float(np.mean(robot_forces)),
                    "mean_patient_active_force_n": float(
                        np.mean(patient_forces)
                    ),
                    "mean_commanded_action": float(
                        np.mean(commanded_actions)
                    ),
                    "commanded_action_min": float(np.min(commanded_actions)),
                    "commanded_action_max": float(np.max(commanded_actions)),
                    "commanded_unique_count": int(
                        len(np.unique(np.round(commanded_actions, 6)))
                    ),
                    "commanded_boundary_fraction": float(
                        np.mean(np.abs(commanded_actions) >= 0.99)
                    ),
                    "mean_executed_residual": float(
                        np.mean(executed_residuals)
                    ),
                    "gaze_abnormal_fraction": float(np.mean(gaze_abnormal)),
                    "participation_low_fraction": float(
                        np.mean(participation_low)
                    ),
                    "response_triggered": response_triggered,
                    "response_time_seconds": info[
                        "candidate_response_time_seconds"
                    ],
                    "robot_force_limit_count": robot_force_limit_count,
                }
            )
    finally:
        env.close()
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"episode_count": len(rows)}
    for field in (
        "episode_return",
        "mean_tracking_error_m",
        "tracking_within_20mm_fraction",
        "mean_robot_force_n",
        "mean_patient_active_force_n",
        "mean_commanded_action",
        "mean_executed_residual",
        "gaze_abnormal_fraction",
        "participation_low_fraction",
    ):
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        result[field] = float(np.mean(values))
    result["response_trigger_count"] = int(
        sum(bool(row["response_triggered"]) for row in rows)
    )
    result["robot_force_limit_count"] = int(
        sum(int(row["robot_force_limit_count"]) for row in rows)
    )
    return result


def audit(config_path: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    scenarios = _scenarios()
    rows = [
        row
        for controller_name in CONTROLLER_NAMES
        for row in _evaluate_controller(config, scenarios, controller_name)
    ]
    by_controller = {
        name: _aggregate([row for row in rows if row["controller"] == name])
        for name in CONTROLLER_NAMES
    }

    provenance_fields = (
        "group_id",
        "episode_seed",
        "gaze_source",
        "gaze_start",
        "branch",
        "ability",
        "phase_rad",
        "period_seconds",
    )
    by_scenario: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[int(row["scenario_id"])].append(row)
    exact_provenance = all(
        len(selected) == len(CONTROLLER_NAMES)
        and all(
            row[field] == selected[0][field]
            for row in selected[1:]
            for field in provenance_fields
        )
        for selected in by_scenario.values()
    )

    fixed_names = tuple(FIXED_RESIDUALS)
    fixed_analysis = []
    best_names = []
    individualized_returns = []
    for scenario_id, selected in sorted(by_scenario.items()):
        fixed = {row["controller"]: row for row in selected if row["controller"] in fixed_names}
        returns = np.asarray(
            [fixed[name]["episode_return"] for name in fixed_names],
            dtype=np.float64,
        )
        tracking = np.asarray(
            [fixed[name]["mean_tracking_error_m"] for name in fixed_names],
            dtype=np.float64,
        )
        forces = np.asarray(
            [fixed[name]["mean_robot_force_n"] for name in fixed_names],
            dtype=np.float64,
        )
        best_index = int(np.argmax(returns))
        best_name = fixed_names[best_index]
        best_names.append(best_name)
        individualized_returns.append(float(returns[best_index]))
        fixed_analysis.append(
            {
                "scenario_id": scenario_id,
                "ability": selected[0]["ability"],
                "branch": selected[0]["branch"],
                "returns": {
                    name: float(returns[index])
                    for index, name in enumerate(fixed_names)
                },
                "best_fixed_controller": best_name,
                "return_spread": float(np.ptp(returns)),
                "tracking_spread_m": float(np.ptp(tracking)),
                "robot_force_spread_n": float(np.ptp(forces)),
            }
        )

    shared_means = {
        name: float(
            np.mean(
                [
                    row["episode_return"]
                    for row in rows
                    if row["controller"] == name
                ]
            )
        )
        for name in fixed_names
    }
    best_shared_name = max(shared_means, key=shared_means.get)
    best_shared_return = shared_means[best_shared_name]
    individualized_return = float(np.mean(individualized_returns))
    individualized_gain = individualized_return - best_shared_return
    numerical_return_tolerance = 1e-6 * max(
        1.0,
        max(abs(value) for value in individualized_returns),
    )
    challenge_nonfixed = [
        row
        for row in rows
        if row["branch"] == PatientResponseBranch.CHALLENGE_RESPONSIVE.value
        and row["controller"] in {"block_random", "rule_aan"}
    ]
    gates = {
        "all_45_sessions_present": len(rows) == 45 and len(by_scenario) == 9,
        "controller_provenance_exactly_paired": exact_provenance,
        "all_sessions_complete_and_finite": all(
            row["decision_count"] == 50
            and row["physical_step_count"] == config.max_steps
            and not row["terminated"]
            and row["truncated"]
            and row["finite"]
            for row in rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in rows
        ),
        "fixed_actions_change_return_in_every_case": all(
            row["return_spread"] > numerical_return_tolerance
            for row in fixed_analysis
        ),
        "fixed_actions_change_tracking_in_every_case": all(
            row["tracking_spread_m"] > 1e-9 for row in fixed_analysis
        ),
        "fixed_actions_change_robot_force_in_every_case": all(
            row["robot_force_spread_n"] > 1e-6 for row in fixed_analysis
        ),
        "best_fixed_action_is_not_universal": len(set(best_names)) > 1,
        "individualized_fixed_gain_is_positive": (
            individualized_gain > numerical_return_tolerance
        ),
        "random_and_rule_actions_vary": all(
            max(
                row["commanded_unique_count"]
                for row in rows
                if row["controller"] == name
            )
            > 1
            for name in ("block_random", "rule_aan")
        ),
        "challenge_response_observed_under_nonfixed_control": any(
            row["response_triggered"] for row in challenge_nonfixed
        ),
    }
    module_paths = (
        ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
        ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
        ROOT / "src" / "v10_policy" / "controllers.py",
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "action-conditioned complete-session action-signal gate",
        "optimizer_steps": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "sac_updates": 0,
        "retained_model": False,
        "retained_replay": False,
        "controller_names": list(CONTROLLER_NAMES),
        "random_action_hold_decisions": 4,
        "random_action_hold_seconds": 2.0,
        "episode_count": len(rows),
        "physical_step_count": int(sum(row["physical_step_count"] for row in rows)),
        "controller_summary": by_controller,
        "fixed_action_analysis": fixed_analysis,
        "best_shared_fixed_controller": best_shared_name,
        "best_shared_fixed_mean_return": best_shared_return,
        "individualized_fixed_mean_return": individualized_return,
        "individualized_fixed_gain": individualized_gain,
        "best_fixed_controller_counts": {
            name: int(best_names.count(name)) for name in fixed_names
        },
        "episodes": rows,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "training_authorized_by_this_report": all(gates.values()),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (config_path, Path(__file__), *module_paths)
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_ACTION_CONDITIONED_ACTION_SIGNAL_AUDIT.json",
    )
    args = parser.parse_args()
    report = audit(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "best_shared_fixed_controller": report[
                    "best_shared_fixed_controller"
                ],
                "individualized_fixed_gain": report[
                    "individualized_fixed_gain"
                ],
                "best_fixed_controller_counts": report[
                    "best_fixed_controller_counts"
                ],
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
