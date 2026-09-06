"""Audit action interaction induced by declared participation profiles.

The behavior profiles are experiment inputs.  This script tests only the
forces, tracking, returns, and action ranking produced after those inputs pass
through the existing two-link dynamics.  It performs no learning.
"""

from __future__ import annotations

from dataclasses import replace
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_candidates.participation_tree import (  # noqa: E402
    patient_relative_task_demand,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG_REVISION = "V10-R20260802-03"
SEEDS = tuple(range(20269001, 20269009))
ABILITIES = (0.20, 0.50, 0.80)
PROFILE_NAMES = (
    "stable_high_participation",
    "single_lapse_then_recovery",
    "single_lapse_then_persistent_low",
)
ACTION_SECONDS = 0.50
FOLLOWUP_SECONDS = 1.00
PROBE_DELTA_K = -0.60
REFERENCE_DELTA_K = 0.0
BOOTSTRAP_REPETITIONS = 5_000


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_interval(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = float(np.mean(rng.choice(values, len(values), replace=True)))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def _scheduled_outcome(
    base_env: CandidateParticipationDynamicsEnv,
    action: np.ndarray,
    *,
    action_steps: int,
    followup_steps: int,
) -> dict[str, object]:
    env = copy.deepcopy(base_env)
    zero = np.zeros_like(action)
    total_return = 0.0
    action_window_return = 0.0
    robot_forces = []
    patient_forces = []
    errors = []
    engagement = []
    gaze_states = []
    robot_force_limited = False
    numerical_failure = False
    patient_capacity_limited = False
    for step in range(action_steps + followup_steps):
        selected = action if step < action_steps else zero
        _, reward, terminated, truncated, info = env.step(selected)
        if truncated:
            raise RuntimeError("candidate branch truncated before its audit horizon")
        discounted = (env.cfg.reward_discount_gamma**step) * float(reward)
        total_return += discounted
        if step < action_steps:
            action_window_return += discounted
        robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
        patient_forces.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        errors.append(float(info["raw_observation"]["e_current_m"]))
        engagement.append(float(info["engagement_level"]))
        gaze_states.append(str(info["gaze_attention_state"]))
        robot_force_limited = robot_force_limited or bool(info["robot_force_limited"])
        patient_capacity_limited = patient_capacity_limited or bool(
            info["patient_active_torque_limited"]
        )
        numerical_failure = numerical_failure or bool(terminated)
        if terminated:
            break
    env.close()
    return {
        "discounted_return": total_return,
        "action_window_discounted_return": action_window_return,
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_force_n": float(np.mean(patient_forces)),
        "mean_tracking_error_m": float(np.mean(errors)),
        "maximum_tracking_error_m": float(np.max(errors)),
        "minimum_engagement_level": float(np.min(engagement)),
        "final_engagement_level": float(engagement[-1]),
        "deviated_gaze_fraction": float(
            np.mean(np.asarray(gaze_states) == "deviated")
        ),
        "robot_force_limited": robot_force_limited,
        "patient_capacity_limited": patient_capacity_limited,
        "numerical_failure": numerical_failure,
    }


def main() -> None:
    protected_paths = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_patient": ROOT / "src" / "v10_env" / "patient.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
    }
    hashes_before = {name: _sha256(path) for name, path in protected_paths.items()}
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(
        base,
        episode_seconds=6.0,
        gaze=replace(
            base.gaze,
            event_rates_per_minute=(0.0, 0.0, 0.0),
            event_duration_seconds_quantiles=(10.0, 12.0, 14.0),
            minimum_event_duration_seconds=10.0,
        ),
    )
    archetypes = {
        profile.name: profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=2.0,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
    }
    prototype = CandidateParticipationDynamicsEnv(
        config,
        profile=archetypes["stable_high_participation"],
        ability=0.8,
        seed=SEEDS[0],
    )
    residual_grid = np.asarray(
        prototype.action_contract.calibration_residual_grid,
        dtype=np.float64,
    )
    actions = [
        prototype.action_contract.residual_to_normalized([residual]).astype(
            np.float32
        )
        for residual in residual_grid
    ]
    prototype.close()
    action_steps = int(round(ACTION_SECONDS / config.outer_dt))
    followup_steps = int(round(FOLLOWUP_SECONDS / config.outer_dt))
    zero_action = np.zeros(1, dtype=np.float32)

    rows = []
    onset_order_checks = []
    for seed in SEEDS:
        for ability in ABILITIES:
            for profile_name in PROFILE_NAMES:
                profile = archetypes[profile_name]
                env = CandidateParticipationDynamicsEnv(
                    config,
                    profile=profile,
                    ability=ability,
                    seed=seed,
                )
                _, info = env.reset(
                    seed=seed,
                    options={
                        "trajectory_period_seconds": 8.0,
                        "initial_phase_rad": 0.0,
                        # A fixed nonzero offset keeps the task-correction
                        # direction geometrically defined at reset while every
                        # paired branch still starts from the same state.
                        "initial_joint_offset_rad": [0.01, -0.01],
                    },
                )
                onset_engagement = None
                engagement_after_delay = None
                while env.time_seconds < 2.12:
                    _, _, terminated, truncated, info = env.step(zero_action)
                    if terminated or truncated:
                        env.close()
                        raise RuntimeError("warmup ended before action checkpoint")
                    if bool(info["gaze_deviation_event_onset"]):
                        onset_engagement = float(info["engagement_level"])
                    if env.time_seconds >= 2.10:
                        engagement_after_delay = float(info["engagement_level"])
                if profile_name == "stable_high_participation":
                    onset_order_checks.append(True)
                else:
                    onset_order_checks.append(
                        onset_engagement == 1.0 and engagement_after_delay == 0.0
                    )

                goal_torque = info["patient_unassisted_task_joint_torque_n_m"]
                relative_demand = patient_relative_task_demand(
                    goal_torque,
                    maximum_active_joint_torque_n_m=(
                        config.patient.maximum_active_joint_torque_n_m
                    ),
                    ability=ability,
                )
                outcomes = [
                    _scheduled_outcome(
                        env,
                        action,
                        action_steps=action_steps,
                        followup_steps=followup_steps,
                    )
                    for action in actions
                ]
                returns = np.asarray(
                    [outcome["discounted_return"] for outcome in outcomes],
                    dtype=np.float64,
                )
                best_index = int(np.argmax(returns))
                rows.append(
                    {
                        "seed": seed,
                        "ability": ability,
                        "profile": profile_name,
                        "checkpoint_seconds": env.time_seconds,
                        "checkpoint_relative_task_demand": relative_demand,
                        "gaze_event_onset_engagement": onset_engagement,
                        "engagement_after_declared_delay": engagement_after_delay,
                        "best_delta_k": float(residual_grid[best_index]),
                        "best_action_at_boundary": bool(
                            best_index in {0, len(residual_grid) - 1}
                        ),
                        "outcomes": [
                            {
                                "delta_k": float(delta_k),
                                **outcome,
                            }
                            for delta_k, outcome in zip(residual_grid, outcomes)
                        ],
                    }
                )
                env.close()

    def rows_for(*, ability=None, profile=None):
        return [
            row
            for row in rows
            if (ability is None or row["ability"] == ability)
            and (profile is None or row["profile"] == profile)
        ]

    stable_low_ability = np.asarray(
        [row["best_delta_k"] for row in rows_for(ability=0.20, profile="stable_high_participation")]
    )
    stable_high_ability = np.asarray(
        [row["best_delta_k"] for row in rows_for(ability=0.80, profile="stable_high_participation")]
    )
    ability_difference = stable_low_ability - stable_high_ability

    probe_index = int(np.flatnonzero(np.isclose(residual_grid, PROBE_DELTA_K))[0])
    reference_index = int(
        np.flatnonzero(np.isclose(residual_grid, REFERENCE_DELTA_K))[0]
    )
    recovery_rows = rows_for(ability=0.80, profile="single_lapse_then_recovery")
    persistent_rows = rows_for(
        ability=0.80,
        profile="single_lapse_then_persistent_low",
    )
    recovery_advantage = np.asarray(
        [
            row["outcomes"][probe_index]["discounted_return"]
            - row["outcomes"][reference_index]["discounted_return"]
            for row in recovery_rows
        ],
        dtype=np.float64,
    )
    persistent_advantage = np.asarray(
        [
            row["outcomes"][probe_index]["discounted_return"]
            - row["outcomes"][reference_index]["discounted_return"]
            for row in persistent_rows
        ],
        dtype=np.float64,
    )
    response_interaction = recovery_advantage - persistent_advantage
    response_interval = _bootstrap_interval(response_interaction, seed=20260821)
    ability_interval = _bootstrap_interval(ability_difference, seed=20260822)
    boundary_fraction = float(
        np.mean([row["best_action_at_boundary"] for row in rows])
    )
    all_outcomes = [outcome for row in rows for outcome in row["outcomes"]]
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}

    gates = {
        "gaze_precedes_motor_expression": bool(all(onset_order_checks)),
        "no_numerical_failure": not any(
            outcome["numerical_failure"] for outcome in all_outcomes
        ),
        "no_robot_force_limit": not any(
            outcome["robot_force_limited"] for outcome in all_outcomes
        ),
        "low_ability_selects_at_least_as_much_assistance": (
            ability_interval[0] >= 0.0
        ),
        "recovering_profile_changes_probe_value_vs_persistent_low": (
            response_interval[0] > 0.0
        ),
        "exact_action_boundary_does_not_dominate": boundary_fraction < 0.50,
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    report = {
        "scope": "isolated_participation_profile_action_interaction",
        "project": "V10",
        "configuration_revision": CONFIG_REVISION,
        "registration": "docs/V10_VIRTUAL_PATIENT_BEHAVIOR_DYNAMICS_CONTRACT.md",
        "profile_semantics": (
            "declared experiment inputs; recovery is not caused by the audited action"
        ),
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "seeds": list(SEEDS),
        "abilities": list(ABILITIES),
        "profiles": list(PROFILE_NAMES),
        "action_window_seconds": ACTION_SECONDS,
        "followup_seconds": FOLLOWUP_SECONDS,
        "residual_grid": residual_grid.tolist(),
        "probe_comparison": {
            "probe_delta_k": PROBE_DELTA_K,
            "reference_delta_k": REFERENCE_DELTA_K,
            "recovery_probe_advantage_by_seed": recovery_advantage.tolist(),
            "persistent_probe_advantage_by_seed": persistent_advantage.tolist(),
            "recovery_minus_persistent_interaction_mean": float(
                np.mean(response_interaction)
            ),
            "pair_bootstrap_95_interval": response_interval,
        },
        "ability_comparison": {
            "stable_low_ability_best_delta_k": stable_low_ability.tolist(),
            "stable_high_ability_best_delta_k": stable_high_ability.tolist(),
            "low_minus_high_mean": float(np.mean(ability_difference)),
            "pair_bootstrap_95_interval": ability_interval,
        },
        "action_boundary": {
            "winner_fraction": boundary_fraction,
            "winner_count": int(sum(row["best_action_at_boundary"] for row in rows)),
            "state_count": len(rows),
        },
        "protected_hashes_before": hashes_before,
        "protected_hashes_after": hashes_after,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "candidate_action_interaction_ready_for_learner_fit_decision"
            if all(gates.values())
            else "stop_before_learning_and_diagnose_failed_mechanism_gate"
        ),
        "rows": rows,
    }
    output = ROOT / "reports" / "E1_PARTICIPATION_PROFILE_ACTION_INTERACTION_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)
    print(
        json.dumps(
            {
                "ability_low_minus_high_best_delta_k": float(
                    np.mean(ability_difference)
                ),
                "ability_interval": ability_interval,
                "recovery_minus_persistent_probe_interaction": float(
                    np.mean(response_interaction)
                ),
                "interaction_interval": response_interval,
                "boundary_winner_fraction": boundary_fraction,
                "gates": gates,
                "all_gates_passed": all(gates.values()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
