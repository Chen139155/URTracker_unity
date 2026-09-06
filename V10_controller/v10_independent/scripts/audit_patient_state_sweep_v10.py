"""Audit closed-loop effects of ability and engagement independently."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import DisturbanceConfig, V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import FixedController


def _scaled_pair(values: tuple[float, float], factor: float) -> tuple[float, float]:
    return tuple(float(value * factor) for value in values)


def _run(
    config: V10EnvConfig,
    *,
    seed: int,
    ability: float,
    engagement: float,
) -> dict[str, float | int | bool]:
    env = V10AssistEnv(config, seed=seed)
    controller = FixedController(env.action_contract.dimension)
    observation, info = env.reset(
        seed=seed,
        options={
            "ability": ability,
            "engagement_level": engagement,
            "attention_level": 0.60,
            "trajectory_period_seconds": 8.0,
            "initial_phase_rad": 0.4,
            "initial_joint_offset_rad": [0.001, -0.001],
        },
    )
    errors: list[float] = []
    active_force: list[float] = []
    interaction_force: list[float] = []
    robot_force: list[float] = []
    active_limit_count = 0
    passive_limit_count = 0
    numerical_failure = False
    while True:
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        errors.append(float(info["raw_observation"]["e_current_m"]))
        active_force.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        interaction_force.append(
            float(np.linalg.norm(info["interaction_force_n"]))
        )
        robot_force.append(float(np.linalg.norm(info["robot_command_force_n"])))
        active_limit_count += int(info["patient_active_torque_limited"])
        passive_limit_count += int(info["patient_passive_torque_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        if terminated or truncated:
            break
    env.close()
    error = np.asarray(errors)
    return {
        "seed": seed,
        "ability": ability,
        "engagement": engagement,
        "mean_error_m": float(np.mean(error)),
        "time_in_tolerance_fraction": float(np.mean(error <= 0.02)),
        "median_active_endpoint_force_n": float(np.median(active_force)),
        "median_interaction_force_n": float(np.median(interaction_force)),
        "mean_robot_force_n": float(np.mean(robot_force)),
        "active_torque_limit_fraction": active_limit_count / len(errors),
        "passive_torque_limit_fraction": passive_limit_count / len(errors),
        "numerical_failure": numerical_failure,
    }


def _summarize(rows: list[dict[str, float | int | bool]]) -> dict[str, float | bool]:
    fields = (
        "mean_error_m",
        "time_in_tolerance_fraction",
        "median_active_endpoint_force_n",
        "median_interaction_force_n",
        "mean_robot_force_n",
        "active_torque_limit_fraction",
        "passive_torque_limit_fraction",
    )
    return {
        **{
            field: float(np.mean([float(row[field]) for row in rows]))
            for field in fields
        },
        "any_numerical_failure": any(bool(row["numerical_failure"]) for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--active-gain-multiplier", type=float, required=True)
    parser.add_argument(
        "--active-torque-capacity-multiplier",
        type=float,
        default=1.0,
    )
    parser.add_argument("--passive-impedance-multiplier", type=float, required=True)
    parser.add_argument("--base-k", type=float, required=True)
    parser.add_argument("--base-d", type=float, required=True)
    parser.add_argument("--base-m", type=float, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    patient = replace(
        base.patient,
        proportional_gain_n_m_per_rad=_scaled_pair(
            base.patient.proportional_gain_n_m_per_rad,
            args.active_gain_multiplier,
        ),
        derivative_gain_n_m_s_per_rad=_scaled_pair(
            base.patient.derivative_gain_n_m_s_per_rad,
            args.active_gain_multiplier,
        ),
        maximum_active_joint_torque_n_m=_scaled_pair(
            base.patient.maximum_active_joint_torque_n_m,
            args.active_torque_capacity_multiplier,
        ),
        passive_joint_stiffness_n_m_per_rad=_scaled_pair(
            base.patient.passive_joint_stiffness_n_m_per_rad,
            args.passive_impedance_multiplier,
        ),
        passive_joint_damping_n_m_s_per_rad=_scaled_pair(
            base.patient.passive_joint_damping_n_m_s_per_rad,
            args.passive_impedance_multiplier,
        ),
    )
    config = replace(
        base,
        action_profile="kdm_experimental_v1",
        episode_seconds=8.0,
        base_k_n_per_m=args.base_k,
        base_d_n_s_per_m=args.base_d,
        base_m_kg=args.base_m,
        axis_force_limit_n=30.0,
        patient=patient,
        disturbance=DisturbanceConfig(
            trigger_probability_per_step=0.0,
            duration_steps=base.disturbance.duration_steps,
            force_min_n=base.disturbance.force_min_n,
            force_max_n=base.disturbance.force_max_n,
        ),
    )

    sweeps = {
        "ability_at_engagement_0.9": [
            (ability, 0.9) for ability in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
        ],
        "engagement_at_ability_0.8": [
            (0.8, engagement)
            for engagement in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
        ],
    }
    report_sweeps: dict[str, list[dict[str, object]]] = {}
    all_rows: list[dict[str, object]] = []
    for sweep_name, states in sweeps.items():
        report_sweeps[sweep_name] = []
        for ability, engagement in states:
            rows = [
                _run(
                    config,
                    seed=seed,
                    ability=ability,
                    engagement=engagement,
                )
                for seed in args.seeds
            ]
            all_rows.extend({"sweep": sweep_name, **row} for row in rows)
            report_sweeps[sweep_name].append(
                {
                    "ability": ability,
                    "engagement": engagement,
                    **_summarize(rows),
                }
            )

    report = {
        "scope": "virtual_patient_state_interpretability_not_policy_evidence",
        "configuration": {
            "active_gain_multiplier": args.active_gain_multiplier,
            "active_torque_capacity_multiplier": (
                args.active_torque_capacity_multiplier
            ),
            "maximum_active_joint_torque_n_m": list(
                patient.maximum_active_joint_torque_n_m
            ),
            "passive_impedance_multiplier": args.passive_impedance_multiplier,
            "base_k_n_per_m": args.base_k,
            "base_d_n_s_per_m": args.base_d,
            "base_m_kg": args.base_m,
            "episode_seconds": 8.0,
            "seeds": args.seeds,
            "random_external_disturbance_enabled": False,
        },
        "sweeps": report_sweeps,
        "rows": all_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
