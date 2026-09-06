"""Measure physical operating ranges before impedance calibration.

This audit deliberately uses the fixed controller and disables random
external disturbance.  It describes the plant and virtual-patient scales;
it is not policy-training evidence and does not select pass thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import DisturbanceConfig, V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import FixedController


PATIENT_PROFILES: dict[str, dict[str, float]] = {
    "passive": {"ability": 0.0, "engagement_level": 0.0},
    "low_ability_trying": {"ability": 0.20, "engagement_level": 0.90},
    "capable_disengaged": {"ability": 0.80, "engagement_level": 0.10},
    "reference": {"ability": 0.50, "engagement_level": 0.70},
    "capable_engaged": {"ability": 0.80, "engagement_level": 0.90},
}

SEEDS = (11, 22, 33)
PERCENTILES = (0.0, 5.0, 25.0, 50.0, 75.0, 95.0, 100.0)


def _norm(value: object) -> float:
    return float(np.linalg.norm(np.asarray(value, dtype=np.float64)))


def _summarize(values: list[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "percentiles": {}}
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "percentiles": {
            f"p{percentile:g}": float(np.percentile(array, percentile))
            for percentile in PERCENTILES
        },
    }


def _trajectory_cartesian_inertia(
    config: V10EnvConfig,
) -> dict[str, object]:
    """Summarize apparent arm inertia over the declared task path."""

    env = V10AssistEnv(config, seed=0)
    eigenvalues: list[float] = []
    jacobian_condition_numbers: list[float] = []
    for phase in np.linspace(-np.pi, np.pi, 721):
        center = np.array(
            [config.trajectory.center_x_m, config.trajectory.center_y_m],
            dtype=np.float64,
        )
        target = center + config.trajectory.radius_m * np.array(
            [np.cos(phase), np.sin(phase)],
            dtype=np.float64,
        )
        env.arm.reset(env.arm.inverse_kinematics(target))
        jacobian = env.arm.jacobian()
        joint_mass = env.arm.mass_matrix()
        cartesian_inertia = np.linalg.inv(
            jacobian @ np.linalg.inv(joint_mass) @ jacobian.T
        )
        eigenvalues.extend(np.linalg.eigvalsh(cartesian_inertia).tolist())
        jacobian_condition_numbers.append(float(np.linalg.cond(jacobian)))
    env.close()
    return {
        "definition": "eigenvalues of (J M_q^-1 J^T)^-1 along the target path",
        "units": "kg",
        "cartesian_inertia_eigenvalue_kg": _summarize(eigenvalues),
        "jacobian_condition_number": _summarize(jacobian_condition_numbers),
    }


def _run_episode(
    config: V10EnvConfig,
    *,
    seed: int,
    profile_name: str,
    profile: dict[str, float],
) -> tuple[dict[str, object], dict[str, list[float]]]:
    env = V10AssistEnv(config, seed=seed)
    controller = FixedController(env.action_contract.dimension)
    controller.reset()
    observation, info = env.reset(
        seed=seed,
        options={
            **profile,
            "attention_level": 0.60,
            "trajectory_period_seconds": 8.0,
            "initial_phase_rad": 0.4,
            "initial_joint_offset_rad": [0.001, -0.001],
        },
    )
    samples: dict[str, list[float]] = {
        "trajectory_error_m": [],
        "endpoint_speed_mps": [],
        "endpoint_acceleration_mps2": [],
        "plant_endpoint_acceleration_mps2": [],
        "target_speed_mps": [],
        "target_acceleration_mps2": [],
        "patient_active_endpoint_force_n": [],
        "patient_passive_endpoint_force_n": [],
        "patient_total_endpoint_force_n": [],
        "patient_motion_support_n": [],
        "patient_correction_support_n": [],
        "patient_task_support_n": [],
        "patient_opposing_force_n": [],
        "patient_active_joint_torque_n_m": [],
        "patient_passive_joint_torque_n_m": [],
        "robot_command_force_n": [],
        "robot_position_force_n": [],
        "robot_damping_force_n": [],
        "robot_inertia_force_n": [],
    }
    numerical_failure = False
    force_limit_count = 0
    step_count = 0
    while True:
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        endpoint = np.asarray(info["endpoint_position_m"], dtype=np.float64)
        target, target_velocity, target_acceleration = env._trajectory(
            float(info["time_seconds"])
        )
        samples["trajectory_error_m"].append(_norm(target - endpoint))
        samples["endpoint_speed_mps"].append(_norm(info["endpoint_velocity_mps"]))
        if bool(info["endpoint_acceleration_valid"]):
            samples["endpoint_acceleration_mps2"].append(
                _norm(info["endpoint_acceleration_mps2"])
            )
        samples["plant_endpoint_acceleration_mps2"].append(
            _norm(info["plant_endpoint_acceleration_mps2"])
        )
        samples["target_speed_mps"].append(_norm(target_velocity))
        samples["target_acceleration_mps2"].append(_norm(target_acceleration))
        samples["patient_active_endpoint_force_n"].append(
            _norm(info["patient_active_endpoint_force_n"])
        )
        samples["patient_passive_endpoint_force_n"].append(
            _norm(info["patient_passive_endpoint_force_n"])
        )
        samples["patient_total_endpoint_force_n"].append(
            _norm(info["interaction_force_n"])
        )
        samples["patient_motion_support_n"].append(
            float(info["patient_motion_support_n"])
        )
        samples["patient_correction_support_n"].append(
            float(info["patient_correction_support_n"])
        )
        samples["patient_task_support_n"].append(
            float(info["patient_task_support_n"])
        )
        samples["patient_opposing_force_n"].append(
            float(info["patient_opposing_force_n"])
        )
        samples["patient_active_joint_torque_n_m"].append(
            _norm(info["patient_active_joint_torque_n_m"])
        )
        samples["patient_passive_joint_torque_n_m"].append(
            _norm(info["patient_passive_joint_torque_n_m"])
        )
        samples["robot_command_force_n"].append(_norm(info["robot_command_force_n"]))
        samples["robot_position_force_n"].append(_norm(info["robot_position_force_n"]))
        samples["robot_damping_force_n"].append(_norm(info["robot_damping_force_n"]))
        samples["robot_inertia_force_n"].append(_norm(info["robot_inertia_force_n"]))
        force_limit_count += int(info["robot_force_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        step_count += 1
        if terminated or truncated:
            break

    episode = {
        "profile": profile_name,
        "seed": seed,
        **profile,
        "step_count": step_count,
        "force_limit_fraction": force_limit_count / step_count,
        "numerical_failure": numerical_failure,
    }
    env.close()
    return episode, samples


def main() -> None:
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(
        base,
        action_profile="kd_v1",
        episode_seconds=8.0,
        disturbance=DisturbanceConfig(
            trigger_probability_per_step=0.0,
            duration_steps=base.disturbance.duration_steps,
            force_min_n=base.disturbance.force_min_n,
            force_max_n=base.disturbance.force_max_n,
        ),
    )
    episodes: list[dict[str, object]] = []
    pooled: dict[str, list[float]] = {}
    by_profile_samples: dict[str, dict[str, list[float]]] = {
        name: {} for name in PATIENT_PROFILES
    }
    for profile_name, profile in PATIENT_PROFILES.items():
        for seed in SEEDS:
            episode, samples = _run_episode(
                config,
                seed=seed,
                profile_name=profile_name,
                profile=profile,
            )
            episodes.append(episode)
            for metric, values in samples.items():
                pooled.setdefault(metric, []).extend(values)
                by_profile_samples[profile_name].setdefault(metric, []).extend(values)

    report = {
        "scope": "simulation_operating_range_audit_not_policy_evidence",
        "purpose": (
            "Measure realized physical scales before selecting K, damping ratio, "
            "or equivalent inertia; no acceptance threshold is inferred."
        ),
        "audit_configuration": {
            "fixed_controller": True,
            "action_profile": config.action_profile,
            "episode_seconds": config.episode_seconds,
            "trajectory_period_seconds": 8.0,
            "random_external_disturbance_enabled": False,
            "attention_level": 0.60,
            "base_impedance": {
                "K_n_per_m": config.base_k_n_per_m,
                "D_n_s_per_m": config.base_d_n_s_per_m,
                "M_kg": config.base_m_kg,
            },
            "patient_config": asdict(V10AssistEnv(config).patient.config),
        },
        "patient_profiles": PATIENT_PROFILES,
        "seeds": list(SEEDS),
        "task_path_arm_mechanics": _trajectory_cartesian_inertia(config),
        "pooled_ranges": {
            metric: _summarize(values) for metric, values in pooled.items()
        },
        "ranges_by_patient_profile": {
            profile: {
                metric: _summarize(values) for metric, values in metrics.items()
            }
            for profile, metrics in by_profile_samples.items()
        },
        "episodes": episodes,
        "checks": {
            "no_numerical_failure": not any(
                bool(episode["numerical_failure"]) for episode in episodes
            ),
            "no_robot_force_limiting": all(
                float(episode["force_limit_fraction"]) == 0.0
                for episode in episodes
            ),
        },
    }
    output = ROOT / "reports" / "E0_PHYSICAL_OPERATING_RANGES.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
