"""Validate independent K/D/M residual effects for a physical candidate."""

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


PATIENT_PROFILES: dict[str, dict[str, float]] = {
    "passive": {"ability": 0.0, "engagement_level": 0.0},
    "reference": {"ability": 0.50, "engagement_level": 0.70},
    "capable_engaged": {"ability": 0.80, "engagement_level": 0.90},
}


def _mean(rows: list[dict[str, object]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def _run(
    config: V10EnvConfig,
    *,
    seed: int,
    profile_name: str,
    profile: dict[str, float],
    residual: np.ndarray,
    trajectory_period_seconds: float,
) -> dict[str, object]:
    env = V10AssistEnv(config, seed=seed)
    normalized_action = env.action_contract.residual_to_normalized(residual)
    observation, info = env.reset(
        seed=seed,
        options={
            **profile,
            "attention_level": 0.60,
            "trajectory_period_seconds": trajectory_period_seconds,
            "initial_phase_rad": 0.4,
            "initial_joint_offset_rad": [0.001, -0.001],
        },
    )
    errors: list[float] = []
    robot_forces: list[float] = []
    position_forces: list[float] = []
    damping_forces: list[float] = []
    inertia_forces: list[float] = []
    cancellation_fractions: list[float] = []
    force_limit_count = 0
    numerical_failure = False
    while True:
        observation, _, terminated, truncated, info = env.step(
            normalized_action.astype(np.float32)
        )
        error = float(info["raw_observation"]["e_current_m"])
        position_norm = float(np.linalg.norm(info["robot_position_force_n"]))
        damping_norm = float(np.linalg.norm(info["robot_damping_force_n"]))
        inertia_norm = float(np.linalg.norm(info["robot_inertia_force_n"]))
        pre_limit_norm = float(np.linalg.norm(info["robot_pre_limit_force_n"]))
        component_norm_sum = position_norm + damping_norm + inertia_norm
        errors.append(error)
        robot_forces.append(float(np.linalg.norm(info["robot_command_force_n"])))
        position_forces.append(position_norm)
        damping_forces.append(damping_norm)
        inertia_forces.append(inertia_norm)
        cancellation_fractions.append(
            0.0
            if component_norm_sum <= 1e-12
            else 1.0 - pre_limit_norm / component_norm_sum
        )
        force_limit_count += int(info["robot_force_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        if terminated or truncated:
            break
    result = {
        "seed": seed,
        "patient_profile": profile_name,
        "trajectory_period_seconds": trajectory_period_seconds,
        "residual": residual.tolist(),
        "mean_error_m": float(np.mean(errors)),
        "time_in_tolerance_fraction": float(np.mean(np.asarray(errors) <= 0.02)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_position_force_n": float(np.mean(position_forces)),
        "mean_damping_force_n": float(np.mean(damping_forces)),
        "mean_inertia_force_n": float(np.mean(inertia_forces)),
        "mean_force_cancellation_fraction": float(
            np.mean(cancellation_fractions)
        ),
        "force_limit_fraction": force_limit_count / len(errors),
        "numerical_failure": numerical_failure,
        "final_endpoint_position_m": np.asarray(
            info["endpoint_position_m"], dtype=np.float64
        ).tolist(),
    }
    env.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=float, default=4.375)
    parser.add_argument("--D", type=float, default=1.2119972859618893)
    parser.add_argument("--M", type=float, default=0.08393928121022774)
    parser.add_argument("--episode-seconds", type=float, default=8.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument(
        "--parameters",
        nargs="+",
        choices=["K", "D", "M"],
        default=["K", "D", "M"],
    )
    parser.add_argument(
        "--trajectory-periods",
        type=float,
        nargs="+",
        default=[8.0],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_PHYSICAL_IMPEDANCE_RESIDUAL_VALIDATION.json",
    )
    args = parser.parse_args()
    if any(
        not np.isfinite(value) or value <= 0.0
        for value in (args.K, args.D, args.M, args.episode_seconds)
    ):
        raise ValueError("K, D, M, and episode duration must be positive")

    original = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(
        original,
        action_profile="kdm_experimental_v1",
        episode_seconds=args.episode_seconds,
        base_k_n_per_m=args.K,
        base_d_n_s_per_m=args.D,
        base_m_kg=args.M,
        disturbance=DisturbanceConfig(
            trigger_probability_per_step=0.0,
            duration_steps=original.disturbance.duration_steps,
            force_min_n=original.disturbance.force_min_n,
            force_max_n=original.disturbance.force_max_n,
        ),
    )
    prototype = V10AssistEnv(config, seed=args.seeds[0])
    bounds = prototype.action_contract.bounds
    prototype.close()
    parameter_indices = {"K": 0, "D": 1, "M": 2}
    action_names = {"K": "delta_k", "D": "delta_d", "M": "delta_m"}
    component_fields = {
        "K": "mean_position_force_n",
        "D": "mean_damping_force_n",
        "M": "mean_inertia_force_n",
    }
    rows: list[dict[str, object]] = []
    summaries: dict[str, dict[str, object]] = {}
    if any(
        not np.isfinite(period) or period <= 0.0
        for period in args.trajectory_periods
    ):
        raise ValueError("trajectory periods must be finite and positive")
    for parameter in args.parameters:
        index = parameter_indices[parameter]
        action_name = action_names[parameter]
        low, high = bounds[action_name]
        levels = {"low": low, "nominal": 0.0, "high": high}
        parameter_rows: list[dict[str, object]] = []
        for level, value in levels.items():
            residual = np.zeros(3, dtype=np.float64)
            residual[index] = value
            for trajectory_period_seconds in args.trajectory_periods:
                for profile_name, profile in PATIENT_PROFILES.items():
                    for seed in args.seeds:
                        row = {
                            "parameter": parameter,
                            "level": level,
                            "residual_value": value,
                            **_run(
                                config,
                                seed=seed,
                                profile_name=profile_name,
                                profile=profile,
                                residual=residual,
                                trajectory_period_seconds=(
                                    trajectory_period_seconds
                                ),
                            ),
                        }
                        rows.append(row)
                        parameter_rows.append(row)

        by_level: dict[str, dict[str, dict[str, float | bool]]] = {}
        for level in levels:
            by_level[level] = {}
            for profile_name in PATIENT_PROFILES:
                subset = [
                    row
                    for row in parameter_rows
                    if row["level"] == level
                    and row["patient_profile"] == profile_name
                ]
                by_level[level][profile_name] = {
                    field: _mean(subset, field)
                    for field in (
                        "mean_error_m",
                        "time_in_tolerance_fraction",
                        "mean_robot_force_n",
                        "mean_position_force_n",
                        "mean_damping_force_n",
                        "mean_inertia_force_n",
                        "mean_force_cancellation_fraction",
                        "force_limit_fraction",
                    )
                }
                by_level[level][profile_name]["any_numerical_failure"] = any(
                    bool(row["numerical_failure"]) for row in subset
                )

        component_field = component_fields[parameter]
        by_period: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        for period in args.trajectory_periods:
            period_key = f"{period:g}_seconds"
            by_period[period_key] = {}
            for level in levels:
                by_period[period_key][level] = {}
                for profile_name in PATIENT_PROFILES:
                    subset = [
                        row
                        for row in parameter_rows
                        if row["level"] == level
                        and row["patient_profile"] == profile_name
                        and row["trajectory_period_seconds"] == period
                    ]
                    by_period[period_key][level][profile_name] = {
                        field: _mean(subset, field)
                        for field in (
                            "mean_error_m",
                            "time_in_tolerance_fraction",
                            "mean_robot_force_n",
                            component_field,
                            "mean_force_cancellation_fraction",
                        )
                    }
        summaries[parameter] = {
            "action_name": action_name,
            "residual_levels": levels,
            "by_level_and_profile": by_level,
            "by_trajectory_period": by_period,
            "high_minus_low_component_force_n": {
                profile_name: (
                    float(by_level["high"][profile_name][component_field])
                    - float(by_level["low"][profile_name][component_field])
                )
                for profile_name in PATIENT_PROFILES
            },
            "high_minus_low_final_state_detectable": any(
                not np.allclose(
                    np.asarray(high_row["final_endpoint_position_m"]),
                    np.asarray(low_row["final_endpoint_position_m"]),
                )
                for high_row in parameter_rows
                for low_row in parameter_rows
                if high_row["level"] == "high"
                and low_row["level"] == "low"
                and high_row["patient_profile"] == low_row["patient_profile"]
                and high_row["seed"] == low_row["seed"]
                and high_row["trajectory_period_seconds"]
                == low_row["trajectory_period_seconds"]
            ),
        }

    report = {
        "scope": "physical_impedance_residual_validation_not_policy_evidence",
        "candidate": {
            "K_n_per_m": args.K,
            "D_n_s_per_m": args.D,
            "M_kg": args.M,
            "damping_ratio": args.D / (2.0 * np.sqrt(args.K * args.M)),
        },
        "protocol": {
            "episode_seconds": args.episode_seconds,
            "seeds": args.seeds,
            "patient_profiles": PATIENT_PROFILES,
            "trajectory_period_seconds": args.trajectory_periods,
            "random_external_disturbance_enabled": False,
            "axis_force_limit_n": config.axis_force_limit_n,
        },
        "force_cancellation_definition": (
            "1 - norm(F_K + F_D + F_M) / "
            "(norm(F_K) + norm(F_D) + norm(F_M))"
        ),
        "summaries": summaries,
        "checks": {
            "all_parameters_change_own_force_term": all(
                all(value > 0.0 for value in summary["high_minus_low_component_force_n"].values())
                for summary in summaries.values()
            ),
            "all_parameters_change_following_state": all(
                bool(summary["high_minus_low_final_state_detectable"])
                for summary in summaries.values()
            ),
            "no_force_limiting": all(
                float(row["force_limit_fraction"]) == 0.0 for row in rows
            ),
            "no_numerical_failure": not any(
                bool(row["numerical_failure"]) for row in rows
            ),
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
