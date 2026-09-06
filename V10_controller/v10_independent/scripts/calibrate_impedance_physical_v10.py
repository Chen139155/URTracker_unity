"""Screen impedance candidates defined by physical dimensionless ratios."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_env.config import DisturbanceConfig, V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import FixedController
from v10_policy.evaluation import evaluate_episode


PATIENT_PROFILES: dict[str, dict[str, float]] = {
    "passive": {"ability": 0.0, "engagement_level": 0.0},
    "low_ability_trying": {"ability": 0.20, "engagement_level": 0.90},
    "capable_disengaged": {"ability": 0.80, "engagement_level": 0.10},
    "reference": {"ability": 0.50, "engagement_level": 0.70},
    "capable_engaged": {"ability": 0.80, "engagement_level": 0.90},
}


def damping_from_ratio(
    stiffness_n_per_m: float,
    inertia_kg: float,
    damping_ratio: float,
) -> float:
    """Return D from zeta = D / (2 sqrt(K M))."""

    values = (stiffness_n_per_m, inertia_kg, damping_ratio)
    if not np.all(np.isfinite(values)) or any(value <= 0.0 for value in values):
        raise ValueError("K, M, and damping ratio must be finite and positive")
    return 2.0 * damping_ratio * math.sqrt(stiffness_n_per_m * inertia_kg)


def minimum_task_path_cartesian_inertia(config: V10EnvConfig) -> float:
    env = V10AssistEnv(config, seed=0)
    minimum = math.inf
    center = np.array(
        [config.trajectory.center_x_m, config.trajectory.center_y_m],
        dtype=np.float64,
    )
    for phase in np.linspace(-np.pi, np.pi, 721):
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
        minimum = min(minimum, float(np.min(np.linalg.eigvalsh(cartesian_inertia))))
    env.close()
    return minimum


def _mean(rows: list[dict[str, object]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-seconds", type=float, default=6.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11])
    parser.add_argument(
        "--boundary-force-ratios",
        type=float,
        nargs="+",
        default=[0.25, 0.50, 1.00],
        help=(
            "Robot stiffness force at the 20 mm boundary divided by the "
            "declared capable-patient task-support reference."
        ),
    )
    parser.add_argument(
        "--damping-ratios",
        type=float,
        nargs="+",
        default=[0.70, 1.00, 1.30],
    )
    parser.add_argument(
        "--maximum-inertia-ratios",
        type=float,
        nargs="+",
        default=[0.25, 0.50, 0.75, 1.00],
        help=(
            "Maximum residual-scaled controller inertia divided by the "
            "minimum task-path Cartesian arm inertia."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_PHYSICAL_IMPEDANCE_SCREENING.json",
    )
    args = parser.parse_args()
    if args.episode_seconds <= 0.0 or not args.seeds:
        raise ValueError("episode duration and seeds must be provided")
    for values in (
        args.boundary_force_ratios,
        args.damping_ratios,
        args.maximum_inertia_ratios,
    ):
        if not values or any(not np.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("all physical scan ratios must be finite and positive")

    original = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    base = replace(
        original,
        action_profile="kdm_experimental_v1",
        episode_seconds=args.episode_seconds,
        disturbance=DisturbanceConfig(
            trigger_probability_per_step=0.0,
            duration_steps=original.disturbance.duration_steps,
            force_min_n=original.disturbance.force_min_n,
            force_max_n=original.disturbance.force_max_n,
        ),
    )
    contract = ActionContract("kdm_experimental_v1")
    maximum_delta_m = float(contract.bounds["delta_m"][1])
    minimum_arm_inertia = minimum_task_path_cartesian_inertia(base)
    maximum_base_inertia = minimum_arm_inertia / (1.0 + maximum_delta_m)
    tolerance_m = 0.02
    task_support_reference_n = (
        base.mechanical_capable_patient_task_force_reference_n
    )

    candidates: list[dict[str, object]] = []
    for boundary_force_ratio in sorted(set(args.boundary_force_ratios)):
        stiffness_force_n = boundary_force_ratio * task_support_reference_n
        stiffness = stiffness_force_n / tolerance_m
        for maximum_inertia_ratio in sorted(set(args.maximum_inertia_ratios)):
            inertia = maximum_inertia_ratio * maximum_base_inertia
            for damping_ratio in sorted(set(args.damping_ratios)):
                candidates.append(
                    {
                        "source": "physical_ratio_grid",
                        "boundary_force_ratio": boundary_force_ratio,
                        "maximum_inertia_ratio": maximum_inertia_ratio,
                        "damping_ratio": damping_ratio,
                        "K_n_per_m": stiffness,
                        "D_n_s_per_m": damping_from_ratio(
                            stiffness,
                            inertia,
                            damping_ratio,
                        ),
                        "M_kg": inertia,
                    }
                )

    configured_zeta = original.base_d_n_s_per_m / (
        2.0
        * math.sqrt(original.base_k_n_per_m * original.base_m_kg)
    )
    candidates.append(
        {
            "source": "configured_reference",
            "boundary_force_ratio": (
                original.base_k_n_per_m
                * tolerance_m
                / task_support_reference_n
            ),
            "maximum_inertia_ratio": (
                original.base_m_kg
                * (1.0 + maximum_delta_m)
                / minimum_arm_inertia
            ),
            "damping_ratio": configured_zeta,
            "K_n_per_m": original.base_k_n_per_m,
            "D_n_s_per_m": original.base_d_n_s_per_m,
            "M_kg": original.base_m_kg,
        }
    )

    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for candidate_id, candidate in enumerate(candidates):
        config = replace(
            base,
            base_k_n_per_m=float(candidate["K_n_per_m"]),
            base_d_n_s_per_m=float(candidate["D_n_s_per_m"]),
            base_m_kg=float(candidate["M_kg"]),
        )
        candidate_rows: list[dict[str, object]] = []
        for profile_name, profile in PATIENT_PROFILES.items():
            for seed in args.seeds:
                env = V10AssistEnv(config, seed=seed)
                metrics = evaluate_episode(
                    env,
                    FixedController(env.action_contract.dimension),
                    seed=seed,
                    reset_options={
                        **profile,
                        "attention_level": 0.60,
                        "trajectory_period_seconds": 8.0,
                        "initial_phase_rad": 0.4,
                        "initial_joint_offset_rad": [0.001, -0.001],
                    },
                )
                row = {
                    "candidate_id": candidate_id,
                    "patient_profile": profile_name,
                    "seed": seed,
                    **candidate,
                    **metrics.to_dict(),
                }
                rows.append(row)
                candidate_rows.append(row)
                env.close()

        by_profile: dict[str, dict[str, float | bool]] = {}
        for profile_name in PATIENT_PROFILES:
            subset = [
                row
                for row in candidate_rows
                if row["patient_profile"] == profile_name
            ]
            by_profile[profile_name] = {
                field: _mean(subset, field)
                for field in (
                    "mean_error_m",
                    "time_in_tolerance_fraction",
                    "mean_robot_force_n",
                    "mean_robot_inertia_force_n",
                    "mean_patient_task_support_n",
                    "mean_robot_task_support_n",
                    "patient_contribution_adequate_fraction",
                    "mechanical_state_qualified_fraction",
                    "force_limit_fraction",
                )
            }
            by_profile[profile_name]["any_numerical_failure"] = any(
                bool(row["numerical_failure"]) for row in subset
            )

        summaries.append(
            {
                "candidate_id": candidate_id,
                **candidate,
                "capable_minus_passive_tolerance_fraction": (
                    float(
                        by_profile["capable_engaged"][
                            "time_in_tolerance_fraction"
                        ]
                    )
                    - float(
                        by_profile["passive"][
                            "time_in_tolerance_fraction"
                        ]
                    )
                ),
                "maximum_force_limit_fraction": max(
                    float(profile["force_limit_fraction"])
                    for profile in by_profile.values()
                ),
                "any_numerical_failure": any(
                    bool(profile["any_numerical_failure"])
                    for profile in by_profile.values()
                ),
                "by_patient_profile": by_profile,
            }
        )

    ranked = sorted(
        summaries,
        key=lambda item: (
            bool(item["any_numerical_failure"]),
            float(item["maximum_force_limit_fraction"]),
            -float(item["capable_minus_passive_tolerance_fraction"]),
            float(
                item["by_patient_profile"]["capable_engaged"][
                    "mean_robot_force_n"
                ]
            ),
        ),
    )
    report = {
        "scope": "physical_impedance_screening_not_policy_evidence",
        "selection_status": "screening_only_no_default_configuration_changed",
        "parameterization": {
            "K": (
                "K times the 20 mm trajectory boundary equals a declared "
                "fraction of capable-patient task-support reference force."
            ),
            "D": "D = 2 zeta sqrt(K M).",
            "M": (
                "The largest residual-scaled M is a declared fraction of "
                "the minimum arm Cartesian inertia on the target path."
            ),
        },
        "physical_references": {
            "trajectory_tolerance_m": tolerance_m,
            "capable_patient_task_support_reference_n": task_support_reference_n,
            "minimum_task_path_cartesian_arm_inertia_kg": minimum_arm_inertia,
            "maximum_delta_m": maximum_delta_m,
            "maximum_base_m_at_unit_inertia_ratio_kg": maximum_base_inertia,
        },
        "screening_protocol": {
            "episode_seconds": args.episode_seconds,
            "seeds": args.seeds,
            "random_external_disturbance_enabled": False,
            "patient_profiles": PATIENT_PROFILES,
        },
        "ranking_rule": (
            "Order numerical failure and force limiting first, then the "
            "capable-minus-passive tracking contrast, then capable-patient "
            "robot force. This ordering is diagnostic and is not an "
            "acceptance threshold."
        ),
        "ranked_summaries": ranked,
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
