"""Screen virtual-patient and impedance scales against real force anchors."""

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


def _scaled_pair(values: tuple[float, float], multiplier: float) -> tuple[float, float]:
    return tuple(float(value * multiplier) for value in values)


def _mean(rows: list[dict[str, object]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-seconds", type=float, default=6.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11])
    parser.add_argument(
        "--active-gain-multipliers",
        type=float,
        nargs="+",
        default=[5.0, 10.0, 20.0],
    )
    parser.add_argument(
        "--passive-impedance-multipliers",
        type=float,
        nargs="+",
        default=[2.0, 5.0],
    )
    parser.add_argument(
        "--active-torque-capacity-multipliers",
        type=float,
        nargs="+",
        default=[1.0],
    )
    parser.add_argument(
        "--boundary-force-ratios",
        type=float,
        nargs="+",
        default=[0.10, 0.25, 0.50],
    )
    parser.add_argument(
        "--maximum-inertia-ratios",
        type=float,
        nargs="+",
        default=[0.25, 0.50],
    )
    parser.add_argument(
        "--force-anchor-report",
        type=Path,
        default=ROOT / "reports" / "E0_REAL_FORCE_SCALE_AUDIT.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E0_FORCE_SCALE_SCREENING.json",
    )
    args = parser.parse_args()
    candidate_axes = (
        args.active_gain_multipliers,
        args.active_torque_capacity_multipliers,
        args.passive_impedance_multipliers,
        args.boundary_force_ratios,
        args.maximum_inertia_ratios,
    )
    if any(
        not values
        or any(not np.isfinite(value) or value <= 0.0 for value in values)
        for values in candidate_axes
    ):
        raise ValueError("all candidate values must be finite and positive")

    force_report = json.loads(
        args.force_anchor_report.read_text(encoding="utf-8")
    )
    task_reference_n = float(
        force_report["calibration_anchors"]["task_component_reference_n"]
    )
    planar_force_reference_n = float(
        force_report["planar_force_norm_n"]["percentiles"]["p50"]
    )
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    minimum_arm_inertia_kg = 0.47005997477727535
    maximum_delta_m = 0.40
    maximum_base_m_kg = minimum_arm_inertia_kg / (1.0 + maximum_delta_m)
    trajectory_boundary_m = 0.02
    damping_ratio = 1.0

    candidates: list[dict[str, float | int]] = []
    for active_multiplier in args.active_gain_multipliers:
        for torque_multiplier in args.active_torque_capacity_multipliers:
            for passive_multiplier in args.passive_impedance_multipliers:
                for boundary_ratio in args.boundary_force_ratios:
                    stiffness = (
                        task_reference_n * boundary_ratio / trajectory_boundary_m
                    )
                    for inertia_ratio in args.maximum_inertia_ratios:
                        inertia = maximum_base_m_kg * inertia_ratio
                        damping = 2.0 * damping_ratio * math.sqrt(
                            stiffness * inertia
                        )
                        candidates.append(
                            {
                                "candidate_id": len(candidates),
                                "active_gain_multiplier": active_multiplier,
                                "active_torque_capacity_multiplier": (
                                    torque_multiplier
                                ),
                                "passive_impedance_multiplier": passive_multiplier,
                                "boundary_force_ratio": boundary_ratio,
                                "maximum_inertia_ratio": inertia_ratio,
                                "K_n_per_m": stiffness,
                                "D_n_s_per_m": damping,
                                "M_kg": inertia,
                            }
                        )

    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for candidate in candidates:
        patient = replace(
            base.patient,
            proportional_gain_n_m_per_rad=_scaled_pair(
                base.patient.proportional_gain_n_m_per_rad,
                float(candidate["active_gain_multiplier"]),
            ),
            derivative_gain_n_m_s_per_rad=_scaled_pair(
                base.patient.derivative_gain_n_m_s_per_rad,
                float(candidate["active_gain_multiplier"]),
            ),
            maximum_active_joint_torque_n_m=_scaled_pair(
                base.patient.maximum_active_joint_torque_n_m,
                float(candidate["active_torque_capacity_multiplier"]),
            ),
            passive_joint_stiffness_n_m_per_rad=_scaled_pair(
                base.patient.passive_joint_stiffness_n_m_per_rad,
                float(candidate["passive_impedance_multiplier"]),
            ),
            passive_joint_damping_n_m_s_per_rad=_scaled_pair(
                base.patient.passive_joint_damping_n_m_s_per_rad,
                float(candidate["passive_impedance_multiplier"]),
            ),
        )
        config = replace(
            base,
            action_profile="kdm_experimental_v1",
            episode_seconds=args.episode_seconds,
            base_k_n_per_m=float(candidate["K_n_per_m"]),
            base_d_n_s_per_m=float(candidate["D_n_s_per_m"]),
            base_m_kg=float(candidate["M_kg"]),
            axis_force_limit_n=30.0,
            mechanical_capable_patient_task_force_reference_n=task_reference_n,
            mechanical_support_noise_floor_n=0.5,
            patient=patient,
            disturbance=DisturbanceConfig(
                trigger_probability_per_step=0.0,
                duration_steps=base.disturbance.duration_steps,
                force_min_n=base.disturbance.force_min_n,
                force_max_n=base.disturbance.force_max_n,
            ),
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
                    **candidate,
                    "patient_profile": profile_name,
                    "seed": seed,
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
                    "median_abs_patient_task_component_n",
                    "median_patient_interaction_force_n",
                    "median_patient_active_endpoint_force_n",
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
                **candidate,
                "by_patient_profile": by_profile,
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
                "capable_task_support_reference_error_n": abs(
                    float(
                        by_profile["capable_engaged"][
                            "median_abs_patient_task_component_n"
                        ]
                    )
                    - task_reference_n
                ),
                "capable_planar_force_reference_error_n": abs(
                    float(
                        by_profile["capable_engaged"][
                            "median_patient_interaction_force_n"
                        ]
                    )
                    - planar_force_reference_n
                ),
                "maximum_force_limit_fraction": max(
                    float(profile["force_limit_fraction"])
                    for profile in by_profile.values()
                ),
                "any_numerical_failure": any(
                    bool(profile["any_numerical_failure"])
                    for profile in by_profile.values()
                ),
            }
        )

    ranked = sorted(
        summaries,
        key=lambda item: (
            bool(item["any_numerical_failure"]),
            float(item["maximum_force_limit_fraction"]),
            -float(item["capable_minus_passive_tolerance_fraction"]),
            float(item["capable_task_support_reference_error_n"]),
            float(item["capable_planar_force_reference_error_n"]),
        ),
    )
    report = {
        "scope": "force_scale_screening_not_policy_evidence",
        "force_anchor_report": str(args.force_anchor_report.resolve()),
        "task_component_reference_n": task_reference_n,
        "planar_force_reference_n": planar_force_reference_n,
        "parameterization": {
            "active_gain_multiplier": (
                "Scales virtual-patient proportional and derivative target-"
                "tracking gains without changing arm mass."
            ),
            "active_torque_capacity_multiplier": (
                "Scales the independent maximum voluntary joint-torque "
                "capacity before nominal ability is applied."
            ),
            "passive_impedance_multiplier": (
                "Scales passive joint stiffness and damping independently "
                "from voluntary action."
            ),
            "boundary_force_ratio": (
                "K times 20 mm divided by the real task-component reference."
            ),
            "maximum_inertia_ratio": (
                "Maximum residual-scaled M divided by minimum task-path arm "
                "Cartesian inertia."
            ),
        },
        "protocol": {
            "episode_seconds": args.episode_seconds,
            "seeds": args.seeds,
            "patient_profiles": PATIENT_PROFILES,
            "trajectory_period_seconds": 8.0,
            "random_external_disturbance_enabled": False,
            "axis_force_limit_n": 30.0,
        },
        "ranking_rule": (
            "Exclude numerical failure and force limiting first, then prefer "
            "capable-versus-passive tracking separation and task-support "
            "proximity to the real-data force-scale anchor."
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
