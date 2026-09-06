"""Locate the interpretable operating range for low patient engagement."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import ConstantResidualController
from v10_policy.evaluation import evaluate_controllers


def main() -> None:
    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=10.0,
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    prototype = V10AssistEnv(config)
    residuals = (-0.40, -0.20, 0.0, 0.50, 1.0)
    engagement_values = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
    seeds = (101, 102, 103)
    rows: list[dict[str, float | bool]] = []
    for engagement in engagement_values:
        reset_options = {
            "ability": 0.50,
            "engagement_level": engagement,
            "attention_level": 0.60,
            "trajectory_period_seconds": 8.0,
        }
        for delta_k in residuals:
            controller = ConstantResidualController(
                prototype.action_contract,
                np.asarray([delta_k]),
                name=f"delta_k_{delta_k:+.2f}",
            )
            metrics = evaluate_controllers(
                lambda: V10AssistEnv(config),
                [controller],
                seeds=seeds,
                reset_options=reset_options,
            )
            rows.append(
                {
                    "engagement_setpoint": engagement,
                    "delta_k": delta_k,
                    "damping_scale": float(np.sqrt(1.0 + delta_k)),
                    "mean_discounted_total_reward": float(
                        np.mean(
                            [row.discounted_total_reward for row in metrics]
                        )
                    ),
                    "mean_error_m": float(
                        np.mean([row.mean_error_m for row in metrics])
                    ),
                    "time_in_tolerance_fraction": float(
                        np.mean(
                            [
                                row.time_in_tolerance_fraction
                                for row in metrics
                            ]
                        )
                    ),
                    "mean_robot_force_n": float(
                        np.mean([row.mean_robot_force_n for row in metrics])
                    ),
                    "median_patient_active_endpoint_force_n": float(
                        np.mean(
                            [
                                row.median_patient_active_endpoint_force_n
                                for row in metrics
                            ]
                        )
                    ),
                    "mean_patient_task_support_n": float(
                        np.mean(
                            [
                                row.mean_patient_task_support_n
                                for row in metrics
                            ]
                        )
                    ),
                    "active_completion_fraction": float(
                        np.mean(
                            [
                                row.mechanical_state_fractions[
                                    "active_completion"
                                ]
                                for row in metrics
                            ]
                        )
                    ),
                    "assisted_completion_fraction": float(
                        np.mean(
                            [
                                row.mechanical_state_fractions[
                                    "assisted_completion"
                                ]
                                for row in metrics
                            ]
                        )
                    ),
                    "any_numerical_failure": any(
                        row.numerical_failure for row in metrics
                    ),
                }
            )
    prototype.close()

    best_by_engagement = {}
    for engagement in engagement_values:
        candidates = [
            row
            for row in rows
            if row["engagement_setpoint"] == engagement
        ]
        best_by_engagement[f"{engagement:.2f}"] = max(
            candidates,
            key=lambda row: row["mean_discounted_total_reward"],
        )
    minimum_impedance_rows = [
        row for row in rows if row["delta_k"] == -0.40
    ]
    acceptable_minimum_impedance = [
        row
        for row in minimum_impedance_rows
        if row["mean_error_m"] <= 0.02
    ]
    report = {
        "scope": "engagement_operating_range_diagnostic_not_parameter_selection",
        "fixed_factors": {
            "ability": 0.50,
            "attention_level": 0.60,
            "trajectory_period_seconds": 8.0,
        },
        "episode_seconds": config.episode_seconds,
        "seeds": list(seeds),
        "trajectory_tolerance_m": 0.02,
        "action_profile": config.action_profile,
        "engagement_setpoints": list(engagement_values),
        "delta_k_values": list(residuals),
        "lowest_scanned_engagement_with_mean_error_in_tolerance_at_minimum_impedance": (
            min(
                float(row["engagement_setpoint"])
                for row in acceptable_minimum_impedance
            )
            if acceptable_minimum_impedance
            else None
        ),
        "no_numerical_failure": not any(
            bool(row["any_numerical_failure"]) for row in rows
        ),
        "best_by_engagement": best_by_engagement,
        "rows": rows,
    }
    output = ROOT / "reports" / "E1_ENGAGEMENT_OPERATING_RANGE_AUDIT.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
