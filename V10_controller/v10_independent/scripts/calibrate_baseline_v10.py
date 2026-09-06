"""Calibrate fixed impedance against passive-to-capable patient mechanics.

The baseline is not selected from tracking alone.  The report shows whether
the robot can complete the task for a passive arm, whether a capable patient
can complete it, how much robot force is used, and whether acceptable position
coincides with adequate patient contribution.
"""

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
from v10_policy.controllers import FixedController
from v10_policy.evaluation import evaluate_episode


def main() -> None:
    candidates_k = [1.0, 5.0, 10.0, 20.0, 40.0]
    damping_ratio = 0.376
    patient_profiles = {
        "passive": {"ability": 0.0, "engagement_level": 0.0},
        "low_ability_trying": {
            "ability": 0.20,
            "engagement_level": 0.90,
        },
        "capable_disengaged": {
            "ability": 0.80,
            "engagement_level": 0.10,
        },
        "reference": {"ability": 0.50, "engagement_level": 0.70},
        "capable_engaged": {
            "ability": 0.80,
            "engagement_level": 0.90,
        },
    }
    seeds = [11, 22, 33]
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    rows: list[dict[str, object]] = []

    for stiffness in candidates_k:
        config = replace(
            base,
            episode_seconds=8.0,
            base_k_n_per_m=stiffness,
            base_d_n_s_per_m=max(stiffness * damping_ratio, 0.1),
        )
        for profile_label, profile in patient_profiles.items():
            for seed in seeds:
                env = V10AssistEnv(config, seed=seed)
                metrics = evaluate_episode(
                    env,
                    FixedController(env.action_contract.dimension),
                    seed=seed,
                    reset_options={
                        **profile,
                        "attention_level": 0.60,
                        "trajectory_period_seconds": 8.0,
                        "initial_joint_offset_rad": [0.001, -0.001],
                    },
                )
                rows.append(
                    {
                        "stiffness_n_per_m": stiffness,
                        "damping_n_s_per_m": config.base_d_n_s_per_m,
                        "patient_profile": profile_label,
                        **profile,
                        **metrics.to_dict(),
                    }
                )
                env.close()

    summary: list[dict[str, object]] = []
    for stiffness in candidates_k:
        by_profile: dict[str, dict[str, float]] = {}
        for label in patient_profiles:
            subset = [
                row
                for row in rows
                if row["stiffness_n_per_m"] == stiffness
                and row["patient_profile"] == label
            ]
            by_profile[label] = {
                field: float(np.mean([float(row[field]) for row in subset]))
                for field in (
                    "mean_error_m",
                    "time_in_tolerance_fraction",
                    "mean_robot_force_n",
                    "mean_patient_support_share",
                    "mean_patient_task_support_n",
                    "mean_robot_task_support_n",
                    "patient_contribution_adequate_fraction",
                    "mechanical_state_qualified_fraction",
                )
            }
            by_profile[label]["mechanical_state_fractions"] = {
                state: float(
                    np.mean(
                        [
                            row["mechanical_state_fractions"][state]
                            for row in subset
                        ]
                    )
                )
                for state in (
                    "active_completion",
                    "assisted_completion",
                    "effortful_incomplete",
                    "insufficient_or_obstructive",
                )
            }
        summary.append(
            {
                "stiffness_n_per_m": stiffness,
                "damping_n_s_per_m": max(stiffness * damping_ratio, 0.1),
                "passive_to_capable_engaged_tolerance_gap": (
                    by_profile["capable_engaged"][
                        "time_in_tolerance_fraction"
                    ]
                    - by_profile["passive"]["time_in_tolerance_fraction"]
                ),
                "by_patient_profile": by_profile,
            }
        )

    configured = next(
        item
        for item in summary
        if item["stiffness_n_per_m"] == base.base_k_n_per_m
    )
    report = {
        "scope": "development_baseline_calibration_not_policy_evidence",
        "mechanical_interpretation": {
            "trajectory_adequate": "endpoint error is within 20 mm",
            "patient_contribution_adequate": (
                "patient task support is positive, exceeds opposing action, "
                "and is not dominated by positive robot task support; this "
                "is separate from trajectory adequacy"
            ),
            "mechanical_state_qualified": (
                "trajectory and patient contribution are both adequate"
            ),
            "attention_role": (
                "held fixed here and excluded from mechanical qualification"
            ),
            "engagement_role": (
                "varied independently from ability so low capacity and low "
                "voluntary recruitment are not treated as the same state"
            ),
        },
        "selection_principle": (
            "Use the passive-to-capable response curve and executed robot "
            "force. A baseline that carries a passive arm through most of the "
            "task is rejected even if its tracking metric is high. No "
            "post-hoc single percentage pass threshold is used."
        ),
        "configured_development_candidate": configured,
        "patient_profiles": patient_profiles,
        "seeds": seeds,
        "damping_to_stiffness_ratio": damping_ratio,
        "summary": summary,
        "rows": rows,
    }
    output = ROOT / "reports" / "E0_BASELINE_CALIBRATION_MECHANICS_FIRST.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
