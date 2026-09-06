"""Audit reward components at representative constant residual actions."""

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
from v10_policy.scenarios import one_factor_scenarios


def main() -> None:
    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=5.0,
    )
    prototype = V10AssistEnv(config)
    actions = {
        "minimum": np.asarray([-0.40, -0.15, -0.20]),
        "baseline": np.asarray([0.0, 0.0, 0.0]),
        "high_kd": np.asarray([0.50, 0.15, 0.0]),
        "maximum": np.asarray([1.00, 0.30, 0.40]),
    }
    seeds = [101, 102, 103]
    rows: list[dict[str, object]] = []
    for scenario in one_factor_scenarios():
        for label, action in actions.items():
            metrics = evaluate_controllers(
                lambda: V10AssistEnv(config),
                [
                    ConstantResidualController(
                        prototype.action_contract,
                        action,
                        name=label,
                    )
                ],
                seeds=seeds,
                reset_options=scenario.reset_options(),
            )
            rows.append(
                {
                    "scenario": scenario.name,
                    "changed_factor": scenario.changed_factor,
                    "factor_level": scenario.factor_level,
                    "action_label": label,
                    "delta_k": float(action[0]),
                    "delta_d": float(action[1]),
                    "delta_m": float(action[2]),
                    "mean_total_reward": float(
                        np.mean([metric.total_reward for metric in metrics])
                    ),
                    "mean_error_m": float(
                        np.mean([metric.mean_error_m for metric in metrics])
                    ),
                    "time_in_tolerance_fraction": float(
                        np.mean(
                            [
                                metric.time_in_tolerance_fraction
                                for metric in metrics
                            ]
                        )
                    ),
                    "mean_robot_force_n": float(
                        np.mean(
                            [metric.mean_robot_force_n for metric in metrics]
                        )
                    ),
                    "mean_mechanical_assistance_need_score": float(
                        np.mean(
                            [
                                metric.mean_mechanical_assistance_need_score
                                for metric in metrics
                            ]
                        )
                    ),
                    "mean_patient_support_share": float(
                        np.mean(
                            [
                                metric.mean_patient_support_share
                                for metric in metrics
                            ]
                        )
                    ),
                    "mean_reward_tracking_per_step": float(
                        np.mean(
                            [
                                metric.mean_reward_tracking
                                for metric in metrics
                            ]
                        )
                    ),
                    "mean_reward_robot_contribution_per_step": float(
                        np.mean(
                            [
                                metric.mean_reward_robot_contribution
                                for metric in metrics
                            ]
                        )
                    ),
                    "mean_reward_action_smoothness_per_step": float(
                        np.mean(
                            [
                                metric.mean_reward_action_smoothness
                                for metric in metrics
                            ]
                        )
                    ),
                }
            )
    report = {
        "scope": "reward_decomposition_diagnostic_not_policy_evidence",
        "config": {
            "episode_seconds": config.episode_seconds,
            "seeds": seeds,
            "tracking_within_tolerance_weight": (
                config.reward_tracking_within_tolerance_weight
            ),
            "tracking_excess_weight": (
                config.reward_tracking_excess_weight
            ),
            "robot_force_scale_n": config.reward_robot_force_scale_n,
        },
        "actions": {
            label: action.tolist() for label, action in actions.items()
        },
        "rows": rows,
    }
    output = ROOT / "reports" / "E1_REWARD_DECOMPOSITION_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
