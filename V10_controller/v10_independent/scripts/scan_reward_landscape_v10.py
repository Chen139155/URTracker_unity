"""Scan constant K/D residuals before spending compute on SAC training."""

from __future__ import annotations

import argparse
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
from v10_policy.scenarios import scenarios_for_design


def _load_config(config_json: Path | None) -> V10EnvConfig:
    if config_json is not None:
        return V10EnvConfig.from_json(config_json)
    return V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")


def _residual_grid(
    action_order: tuple[str, ...],
    value_grid: dict[str, tuple[float, ...]],
    *,
    paired: bool,
) -> tuple[dict[str, float], ...]:
    active_values = [value_grid[name] for name in action_order]
    if paired:
        non_singleton_lengths = {
            len(values) for values in active_values if len(values) > 1
        }
        if len(non_singleton_lengths) > 1:
            raise ValueError(
                "paired residual scans require equal non-singleton grid lengths"
            )
        count = max((len(values) for values in active_values), default=0)
        return tuple(
            {
                name: values[0] if len(values) == 1 else values[index]
                for name, values in zip(
                    action_order, active_values, strict=True
                )
            }
            for index in range(count)
        )
    from itertools import product

    return tuple(
        dict(zip(action_order, values, strict=True))
        for values in product(*active_values)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help=(
            "Load an exported model configuration so the diagnostic uses "
            "the exact environment and reward settings used for training."
        ),
    )
    parser.add_argument(
        "--tracking-weight",
        type=float,
        default=None,
        help="Override the dense within-tolerance tracking weight.",
    )
    parser.add_argument(
        "--tracking-excess-weight",
        type=float,
        default=None,
        help="Override the penalty on error beyond the trajectory tolerance.",
    )
    parser.add_argument(
        "--robot-contribution-weight",
        type=float,
        default=None,
        help="Override the executed robot-force penalty weight.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_REWARD_LANDSCAPE.json",
    )
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument(
        "--action-profile",
        choices=(
            "kd_v1",
            "kd_fixed_inertia_v1",
            "k_damping_coupled_fixed_inertia_v1",
            "k_coupled_d_fixed_m_dk_m080_p100",
            "kdm_experimental_v1",
        ),
        default=None,
    )
    parser.add_argument(
        "--design",
        choices=("one_factor", "full_factorial"),
        default="one_factor",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[101, 102, 103],
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional scenario names selected from the declared design.",
    )
    parser.add_argument(
        "--delta-k-values",
        type=float,
        nargs="+",
        default=[-0.40, -0.20, 0.0, 0.50, 1.0],
    )
    parser.add_argument(
        "--delta-d-values",
        type=float,
        nargs="+",
        default=[-0.15, -0.075, 0.0, 0.15, 0.30],
    )
    parser.add_argument(
        "--delta-m-values",
        type=float,
        nargs="+",
        default=[0.0],
    )
    parser.add_argument(
        "--paired-residuals",
        action="store_true",
        help=(
            "Pair delta-K and delta-D values by position instead of scanning "
            "their Cartesian product."
        ),
    )
    args = parser.parse_args()
    if args.episode_seconds <= 0.0:
        raise ValueError("episode duration must be positive")
    config = replace(
        _load_config(args.config_json),
        episode_seconds=args.episode_seconds,
    )
    if args.action_profile is not None:
        config = replace(config, action_profile=args.action_profile)
    if args.tracking_weight is not None:
        if args.tracking_weight < 0.0:
            raise ValueError("tracking weight must be non-negative")
        config = replace(
            config,
            reward_tracking_within_tolerance_weight=args.tracking_weight,
        )
    if args.tracking_excess_weight is not None:
        if args.tracking_excess_weight < 0.0:
            raise ValueError("tracking excess weight must be non-negative")
        config = replace(
            config,
            reward_tracking_excess_weight=args.tracking_excess_weight,
        )
    if args.robot_contribution_weight is not None:
        if args.robot_contribution_weight < 0.0:
            raise ValueError(
                "robot contribution weight must be non-negative"
            )
        config = replace(
            config,
            reward_robot_contribution_weight=(
                args.robot_contribution_weight
            ),
        )
    prototype = V10AssistEnv(config)
    scenarios = scenarios_for_design(args.design)
    if args.scenarios is not None:
        available = {scenario.name for scenario in scenarios}
        unknown = set(args.scenarios).difference(available)
        if unknown:
            raise ValueError(f"unknown scenario names: {sorted(unknown)}")
        scenarios = tuple(
            scenario for scenario in scenarios if scenario.name in args.scenarios
        )
    value_grid = {
        "delta_k": tuple(args.delta_k_values),
        "delta_d": tuple(args.delta_d_values),
        "delta_m": tuple(args.delta_m_values),
    }
    for name in prototype.action_contract.order:
        values = value_grid[name]
        if not values:
            raise ValueError(f"{name} residual grid must not be empty")
        low, high = prototype.action_contract.bounds[name]
        if any(not low <= value <= high for value in values):
            raise ValueError(
                f"{name} values must lie in [{low}, {high}]"
            )
    residual_grid = _residual_grid(
        prototype.action_contract.order,
        value_grid,
        paired=args.paired_residuals,
    )
    rows: list[dict[str, float | str]] = []
    for scenario in scenarios:
        for residual_values in residual_grid:
            residual = np.asarray(
                [
                    residual_values[name]
                    for name in prototype.action_contract.order
                ]
            )
            controller = ConstantResidualController(
                prototype.action_contract,
                residual,
                name="_".join(
                    f"{name}{value:+.3f}"
                    for name, value in residual_values.items()
                ),
            )
            metrics = evaluate_controllers(
                lambda: V10AssistEnv(config),
                [controller],
                seeds=args.seeds,
                reset_options=scenario.reset_options(),
            )
            rows.append(
                {
                        "scenario": scenario.name,
                        "changed_factor": scenario.changed_factor,
                        "factor_level": scenario.factor_level,
                        "delta_k": residual_values.get("delta_k"),
                        "delta_d": residual_values.get("delta_d"),
                        "delta_m": residual_values.get("delta_m"),
                        "damping_scale": (
                            float(
                                np.sqrt(
                                    1.0 + residual_values["delta_k"]
                                )
                            )
                            if config.action_profile
                            in (
                                "k_damping_coupled_fixed_inertia_v1",
                                "k_coupled_d_fixed_m_dk_m080_p100",
                            )
                            else None
                        ),
                        "mean_total_reward": float(
                            np.mean([m.total_reward for m in metrics])
                        ),
                        "mean_discounted_total_reward": float(
                            np.mean(
                                [m.discounted_total_reward for m in metrics]
                            )
                        ),
                        "mean_error_m": float(
                            np.mean([m.mean_error_m for m in metrics])
                        ),
                        "time_in_tolerance_fraction": float(
                            np.mean(
                                [m.time_in_tolerance_fraction for m in metrics]
                            )
                        ),
                        "mean_robot_force_n": float(
                            np.mean([m.mean_robot_force_n for m in metrics])
                        ),
                        "median_patient_active_endpoint_force_n": float(
                            np.mean(
                                [
                                    m.median_patient_active_endpoint_force_n
                                    for m in metrics
                                ]
                            )
                        ),
                        "positive_robot_work_j": float(
                            np.mean([m.positive_robot_work_j for m in metrics])
                        ),
                        "mean_patient_support_share": float(
                            np.mean(
                                [m.mean_patient_support_share for m in metrics]
                            )
                        ),
                        "mean_mechanical_assistance_need_score": float(
                            np.mean(
                                [
                                    m.mean_mechanical_assistance_need_score
                                    for m in metrics
                                ]
                            )
                        ),
                        "mean_patient_task_support_n": float(
                            np.mean(
                                [m.mean_patient_task_support_n for m in metrics]
                            )
                        ),
                        "mean_robot_task_support_n": float(
                            np.mean(
                                [m.mean_robot_task_support_n for m in metrics]
                            )
                        ),
                        "patient_contribution_adequate_fraction": float(
                            np.mean(
                                [
                                    m.patient_contribution_adequate_fraction
                                    for m in metrics
                                ]
                            )
                        ),
                        "mechanical_state_qualified_fraction": float(
                            np.mean(
                                [
                                    m.mechanical_state_qualified_fraction
                                    for m in metrics
                                ]
                            )
                        ),
                        "mechanical_state_fractions": {
                            state: float(
                                np.mean(
                                    [
                                        m.mechanical_state_fractions[state]
                                        for m in metrics
                                    ]
                                )
                            )
                            for state in (
                                "active_completion",
                                "assisted_completion",
                                "effortful_incomplete",
                                "insufficient_or_obstructive",
                            )
                        },
                        "any_numerical_failure": any(
                            m.numerical_failure for m in metrics
                        ),
                        "maximum_force_limit_fraction": float(
                            np.max([m.force_limit_fraction for m in metrics])
                        ),
                        "mean_reward_tracking_per_step": float(
                            np.mean([m.mean_reward_tracking for m in metrics])
                        ),
                        "mean_reward_robot_contribution_per_step": float(
                            np.mean(
                                [
                                    m.mean_reward_robot_contribution
                                    for m in metrics
                                ]
                            )
                        ),
                        "mean_reward_action_smoothness_per_step": float(
                            np.mean(
                                [
                                    m.mean_reward_action_smoothness
                                    for m in metrics
                                ]
                            )
                        ),
                }
            )

    best_by_reward = {}
    for scenario in scenarios:
        candidates = [
            row for row in rows if row["scenario"] == scenario.name
        ]
        best_by_reward[scenario.name] = max(
            candidates,
            key=lambda row: row["mean_discounted_total_reward"],
        )
    report = {
        "scope": "reward_landscape_diagnostic_not_final_evidence",
        "best_selection_metric": "mean_discounted_total_reward",
        "design": args.design,
        "scenario_contract": [
            scenario.to_dict() for scenario in scenarios
        ],
        "grid": {
            "config_source": (
                str(args.config_json.resolve())
                if args.config_json is not None
                else str((ROOT / "configs" / "v10_default.yaml").resolve())
            ),
            "scan_mode": (
                "paired_residuals"
                if args.paired_residuals
                else "cartesian_product"
            ),
            "action_profile": config.action_profile,
            "action_order": prototype.action_contract.order,
            "residual_values": {
                name: value_grid[name]
                for name in prototype.action_contract.order
            },
            "seeds": args.seeds,
            "episode_seconds": config.episode_seconds,
            "tracking_within_tolerance_weight": (
                config.reward_tracking_within_tolerance_weight
            ),
            "tracking_excess_weight": (
                config.reward_tracking_excess_weight
            ),
            "robot_contribution_weight": (
                config.reward_robot_contribution_weight
            ),
            "discount_gamma": config.reward_discount_gamma,
        },
        "best_by_reward": best_by_reward,
        "rows": rows,
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
