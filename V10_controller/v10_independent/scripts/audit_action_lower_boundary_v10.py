"""Audit whether the current stiffness-residual lower bound truncates return."""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_policy.scenarios import (  # noqa: E402
    ATTENTION_LEVELS,
    ability_engagement_attention_factorial_scenarios,
)


RESIDUAL_VALUES = (-0.80, -0.60, -0.40)
DIAGNOSTIC_LOWER_BOUND = -0.80


def _install_diagnostic_contract(env: V10AssistEnv) -> ActionContract:
    contract = ActionContract(
        env.cfg.action_profile,
        bounds={"delta_k": (DIAGNOSTIC_LOWER_BOUND, 1.00)},
    )
    if contract.dimension != 1:
        raise ValueError("lower-bound audit requires the coupled one-dimensional K profile")
    env.action_contract = contract
    env.safety.action_contract = contract
    return contract


def _norm(value: Any) -> float:
    return float(np.linalg.norm(np.asarray(value, dtype=np.float64)))


def _finite_info(info: dict[str, Any]) -> bool:
    checked = (
        "endpoint_position_m",
        "endpoint_velocity_mps",
        "interaction_force_n",
        "robot_command_force_n",
        "patient_active_endpoint_force_n",
        "policy_k",
        "policy_d",
        "policy_m",
    )
    return all(np.all(np.isfinite(np.asarray(info[name]))) for name in checked)


def _run_branch(
    checkpoint: V10AssistEnv,
    *,
    residual: float,
    repeat_steps: int,
    micro_discount_gamma: float,
) -> dict[str, Any]:
    branch = copy.deepcopy(checkpoint)
    contract = _install_diagnostic_contract(branch)
    normalized_action = contract.residual_to_normalized([residual]).astype(np.float32)

    discount = 1.0
    macro_return = 0.0
    errors = []
    robot_forces = []
    patient_active_forces = []
    patient_task_support = []
    robot_task_support = []
    effective_delta_k = []
    force_limited = []
    active_torque_limited = []
    passive_torque_limited = []
    numerical_failure = False
    terminated_early = False

    for _ in range(repeat_steps):
        _, reward, terminated, truncated, info = branch.step(normalized_action)
        macro_return += discount * float(reward)
        discount *= micro_discount_gamma
        errors.append(float(info["raw_observation"]["e_current_m"]))
        robot_forces.append(_norm(info["robot_command_force_n"]))
        patient_active_forces.append(_norm(info["patient_active_endpoint_force_n"]))
        patient_task_support.append(float(info["patient_task_support_n"]))
        robot_task_support.append(float(info["robot_task_support_n"]))
        effective_delta_k.append(float(np.asarray(info["effective_delta_k"])[0]))
        force_limited.append(bool(info["robot_force_limited"]))
        active_torque_limited.append(bool(info["patient_active_torque_limited"]))
        passive_torque_limited.append(bool(info["patient_passive_torque_limited"]))
        numerical_failure = numerical_failure or not _finite_info(info)
        if terminated or truncated:
            terminated_early = True
            break

    branch.close()
    error_array = np.asarray(errors, dtype=np.float64)
    return {
        "requested_residual": residual,
        "normalized_action": float(normalized_action[0]),
        "executed_steps": len(errors),
        "macro_return": macro_return,
        "mean_error_m": float(np.mean(error_array)),
        "time_in_tolerance_fraction": float(np.mean(error_array <= 0.02)),
        "mean_robot_force_n": float(np.mean(robot_forces)),
        "mean_patient_active_force_n": float(np.mean(patient_active_forces)),
        "mean_patient_task_support_n": float(np.mean(patient_task_support)),
        "mean_robot_task_support_n": float(np.mean(robot_task_support)),
        "mean_effective_delta_k": float(np.mean(effective_delta_k)),
        "final_effective_delta_k": float(effective_delta_k[-1]),
        "robot_force_limit_fraction": float(np.mean(force_limited)),
        "patient_active_torque_limit_fraction": float(
            np.mean(active_torque_limited)
        ),
        "patient_passive_torque_limit_fraction": float(
            np.mean(passive_torque_limited)
        ),
        "numerical_failure": numerical_failure,
        "terminated_early": terminated_early,
    }


def _mean_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_fields = (
        "macro_return",
        "mean_error_m",
        "time_in_tolerance_fraction",
        "mean_robot_force_n",
        "mean_patient_active_force_n",
        "mean_patient_task_support_n",
        "mean_robot_task_support_n",
        "mean_effective_delta_k",
        "final_effective_delta_k",
        "robot_force_limit_fraction",
        "patient_active_torque_limit_fraction",
        "patient_passive_torque_limit_fraction",
    )
    return {
        **{field: float(np.mean([row[field] for row in rows])) for field in scalar_fields},
        "sample_count": len(rows),
        "any_numerical_failure": any(row["numerical_failure"] for row in rows),
        "any_early_termination": any(row["terminated_early"] for row in rows),
    }


def _load_registered_returns(path: Path) -> dict[str, float]:
    report = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for scenario, values in report["scenario_targets"].items():
        residuals = np.asarray(values["residual_grid"], dtype=np.float64)
        index = int(np.flatnonzero(np.isclose(residuals, -0.40))[0])
        result[scenario] = float(values["mean_returns"][index])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7201)
    parser.add_argument(
        "--registered-report",
        type=Path,
        default=ROOT / "reports" / "E1_POOLED_ACTOR_PRETRAINING_SMOKE.json",
    )
    args = parser.parse_args()

    config = replace(
        V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml"),
        episode_seconds=24.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
        reward_action_smoothness_weight=0.0,
    )
    repeat_steps = int(round(1.5 / config.outer_dt))
    warmup_steps = int(round(4.0 / config.outer_dt))
    scenarios = ability_engagement_attention_factorial_scenarios()
    rows: list[dict[str, Any]] = []

    for scenario_index, scenario in enumerate(scenarios):
        for group_index in range(args.groups):
            episode_seed = args.seed * 1_000_000 + scenario_index * 10_000 + group_index
            env = V10AssistEnv(config, seed=episode_seed)
            observation, info = env.reset(
                seed=episode_seed,
                options=scenario.reset_options(),
            )
            zero_action = np.zeros(1, dtype=np.float32)
            for _ in range(warmup_steps):
                observation, _, terminated, truncated, info = env.step(zero_action)
                if terminated or truncated:
                    env.close()
                    raise RuntimeError("audit warmup ended before checkpoint")
            wait_steps = 0
            if np.isclose(scenario.attention_level, ATTENTION_LEVELS["low"]):
                while not bool(info["gaze_deviation_event_onset"]):
                    observation, _, terminated, truncated, info = env.step(
                        zero_action
                    )
                    wait_steps += 1
                    if terminated or truncated:
                        env.close()
                        raise RuntimeError("low-attention audit ended before event onset")
                    if env.cfg.max_steps - env.step_index < repeat_steps:
                        env.close()
                        raise RuntimeError("gaze event left no complete response horizon")

            checkpoint_observation = np.asarray(
                observation,
                dtype=np.float32,
            ).copy()
            for residual in RESIDUAL_VALUES:
                result = _run_branch(
                    env,
                    residual=residual,
                    repeat_steps=repeat_steps,
                    micro_discount_gamma=config.reward_discount_gamma,
                )
                rows.append(
                    {
                        "scenario": scenario.name,
                        "ability": scenario.ability,
                        "engagement": scenario.engagement_level,
                        "attention": scenario.attention_level,
                        "group_index": group_index,
                        "episode_seed": episode_seed,
                        "checkpoint_wait_seconds": wait_steps * config.outer_dt,
                        "checkpoint_observation_checksum": float(
                            np.sum(checkpoint_observation)
                        ),
                        **result,
                    }
                )
            env.close()

    by_scenario: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        by_scenario[scenario.name] = {}
        for residual in RESIDUAL_VALUES:
            selected = [
                row
                for row in rows
                if row["scenario"] == scenario.name
                and np.isclose(row["requested_residual"], residual)
            ]
            by_scenario[scenario.name][f"{residual:+.2f}"] = _mean_rows(selected)

    aggregate_by_residual = {}
    low_ability = min(scenario.ability for scenario in scenarios)
    for residual in RESIDUAL_VALUES:
        selected = [
            row for row in rows if np.isclose(row["requested_residual"], residual)
        ]
        low_selected = [
            row for row in selected if np.isclose(row["ability"], low_ability)
        ]
        aggregate_by_residual[f"{residual:+.2f}"] = {
            "all_states": _mean_rows(selected),
            "low_ability_states": _mean_rows(low_selected),
        }

    registered = _load_registered_returns(args.registered_report)
    reproduced = {
        scenario: by_scenario[scenario]["-0.40"]["macro_return"]
        for scenario in by_scenario
    }
    reproduction_errors = {
        scenario: reproduced[scenario] - registered[scenario]
        for scenario in registered
    }

    low_returns = np.asarray(
        [
            aggregate_by_residual[f"{residual:+.2f}"]["low_ability_states"][
                "macro_return"
            ]
            for residual in (-0.40, -0.60, -0.80)
        ]
    )
    low_ability_monotonic_lower_preference = bool(
        low_returns[2] > low_returns[1] > low_returns[0]
    )
    safety_failure = any(
        row["numerical_failure"]
        or row["terminated_early"]
        or row["robot_force_limit_fraction"] > 0.0
        for row in rows
    )
    stop_reasons = []
    if safety_failure:
        stop_reasons.append("numerical_failure_early_termination_or_force_limiting")
    if low_ability_monotonic_lower_preference:
        stop_reasons.append("low_ability_return_monotonically_prefers_less_assistance")

    report = {
        "scope": "diagnostic_lower_stiffness_boundary_not_training_or_deployment_change",
        "online_sac_steps": 0,
        "formal_action_contract_changed": False,
        "config": {
            "action_profile": config.action_profile,
            "base_k_n_per_m": config.base_k_n_per_m,
            "base_d_n_s_per_m": config.base_d_n_s_per_m,
            "base_m_kg": config.base_m_kg,
            "diagnostic_residual_values": list(RESIDUAL_VALUES),
            "groups_per_scenario": args.groups,
            "seed_family": args.seed,
            "warmup_seconds": 4.0,
            "response_horizon_seconds": 1.5,
        },
        "physical_mapping": {
            f"{residual:+.2f}": {
                "K_n_per_m": config.base_k_n_per_m * (1.0 + residual),
                "D_n_s_per_m": config.base_d_n_s_per_m * np.sqrt(1.0 + residual),
                "M_kg": config.base_m_kg,
                "stiffness_force_at_20mm_n": (
                    config.base_k_n_per_m * (1.0 + residual) * 0.02
                ),
            }
            for residual in RESIDUAL_VALUES
        },
        "registered_minus_0_40_reproduction": {
            "source": str(args.registered_report.resolve()),
            "maximum_absolute_scenario_mean_return_error": float(
                np.max(np.abs(list(reproduction_errors.values())))
            ),
            "errors_by_scenario": reproduction_errors,
        },
        "aggregate_by_residual": aggregate_by_residual,
        "by_scenario": by_scenario,
        "checks": {
            "no_safety_failure": not safety_failure,
            "low_ability_not_monotonically_biased_to_less_assistance": (
                not low_ability_monotonic_lower_preference
            ),
        },
        "stop_reasons": stop_reasons,
        "stop_required": bool(stop_reasons),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)
    print(json.dumps(report["aggregate_by_residual"], indent=2))
    print(json.dumps(report["checks"], indent=2))
    if stop_reasons:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
