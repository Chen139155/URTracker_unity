"""Audit a non-deployable true-outcome feasibility selector in closed loop."""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    action_conditioned_training_scenarios,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.assist_as_needed_objective import session_outcome  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
CONTRACT = ROOT / "docs" / "V10_IDEAL_FEASIBILITY_SELECTOR_CLOSED_LOOP_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_IDEAL_FEASIBILITY_SELECTOR_CLOSED_LOOP.json"
SEED = 2026080841
SCENARIO_NAMESPACE = 2026080842
GAZE_TRIALS = set(range(48, 56))
LOOKAHEAD_DECISIONS = 4
RESIDUAL_GRID = np.asarray(
    [-0.80, -0.60, -0.40, -0.20, 0.00, 0.50, 1.00, 1.20],
    dtype=np.float64,
)
TOLERANCE_M = 0.020
RECOVERABLE_M = 0.050


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scenario():
    return action_conditioned_training_scenarios(
        abilities=(0.20,),
        response_branches=(PatientResponseBranch.CHALLENGE_RESPONSIVE,),
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
        seed_namespace=SCENARIO_NAMESPACE,
    )


def _env(config: V10EnvConfig):
    base = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=SEED,
        scenarios=_scenario(),
        allowed_gaze_trials=GAZE_TRIALS,
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        base,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision,
            repeat_steps,
        ),
    )


def _branch(session: Any, action: np.ndarray, horizon: int) -> dict[str, Any]:
    branch = copy.deepcopy(session)
    errors: list[float] = []
    forces: list[float] = []
    numerical_failure = False
    force_limit_count = 0
    decisions = 0
    try:
        for _ in range(horizon):
            _, _, terminated, truncated, info = branch.step(action)
            errors.extend(
                np.asarray(info["macro_tracking_errors_m"], dtype=np.float64).tolist()
            )
            forces.extend(
                np.asarray(info["macro_robot_forces_n"], dtype=np.float64).tolist()
            )
            decisions += 1
            numerical_failure = numerical_failure or bool(terminated)
            force_limit_count += int(info["macro_robot_force_limit_count"])
            if terminated or truncated:
                break
    finally:
        branch.close()
    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(forces, dtype=np.float64)
    finite = bool(
        len(error_values)
        and np.all(np.isfinite(error_values))
        and np.all(np.isfinite(force_values))
    )
    median_error = float(np.median(error_values))
    maximum_error = float(np.max(error_values))
    fraction_above_20 = float(np.mean(error_values > TOLERANCE_M))
    fraction_above_50 = float(np.mean(error_values > RECOVERABLE_M))
    return {
        "lookahead_decisions": decisions,
        "physical_step_count": int(len(error_values)),
        "median_tracking_error_m": median_error,
        "mean_tracking_error_m": float(np.mean(error_values)),
        "tracking_error_p90_m": float(np.quantile(error_values, 0.90)),
        "maximum_tracking_error_m": maximum_error,
        "fraction_above_20mm": fraction_above_20,
        "fraction_above_50mm": fraction_above_50,
        "robot_force_impulse_n_s": float(np.sum(force_values) * 0.02),
        "feasible": bool(
            finite
            and not numerical_failure
            and force_limit_count == 0
            and median_error <= TOLERANCE_M
            and maximum_error <= RECOVERABLE_M
        ),
        "finite": finite,
        "numerical_failure": numerical_failure,
        "robot_force_limit_count": force_limit_count,
    }


def _fallback_key(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(row["fraction_above_50mm"]),
        float(row["maximum_tracking_error_m"]),
        float(row["fraction_above_20mm"]),
        float(row["median_tracking_error_m"]),
        float(row["robot_force_impulse_n_s"]),
    )


def _selector_session(config: V10EnvConfig) -> dict[str, Any]:
    session = _env(config)
    observation, reset_info = session.reset(seed=SEED)
    del observation
    actions = np.stack(
        [
            session.action_contract.residual_to_normalized([residual]).astype(
                np.float32
            )
            for residual in RESIDUAL_GRID
        ]
    )
    selected_residuals: list[float] = []
    physical_errors: list[float] = []
    physical_forces: list[float] = []
    decisions: list[dict[str, Any]] = []
    numerical_failure = False
    force_limit_count = 0
    truncated = False
    started = time.perf_counter()
    try:
        total_decisions = decisions_per_episode(config)
        for decision_index in range(total_decisions):
            horizon = min(LOOKAHEAD_DECISIONS, total_decisions - decision_index)
            candidates = []
            for residual, action in zip(RESIDUAL_GRID, actions, strict=True):
                result = _branch(session, action, horizon)
                candidates.append({"residual": float(residual), **result})
            feasible = [row for row in candidates if row["feasible"]]
            if feasible:
                selected = min(
                    feasible,
                    key=lambda row: (
                        float(row["robot_force_impulse_n_s"]),
                        abs(float(row["residual"])),
                    ),
                )
                mode = "minimum_force_among_feasible"
            else:
                selected = min(candidates, key=_fallback_key)
                mode = "best_tracking_fallback"
            selected_index = int(
                np.flatnonzero(RESIDUAL_GRID == selected["residual"])[0]
            )
            _, _, terminated, truncated, info = session.step(actions[selected_index])
            physical_errors.extend(
                np.asarray(info["macro_tracking_errors_m"], dtype=np.float64).tolist()
            )
            physical_forces.extend(
                np.asarray(info["macro_robot_forces_n"], dtype=np.float64).tolist()
            )
            selected_residuals.append(float(selected["residual"]))
            numerical_failure = numerical_failure or bool(terminated)
            force_limit_count += int(info["macro_robot_force_limit_count"])
            decisions.append(
                {
                    "decision_index": decision_index,
                    "time_seconds": decision_index * 0.5,
                    "selection_mode": mode,
                    "feasible_action_count": len(feasible),
                    "selected_residual": float(selected["residual"]),
                    "candidates": candidates,
                }
            )
            if terminated or truncated:
                break
    finally:
        session.close()
    errors = np.asarray(physical_errors, dtype=np.float64)
    forces = np.asarray(physical_forces, dtype=np.float64)
    outcome = session_outcome(
        tracking_errors_m=errors,
        robot_forces_n=forces,
        dt_seconds=config.outer_dt,
    )
    return {
        "reset_provenance": {
            key: reset_info[key]
            for key in (
                "training_episode_seed",
                "training_gaze_source_sequence_index",
                "training_gaze_source_start_index",
                "episode_initial_ability",
                "training_response_branch",
                "initial_phase_rad",
                "trajectory_period_seconds",
            )
        },
        "runtime_seconds": float(time.perf_counter() - started),
        "decision_count": len(selected_residuals),
        "physical_step_count": len(errors),
        "completed_by_time_limit": bool(
            truncated and not numerical_failure and len(selected_residuals) == 50
        ),
        "finite": bool(np.all(np.isfinite(errors)) and np.all(np.isfinite(forces))),
        "numerical_failure": numerical_failure,
        "robot_force_limit_count": force_limit_count,
        "mean_tracking_error_m": outcome.mean_tracking_error_m,
        "median_tracking_error_m": outcome.median_tracking_error_m,
        "tracking_error_p90_m": outcome.tracking_error_p90_m,
        "maximum_tracking_error_m": outcome.maximum_tracking_error_m,
        "fraction_above_20mm": outcome.time_above_tolerance_fraction,
        "fraction_above_50mm": outcome.time_above_recoverable_fraction,
        "mean_robot_force_n": outcome.mean_robot_force_n,
        "robot_force_impulse_n_s": outcome.robot_force_impulse_n_s,
        "task_qualified": outcome.task_qualified,
        "selected_residuals": selected_residuals,
        "selected_residual_counts": {
            str(float(value)): int(np.sum(np.asarray(selected_residuals) == value))
            for value in np.unique(selected_residuals)
        },
        "minimum_force_selection_count": int(
            sum(row["selection_mode"] == "minimum_force_among_feasible" for row in decisions)
        ),
        "fallback_selection_count": int(
            sum(row["selection_mode"] == "best_tracking_fallback" for row in decisions)
        ),
        "decisions": decisions,
    }


def _fixed_max_session(config: V10EnvConfig) -> dict[str, Any]:
    session = _env(config)
    _, reset_info = session.reset(seed=SEED)
    action = session.action_contract.residual_to_normalized([1.20]).astype(np.float32)
    errors: list[float] = []
    forces: list[float] = []
    numerical_failure = False
    force_limit_count = 0
    truncated = False
    decisions = 0
    try:
        for _ in range(decisions_per_episode(config)):
            _, _, terminated, truncated, info = session.step(action)
            errors.extend(
                np.asarray(info["macro_tracking_errors_m"], dtype=np.float64).tolist()
            )
            forces.extend(
                np.asarray(info["macro_robot_forces_n"], dtype=np.float64).tolist()
            )
            decisions += 1
            numerical_failure = numerical_failure or bool(terminated)
            force_limit_count += int(info["macro_robot_force_limit_count"])
            if terminated or truncated:
                break
    finally:
        session.close()
    error_values = np.asarray(errors, dtype=np.float64)
    force_values = np.asarray(forces, dtype=np.float64)
    outcome = session_outcome(
        tracking_errors_m=error_values,
        robot_forces_n=force_values,
        dt_seconds=config.outer_dt,
    )
    return {
        "reset_provenance": {
            key: reset_info[key]
            for key in (
                "training_episode_seed",
                "training_gaze_source_sequence_index",
                "training_gaze_source_start_index",
                "episode_initial_ability",
                "training_response_branch",
                "initial_phase_rad",
                "trajectory_period_seconds",
            )
        },
        "decision_count": decisions,
        "physical_step_count": len(error_values),
        "completed_by_time_limit": bool(
            truncated and not numerical_failure and decisions == 50
        ),
        "finite": bool(
            np.all(np.isfinite(error_values)) and np.all(np.isfinite(force_values))
        ),
        "numerical_failure": numerical_failure,
        "robot_force_limit_count": force_limit_count,
        "mean_tracking_error_m": outcome.mean_tracking_error_m,
        "median_tracking_error_m": outcome.median_tracking_error_m,
        "tracking_error_p90_m": outcome.tracking_error_p90_m,
        "maximum_tracking_error_m": outcome.maximum_tracking_error_m,
        "fraction_above_20mm": outcome.time_above_tolerance_fraction,
        "fraction_above_50mm": outcome.time_above_recoverable_fraction,
        "mean_robot_force_n": outcome.mean_robot_force_n,
        "robot_force_impulse_n_s": outcome.robot_force_impulse_n_s,
        "task_qualified": outcome.task_qualified,
    }


def run(config_path: Path = CONFIG) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"audit artifact already exists: {REPORT}")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    selector = _selector_session(config)
    fixed = _fixed_max_session(config)
    gates = {
        "paired_reset_provenance_exact": selector["reset_provenance"]
        == fixed["reset_provenance"],
        "both_sessions_complete_finite": bool(
            selector["completed_by_time_limit"]
            and fixed["completed_by_time_limit"]
            and selector["finite"]
            and fixed["finite"]
        ),
        "zero_numerical_failures": bool(
            not selector["numerical_failure"] and not fixed["numerical_failure"]
        ),
        "zero_robot_force_limits": bool(
            selector["robot_force_limit_count"] == 0
            and fixed["robot_force_limit_count"] == 0
        ),
        "selector_median_within_20mm": selector["median_tracking_error_m"]
        <= TOLERANCE_M,
        "selector_all_samples_within_50mm": selector["maximum_tracking_error_m"]
        <= RECOVERABLE_M,
        "selector_uses_below_maximum_assistance": bool(
            np.any(np.asarray(selector["selected_residuals"]) < 1.20)
        ),
        "selector_mean_robot_force_below_fixed_maximum": selector[
            "mean_robot_force_n"
        ]
        < fixed["mean_robot_force_n"],
        "zero_network_updates": True,
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "non-deployable true-outcome feasibility selector closed-loop audit",
        "contract": str(CONTRACT.resolve()),
        "network_updates": 0,
        "new_simulation_sessions": 2,
        "lookahead_decisions": LOOKAHEAD_DECISIONS,
        "residual_grid": RESIDUAL_GRID.tolist(),
        "selector": selector,
        "fixed_maximum_reference": fixed,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "mechanism feasible; learned filter may be designed separately"
            if all(gates.values())
            else "stop before learned filter; ideal mechanism did not meet all gates"
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "cost_bearing_replay.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    report = run(CONFIG)
    selector = report["selector"]
    fixed = report["fixed_maximum_reference"]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name for name, value in report["gates"].items() if not value
                ],
                "selector": {
                    "median_tracking_error_m": selector["median_tracking_error_m"],
                    "maximum_tracking_error_m": selector["maximum_tracking_error_m"],
                    "mean_robot_force_n": selector["mean_robot_force_n"],
                    "selected_residual_counts": selector["selected_residual_counts"],
                    "fallback_selection_count": selector["fallback_selection_count"],
                },
                "fixed_maximum": {
                    "median_tracking_error_m": fixed["median_tracking_error_m"],
                    "maximum_tracking_error_m": fixed["maximum_tracking_error_m"],
                    "mean_robot_force_n": fixed["mean_robot_force_n"],
                },
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
