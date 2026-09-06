"""Audit an external gaze-triggered assistance challenge supervisor.

The supervisor wraps a fixed zero-residual controller for this causal test. It
may cap delta-K at -0.60 only when the preceding 0.5 s aggregate mechanical
state shows active task completion. No policy weights are trained or updated.
"""

from __future__ import annotations

from dataclasses import replace
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_env.mechanical_state import (  # noqa: E402
    MechanicalAssessmentConfig,
)
from retired_attention_challenge_supervisor import (  # noqa: E402
    RetiredAttentionChallengeSupervisor,
)
from v10_policy.controllers import FixedController  # noqa: E402


CONFIG_REVISION = "V10-R20260802-03"
SUPERVISOR_PROFILE = (
    "gaze_deviation_pre_event_aggregate_mechanics_dk_cap_m060"
)
SEEDS = tuple(range(20268501, 20268525))
HORIZON_SECONDS = 3.0
BOOTSTRAP_REPETITIONS = 5_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _bootstrap_mean_interval(values: np.ndarray, *, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def _run_branch(
    base_env: V10AssistEnv,
    observation: np.ndarray,
    info: dict[str, object],
    *,
    supervised: bool,
    horizon_steps: int,
    supervisor_template: RetiredAttentionChallengeSupervisor | None = None,
) -> dict[str, object]:
    env = copy.deepcopy(base_env)
    fixed = FixedController(env.action_contract.dimension)
    if supervised:
        if supervisor_template is None:
            raise ValueError("supervised branch requires pre-event history")
        controller = copy.deepcopy(supervisor_template)
    else:
        controller = fixed
        controller.reset()
    robot_force = []
    patient_force = []
    tracking_error = []
    applied_delta_k = []
    challenge_active = []
    mechanically_qualified = []
    recovered_at = HORIZON_SECONDS
    force_limited = False
    numerical_failure = False
    for step in range(horizon_steps):
        action = controller.predict(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        active = bool(
            supervised
            and isinstance(controller, RetiredAttentionChallengeSupervisor)
            and controller.last_challenge_active
        )
        challenge_active.append(active)
        mechanically_qualified.append(
            bool(info["mechanical_state_qualified"])
        )
        robot_force.append(float(np.linalg.norm(info["robot_command_force_n"])))
        patient_force.append(
            float(np.linalg.norm(info["patient_active_endpoint_force_n"]))
        )
        tracking_error.append(float(info["raw_observation"]["e_current_m"]))
        applied_delta_k.append(float(info["policy_action"][0]))
        force_limited = force_limited or bool(info["robot_force_limited"])
        numerical_failure = numerical_failure or bool(terminated)
        if bool(info["gaze_deviation_event_recovery"]):
            recovered_at = (step + 1) * env.cfg.outer_dt
            break
        if terminated or truncated:
            break
    env.close()
    return {
        "mean_robot_force_n": float(np.mean(robot_force)),
        "mean_patient_active_force_n": float(np.mean(patient_force)),
        "mean_tracking_error_m": float(np.mean(tracking_error)),
        "maximum_tracking_error_m": float(np.max(tracking_error)),
        "recovery_time_censored_seconds": float(recovered_at),
        "recovered_within_horizon": bool(recovered_at < HORIZON_SECONDS),
        "challenge_active_fraction": float(np.mean(challenge_active)),
        "challenge_ever_active": bool(any(challenge_active)),
        "mechanically_qualified_fraction": float(
            np.mean(mechanically_qualified)
        ),
        "minimum_applied_delta_k": float(np.min(applied_delta_k)),
        "maximum_applied_delta_k": float(np.max(applied_delta_k)),
        "robot_force_limited": force_limited,
        "numerical_failure": numerical_failure,
    }


def main() -> None:
    config_path = ROOT / "configs" / "v10_default.yaml"
    base = V10EnvConfig.from_yaml(config_path)
    config = replace(
        base,
        episode_seconds=12.0,
        gaze=replace(base.gaze, event_rates_per_minute=(0.0, 0.0, 0.0)),
    )
    mechanical_config = MechanicalAssessmentConfig(
        capable_patient_task_force_reference_n=(
            config.mechanical_capable_patient_task_force_reference_n
        ),
        support_noise_floor_n=config.mechanical_support_noise_floor_n,
        force_evidence_weight=config.mechanical_force_evidence_weight,
    )
    horizon_steps = int(round(HORIZON_SECONDS / config.outer_dt))
    scenarios = {
        "capable_engaged": {
            "ability": 0.80,
            "engagement_level": 0.95,
            "attention_level": 0.60,
            "trajectory_period_seconds": 8.0,
        },
        "low_ability_engaged": {
            "ability": 0.20,
            "engagement_level": 0.95,
            "attention_level": 0.60,
            "trajectory_period_seconds": 8.0,
        },
    }
    rows = []
    for scenario_index, (scenario_name, options) in enumerate(scenarios.items()):
        for seed in SEEDS:
            checkpoint_rng = np.random.default_rng(
                seed + 900_000 + scenario_index * 10_000
            )
            checkpoint_steps = int(
                round(checkpoint_rng.uniform(4.0, 6.0) / config.outer_dt)
            )
            env = V10AssistEnv(config, seed=seed)
            observation, info = env.reset(seed=seed, options=options)
            zero_action = np.zeros(env.action_contract.dimension, dtype=np.float32)
            observer = RetiredAttentionChallengeSupervisor(
                FixedController(env.action_contract.dimension),
                env.action_contract,
                challenge_delta_k_cap=-0.60,
                recoverable_tracking_error_m=(
                    env.cfg.gaze.recoverable_tracking_error_m
                ),
                qualification_history_seconds=0.50,
                decision_hz=env.cfg.outer_hz,
                trajectory_tolerance_m=(
                    mechanical_config.trajectory_tolerance_m
                ),
                support_noise_floor_n=(
                    mechanical_config.support_noise_floor_n
                ),
            )
            observer.reset()
            for _ in range(checkpoint_steps):
                observed_action = observer.predict(observation, info)
                observation, _, terminated, truncated, info = env.step(
                    observed_action
                )
                if terminated or truncated:
                    env.close()
                    raise RuntimeError("warmup ended before supervisor checkpoint")
            env.gaze.force_deviation_event_on_next_update_for_audit()
            for _ in range(2):
                observed_action = observer.predict(observation, info)
                observation, _, terminated, truncated, info = env.step(
                    observed_action
                )
                if terminated or truncated:
                    env.close()
                    raise RuntimeError("controlled onset step failed")
                if bool(info["gaze_deviation_event_onset"]):
                    break
            else:
                env.close()
                raise RuntimeError("controlled gaze event did not start")
            control = _run_branch(
                env,
                observation.copy(),
                copy.deepcopy(info),
                supervised=False,
                horizon_steps=horizon_steps,
            )
            supervised = _run_branch(
                env,
                observation.copy(),
                copy.deepcopy(info),
                supervised=True,
                horizon_steps=horizon_steps,
                supervisor_template=observer,
            )
            rows.append(
                {
                    "scenario": scenario_name,
                    "seed": seed,
                    "checkpoint_seconds": checkpoint_steps * config.outer_dt,
                    "onset_mechanically_qualified": bool(
                        info["mechanical_state_qualified"]
                    ),
                    "pre_event_qualification_ready": (
                        observer.pre_event_qualification_ready
                    ),
                    "onset_increment_relative_error": float(
                        info["gaze_event_onset_increment_relative_error"]
                    ),
                    "control": control,
                    "supervised": supervised,
                }
            )
            env.close()

    capable = [row for row in rows if row["scenario"] == "capable_engaged"]
    low_ability = [
        row for row in rows if row["scenario"] == "low_ability_engaged"
    ]

    def paired_difference(name: str) -> np.ndarray:
        return np.asarray(
            [
                row["supervised"][name] - row["control"][name]
                for row in capable
            ],
            dtype=np.float64,
        )

    robot_difference = paired_difference("mean_robot_force_n")
    patient_difference = paired_difference("mean_patient_active_force_n")
    recovery_difference = paired_difference("recovery_time_censored_seconds")
    robot_interval = _bootstrap_mean_interval(robot_difference, seed=20268591)
    patient_interval = _bootstrap_mean_interval(patient_difference, seed=20268592)
    recovery_interval = _bootstrap_mean_interval(
        recovery_difference,
        seed=20268593,
    )
    gates = {
        "every_event_crosses_measured_onset_threshold": all(
            row["onset_increment_relative_error"]
            >= config.gaze.event_onset_increment_relative_error - 1.0e-12
            for row in rows
        ),
        "capable_state_activates_supervisor": any(
            row["supervised"]["challenge_ever_active"] for row in capable
        ),
        "low_ability_state_does_not_activate_supervisor": all(
            not row["supervised"]["challenge_ever_active"]
            for row in low_ability
        ),
        "capable_supervisor_reduces_robot_force": robot_interval[1] < 0.0,
        "capable_supervisor_increases_patient_force": patient_interval[0] > 0.0,
        "capable_supervisor_shortens_recovery": recovery_interval[1] < 0.0,
        "capable_supervised_tracking_remains_recoverable": all(
            row["supervised"]["maximum_tracking_error_m"]
            <= config.gaze.recoverable_tracking_error_m
            for row in capable
        ),
        "low_ability_supervisor_does_not_worsen_tracking": all(
            row["supervised"]["maximum_tracking_error_m"]
            <= row["control"]["maximum_tracking_error_m"] + 1.0e-12
            for row in low_ability
        ),
        "no_robot_force_or_numerical_limits": all(
            not branch["robot_force_limited"]
            and not branch["numerical_failure"]
            for row in rows
            for branch in (row["control"], row["supervised"])
        ),
    }
    report = {
        "scope": "pre_event_aggregate_attention_challenge_supervisor_audit",
        "training_started": False,
        "project": "V10",
        "configuration_revision": CONFIG_REVISION,
        "supervisor_profile": SUPERVISOR_PROFILE,
        "config_source": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "supervisor_contract": {
            "inputs": [
                "observable gaze state",
                "preceding 0.5 s aggregate tracking error",
                "preceding 0.5 s aggregate patient task support",
                "preceding 0.5 s aggregate robot task support",
                "preceding 0.5 s aggregate patient opposing force",
                "current tracking error",
            ],
            "pre_event_qualification": {
                "tracking_error_mean_at_or_below_m": (
                    mechanical_config.trajectory_tolerance_m
                ),
                "patient_task_support_mean_at_or_above_n": (
                    config.mechanical_support_noise_floor_n
                ),
                "patient_task_support_mean_exceeds_opposing_force_mean": True,
                "robot_task_support_mean_does_not_dominate_patient_mean": True,
            },
            "challenge_delta_k_cap": -0.60,
            "recoverable_tracking_error_m": (
                config.gaze.recoverable_tracking_error_m
            ),
            "exit": (
                "gaze recovery or tracking error outside the recoverable range"
            ),
        },
        "seeds": list(SEEDS),
        "horizon_seconds": HORIZON_SECONDS,
        "capable_paired_effects": {
            "robot_force_supervised_minus_control_n": {
                "mean": float(np.mean(robot_difference)),
                "pair_bootstrap_95_interval": robot_interval,
            },
            "patient_active_force_supervised_minus_control_n": {
                "mean": float(np.mean(patient_difference)),
                "pair_bootstrap_95_interval": patient_interval,
            },
            "recovery_time_supervised_minus_control_seconds": {
                "mean": float(np.mean(recovery_difference)),
                "pair_bootstrap_95_interval": recovery_interval,
            },
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "rows": rows,
        "next_step": (
            "integrate the supervisor as a separately logged controller wrapper"
            if all(gates.values())
            else "stop before environment integration or policy training"
        ),
    }
    output = (
        ROOT
        / "reports"
        / "E1_ATTENTION_CHALLENGE_AGGREGATED_SUPERVISOR_AUDIT.json"
    )
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps(report["capable_paired_effects"], indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
