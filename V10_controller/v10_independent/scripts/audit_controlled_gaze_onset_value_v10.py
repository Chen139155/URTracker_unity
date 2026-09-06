"""Audit the action-value effect of an isolated observable gaze event.

This is a causal simulator diagnostic, not policy training. Each base
environment is copied at a randomized 4--6 s checkpoint. Natural gaze-event
hazards are disabled for the audit. One copy remains normal and the other is
forced into one ordinary measured-distribution deviation event on the next
25 Hz gaze update. The physical state must remain identical when the event
first becomes observable.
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
from v10_policy.macro_training import DiscountedActionRepeatWrapper  # noqa: E402


CONFIG_REVISION = "V10-R20260802-01"
SEEDS = tuple(range(20268201, 20268217))
WARMUP_SECONDS = 4.0
WARMUP_JITTER_SECONDS = 2.0
MACRO_HORIZON_SECONDS = 1.5
BOOTSTRAP_REPETITIONS = 5_000


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bootstrap_mean_interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(20268200)
    draws = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        draws[index] = np.mean(rng.choice(values, len(values), replace=True))
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def _macro_return(
    env: V10AssistEnv,
    observation: np.ndarray,
    action: np.ndarray,
    *,
    repeat_steps: int,
    gamma: float,
) -> float:
    branch = DiscountedActionRepeatWrapper(
        copy.deepcopy(env),
        repeat_steps=repeat_steps,
        micro_discount_gamma=gamma,
    )
    _, result, terminated, truncated, _ = branch.step(action)
    branch.close()
    if terminated or truncated:
        raise RuntimeError("controlled gaze branch ended before the full horizon")
    if not np.all(np.isfinite(observation)) or not np.isfinite(result):
        raise RuntimeError("controlled gaze branch produced non-finite values")
    return float(result)


def _physical_vector(info: dict[str, object]) -> np.ndarray:
    pieces = [
        np.asarray(info[name], dtype=np.float64).ravel()
        for name in (
            "endpoint_position_m",
            "endpoint_velocity_mps",
            "target_position_m",
            "target_velocity_mps",
            "interaction_force_n",
            "robot_command_force_n",
            "patient_active_endpoint_force_n",
            "patient_passive_endpoint_force_n",
        )
    ]
    return np.concatenate(pieces)


def main() -> None:
    config_path = ROOT / "configs" / "v10_default.yaml"
    base = V10EnvConfig.from_yaml(config_path)
    config = replace(
        base,
        episode_seconds=10.0,
        gaze=replace(
            base.gaze,
            event_rates_per_minute=(0.0, 0.0, 0.0),
        ),
    )
    prototype = V10AssistEnv(config)
    feature_names = list(prototype.observation_contract.order)
    gaze_indices = np.asarray(
        [
            index
            for index, name in enumerate(feature_names)
            if name == "e_c_norm" or name.startswith("response_gaze_")
        ],
        dtype=np.int64,
    )
    mechanical_indices = np.asarray(
        [index for index in range(len(feature_names)) if index not in gaze_indices],
        dtype=np.int64,
    )
    residual_grid = prototype.action_contract.calibration_residual_grid
    normalized_actions = [
        prototype.action_contract.residual_to_normalized([value]).astype(np.float32)
        for value in residual_grid
    ]
    prototype.close()

    repeat_steps = int(round(MACRO_HORIZON_SECONDS / config.outer_dt))
    zero_action = np.zeros(1, dtype=np.float32)
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        checkpoint_rng = np.random.default_rng(seed + 900_000)
        checkpoint_seconds = float(
            checkpoint_rng.uniform(
                WARMUP_SECONDS,
                WARMUP_SECONDS + WARMUP_JITTER_SECONDS,
            )
        )
        checkpoint_steps = int(round(checkpoint_seconds / config.outer_dt))
        env = V10AssistEnv(config, seed=seed)
        observation, info = env.reset(
            seed=seed,
            options={
                "ability": 0.80,
                "engagement_level": 0.95,
                "attention_level": 0.60,
                "trajectory_period_seconds": 8.0,
            },
        )
        for _ in range(checkpoint_steps):
            observation, _, terminated, truncated, info = env.step(zero_action)
            if terminated or truncated:
                env.close()
                raise RuntimeError("warmup ended before the controlled checkpoint")
        if info["gaze_attention_state"] != "normal":
            env.close()
            raise RuntimeError("zero-hazard checkpoint was not in normal gaze")

        normal = copy.deepcopy(env)
        event = copy.deepcopy(env)
        event.gaze.force_deviation_event_on_next_update_for_audit()
        normal_observation = observation.copy()
        event_observation = observation.copy()
        normal_info = copy.deepcopy(info)
        event_info = copy.deepcopy(info)
        for _ in range(2):
            normal_observation, _, nt, nx, normal_info = normal.step(zero_action)
            event_observation, _, et, ex, event_info = event.step(zero_action)
            if nt or nx or et or ex:
                env.close()
                normal.close()
                event.close()
                raise RuntimeError("paired onset step terminated unexpectedly")
            if bool(event_info["gaze_deviation_event_onset"]):
                break
        else:
            env.close()
            normal.close()
            event.close()
            raise RuntimeError("forced event did not occur on the next 25 Hz update")

        physical_difference = float(
            np.max(np.abs(_physical_vector(event_info) - _physical_vector(normal_info)))
        )
        mechanical_observation_difference = float(
            np.max(
                np.abs(
                    event_observation[mechanical_indices]
                    - normal_observation[mechanical_indices]
                )
            )
        )
        gaze_observation_difference = float(
            np.linalg.norm(
                event_observation[gaze_indices] - normal_observation[gaze_indices]
            )
        )
        normal_returns = np.asarray(
            [
                _macro_return(
                    normal,
                    normal_observation,
                    action,
                    repeat_steps=repeat_steps,
                    gamma=config.reward_discount_gamma,
                )
                for action in normalized_actions
            ],
            dtype=np.float64,
        )
        event_returns = np.asarray(
            [
                _macro_return(
                    event,
                    event_observation,
                    action,
                    repeat_steps=repeat_steps,
                    gamma=config.reward_discount_gamma,
                )
                for action in normalized_actions
            ],
            dtype=np.float64,
        )
        normal_best = float(residual_grid[int(np.argmax(normal_returns))])
        event_best = float(residual_grid[int(np.argmax(event_returns))])
        rows.append(
            {
                "seed": seed,
                "checkpoint_seconds": checkpoint_steps * config.outer_dt,
                "physical_max_abs_difference": physical_difference,
                "mechanical_observation_max_abs_difference": (
                    mechanical_observation_difference
                ),
                "gaze_observation_l2_difference": gaze_observation_difference,
                "normal_gaze_relative_error": float(
                    normal.last_gaze_sample.relative_error
                ),
                "event_gaze_relative_error": float(
                    event.last_gaze_sample.relative_error
                ),
                "normal_best_delta_k": normal_best,
                "event_best_delta_k": event_best,
                "event_minus_normal_best_delta_k": event_best - normal_best,
                "normal_macro_returns": normal_returns.tolist(),
                "event_macro_returns": event_returns.tolist(),
            }
        )
        env.close()
        normal.close()
        event.close()

    effects = np.asarray(
        [float(row["event_minus_normal_best_delta_k"]) for row in rows],
        dtype=np.float64,
    )
    interval = _bootstrap_mean_interval(effects)
    gates = {
        "identical_physical_state_at_observable_onset": all(
            float(row["physical_max_abs_difference"]) <= 1.0e-12
            for row in rows
        ),
        "identical_mechanical_policy_features_at_observable_onset": all(
            float(row["mechanical_observation_max_abs_difference"]) <= 1.0e-12
            for row in rows
        ),
        "observable_gaze_features_differ_at_onset": all(
            float(row["gaze_observation_l2_difference"]) > 0.0
            for row in rows
        ),
        "controlled_event_prefers_less_assistance_for_capable_patient": (
            interval[1] < 0.0
        ),
    }
    report = {
        "scope": "controlled_gaze_onset_action_value_audit",
        "training_started": False,
        "project": "V10",
        "configuration_revision": CONFIG_REVISION,
        "observation_contract": "0.4-direct",
        "observation_profile": config.observation_profile,
        "action_contract": "0.4-range-calibrated",
        "action_profile": config.action_profile,
        "config_source": str(config_path.resolve()),
        "config_sha256": _file_sha256(config_path),
        "seeds": list(SEEDS),
        "checkpoint_range_seconds": [
            WARMUP_SECONDS,
            WARMUP_SECONDS + WARMUP_JITTER_SECONDS,
        ],
        "macro_horizon_seconds": MACRO_HORIZON_SECONDS,
        "patient_state": {
            "ability": 0.80,
            "engagement_level": 0.95,
            "attention_event_rate_level": 0.60,
        },
        "natural_event_hazard_during_audit": 0.0,
        "residual_grid": list(residual_grid),
        "event_minus_normal_best_delta_k": {
            "mean": float(np.mean(effects)),
            "pair_bootstrap_95_interval": interval,
            "negative_pair_fraction": float(np.mean(effects < 0.0)),
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "rows": rows,
        "evidence_boundary": (
            "This randomized simulator intervention tests time alignment and "
            "action-value direction. It is not real-patient safety evidence."
        ),
        "next_step": (
            "build a separate controlled-onset dataset supplement before actor fitting"
            if all(gates.values())
            else "stop before dataset supplementation or policy training"
        ),
    }
    output = ROOT / "reports" / "E1_CONTROLLED_GAZE_ONSET_VALUE_AUDIT.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps(report["event_minus_normal_best_delta_k"], indent=2))
    print(json.dumps(gates, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
