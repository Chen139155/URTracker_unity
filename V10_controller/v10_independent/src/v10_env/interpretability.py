"""Audits that every simulation component has a declared causal role."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from v10_bridge.action_contract import ActionContract, ImpedanceParameters

from .config import DisturbanceConfig, V10EnvConfig
from .env import V10AssistEnv
from .impedance import compute_impedance_wrench


@dataclass(frozen=True)
class ComponentRecord:
    name: str
    meaning: str
    source: str
    causal_effect: str
    validation: str
    status: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def component_inventory() -> tuple[ComponentRecord, ...]:
    """Return the declared role and current evidence state of each component."""

    return (
        ComponentRecord(
            "circular_target_trajectory",
            "The visual and movement target followed by the patient and robot.",
            "Trajectory radius and period declared in the task protocol.",
            "Provides target position, velocity, and acceleration.",
            "Check analytic derivatives and task-scale consistency.",
            "retain",
        ),
        ComponentRecord(
            "planar_two_link_arm",
            "Shoulder-elbow dynamics of the simulated upper limb.",
            "Declared segment parameters and rigid-body equations.",
            "Maps joint torques to endpoint motion.",
            "Energy, finite-state, and paired-force response tests.",
            "retain_requires_parameter_provenance",
        ),
        ComponentRecord(
            "patient_active_torque",
            "Voluntary torque used to follow the target.",
            "Ability, engagement, delayed target error, and motor noise.",
            "Drives the endpoint in addition to robot assistance.",
            "One-factor ability and engagement response tests.",
            "retain_requires_calibration",
        ),
        ComponentRecord(
            "patient_passive_torque",
            "Passive stiffness and damping around the reset posture.",
            "Linear joint impedance with declared torque limits.",
            "Creates resistance even without voluntary effort.",
            "Zero-engagement displacement and velocity tests.",
            "retain_requires_calibration",
        ),
        ComponentRecord(
            "attention_state",
            "Latent task attention shared by gaze quality and motor timing/noise.",
            "Mean-reverting process with declared distraction events.",
            "Changes gaze deviation, reaction delay, and motor noise only.",
            "Time-alignment and paired-physics gaze ablation.",
            "retain_requires_data_validation",
        ),
        ComponentRecord(
            "engagement_state",
            "Voluntary recruitment fraction independent of motor ability.",
            "Mean-reverting process with declared participation lapses.",
            "Scales active patient torque but not passive mechanics.",
            "One-factor engagement sweep at fixed ability and attention.",
            "retain_requires_calibration",
        ),
        ComponentRecord(
            "gaze_generator",
            "Gaze-target deviation in Unity task coordinates.",
            "Distributional quantities fitted from 64 eye-tracking records.",
            "Supplies the gaze observation without adding mechanical force.",
            "Distribution fit, temporal alignment, and observation ablation.",
            "retain_requires_temporal_validation",
        ),
        ComponentRecord(
            "random_external_disturbance",
            "Unmeasured load applied to the simulated plant.",
            "Declared random magnitude, duration, and trigger probability.",
            "Perturbs motion but is separate from patient interaction force.",
            "Robustness-only paired runs with the disturbance disabled/enabled.",
            "robustness_only_disabled_in_main_training",
        ),
        ComponentRecord(
            "controlled_interaction_force",
            "Known task-relative force injected at the patient interface.",
            "Explicit evaluation option, never sampled implicitly.",
            "Changes dynamics and appears in the force-sensor observation.",
            "Four signed direction tests.",
            "diagnostic_only",
        ),
        ComponentRecord(
            "cartesian_stiffness",
            "Position-error contribution to robot endpoint force.",
            "Reference stiffness multiplied by a bounded residual.",
            "Scales only the position term of the impedance equation.",
            "Independent direct and closed-loop K response audit.",
            "retain_development_scale_validated",
        ),
        ComponentRecord(
            "cartesian_damping",
            "Velocity-error contribution to robot endpoint force.",
            "Reference damping multiplied by a bounded residual.",
            "Scales only the damping term of the impedance equation.",
            "Independent direct and closed-loop D response audit.",
            "retain_physical_ratio_validated",
        ),
        ComponentRecord(
            "equivalent_inertia",
            "Acceleration-error contribution to robot endpoint force.",
            "Reference inertia multiplied by a bounded residual.",
            "Scales only the inertia term when acceleration is valid.",
            "Independent direct and closed-loop M response audit.",
            "retain_residual_effect_validated",
        ),
        ComponentRecord(
            "mechanical_assistance_need_score",
            "Derived summary of tracking and force evidence.",
            "Weighted combination of normalized hand-designed quantities.",
            "Used for mechanical-state diagnostics and legacy V3/V4 observations.",
            "Confirm absence from direct observations and reward inputs.",
            "diagnostic_and_legacy_only",
        ),
        ComponentRecord(
            "assistance_gap_score",
            "Need score minus normalized executed robot support.",
            "Hand-designed V4 diagnostic quantity.",
            "Feeds only legacy V4 observations and the failed rule concept.",
            "Historical V4 mechanism result already showed failure.",
            "legacy_observation_only",
        ),
        ComponentRecord(
            "tracking_reward",
            "Penalty for trajectory error inside and outside the tolerance.",
            "Physical trajectory tolerance and normalized excess error.",
            "Encourages completion while preserving continuous error evidence.",
            "Reward landscape and matched-controller tracking tests.",
            "retain_requires_weight_calibration",
        ),
        ComponentRecord(
            "robot_contribution_reward",
            "Penalty on executed robot endpoint force.",
            "Measured command force normalized by a declared force scale.",
            "Discourages unnecessary robot contribution.",
            "Reward decomposition and fixed-controller comparison.",
            "retain_requires_weight_calibration",
        ),
        ComponentRecord(
            "action_smoothness_reward",
            "Penalty on consecutive residual changes.",
            "L1 change of the bounded physical residual action.",
            "Discourages rapid impedance switching.",
            "Step-action and zero-change unit tests.",
            "retain",
        ),
        ComponentRecord(
            "action_saturation_reward",
            "Penalty for sustained actions near a declared residual bound.",
            "Continuous boundary-excess measure above 80% of action range.",
            "Discourages reliance on action limits.",
            "Boundary sweep and checkpoint saturation report.",
            "retain_requires_threshold_rationale",
        ),
    )


def direct_impedance_response_audit(config: V10EnvConfig) -> dict[str, Any]:
    """Isolate K, D, and M under physically declared canonical errors."""

    contract = ActionContract("kdm_experimental_v1")
    base = ImpedanceParameters(
        k=np.full(2, config.base_k_n_per_m),
        d=np.full(2, config.base_d_n_s_per_m),
        m=np.full(2, config.base_m_kg),
    )
    acceleration_error = config.trajectory.radius_m * (
        2.0 * np.pi / min(config.trajectory.training_period_range_seconds)
    ) ** 2
    states = {
        "target_position_m": [0.02, 0.0],
        "endpoint_position_m": [0.0, 0.0],
        "target_velocity_mps": [config.observation_scales.e_rate_mps, 0.0],
        "endpoint_velocity_mps": [0.0, 0.0],
        "target_acceleration_mps2": [acceleration_error, 0.0],
        "endpoint_acceleration_mps2": [0.0, 0.0],
        "include_inertia": True,
    }
    parameter_index = {"K": 0, "D": 1, "M": 2}
    term_name = {
        "K": "position_term_n",
        "D": "damping_term_n",
        "M": "inertia_term_n",
    }
    rows: dict[str, list[dict[str, float | str]]] = {}
    checks: dict[str, bool] = {}
    for label, index in parameter_index.items():
        action_name = contract.order[index]
        low, high = contract.bounds[action_name]
        magnitudes: list[float] = []
        rows[label] = []
        for level, residual_value in (
            ("low", low),
            ("nominal", 0.0),
            ("high", high),
        ):
            residual = np.zeros(3, dtype=np.float64)
            residual[index] = residual_value
            parameters = contract.map_to_parameters(residual, base)
            wrench = compute_impedance_wrench(parameters=parameters, **states)
            magnitude = float(
                np.linalg.norm(getattr(wrench, term_name[label]))
            )
            magnitudes.append(magnitude)
            rows[label].append(
                {
                    "level": level,
                    "residual": float(residual_value),
                    "term_magnitude_n": magnitude,
                }
            )
        checks[f"{label}_term_increases_with_parameter"] = bool(
            magnitudes[0] < magnitudes[1] < magnitudes[2]
        )
    return {
        "canonical_inputs": {
            "position_error_m": 0.02,
            "velocity_error_mps": config.observation_scales.e_rate_mps,
            "acceleration_error_mps2": float(acceleration_error),
        },
        "rows": rows,
        "checks": checks,
        "passed": all(checks.values()),
    }


def closed_loop_impedance_response_audit(
    config: V10EnvConfig,
    *,
    seed: int = 701,
) -> dict[str, Any]:
    """Run paired short rollouts where only one impedance residual changes."""

    audit_config = replace(
        config,
        action_profile="kdm_experimental_v1",
        episode_seconds=2.0,
        axis_force_limit_n=100.0,
        disturbance=DisturbanceConfig(
            trigger_probability_per_step=0.0,
            duration_steps=config.disturbance.duration_steps,
            force_min_n=config.disturbance.force_min_n,
            force_max_n=config.disturbance.force_max_n,
        ),
    )
    prototype = V10AssistEnv(audit_config, seed=seed)
    contract = prototype.action_contract
    options = {
        "ability": 0.5,
        "engagement_level": 0.7,
        "attention_level": 0.6,
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": 0.4,
    }
    term_field = {
        "K": "robot_position_force_n",
        "D": "robot_damping_force_n",
        "M": "robot_inertia_force_n",
    }
    parameter_index = {"K": 0, "D": 1, "M": 2}
    rows: dict[str, list[dict[str, Any]]] = {}
    checks: dict[str, bool] = {}
    for label, index in parameter_index.items():
        action_name = contract.order[index]
        low, high = contract.bounds[action_name]
        rows[label] = []
        endpoints: list[np.ndarray] = []
        term_series_by_level: list[np.ndarray] = []
        for level, residual_value in (
            ("low", low),
            ("nominal", 0.0),
            ("high", high),
        ):
            residual = np.zeros(3, dtype=np.float64)
            residual[index] = residual_value
            normalized_action = contract.residual_to_normalized(residual)
            env = V10AssistEnv(audit_config, seed=seed)
            env.reset(seed=seed, options=options)
            errors: list[float] = []
            robot_forces: list[float] = []
            component_forces: list[float] = []
            final_info: dict[str, Any] = {}
            for _ in range(audit_config.max_steps):
                _, _, terminated, truncated, final_info = env.step(
                    normalized_action.astype(np.float32)
                )
                errors.append(float(final_info["raw_observation"]["e_current_m"]))
                robot_forces.append(
                    float(np.linalg.norm(final_info["robot_command_force_n"]))
                )
                component_forces.append(
                    float(np.linalg.norm(final_info[term_field[label]]))
                )
                if terminated or truncated:
                    break
            endpoint = np.asarray(final_info["endpoint_position_m"])
            endpoints.append(endpoint)
            term_series_by_level.append(np.asarray(component_forces))
            rows[label].append(
                {
                    "level": level,
                    "residual": float(residual_value),
                    "mean_error_m": float(np.mean(errors)),
                    "mean_robot_force_n": float(np.mean(robot_forces)),
                    "mean_component_force_n": float(np.mean(component_forces)),
                    "final_endpoint_m": endpoint.tolist(),
                    "numerical_failure": bool(terminated),
                }
            )
        checks[f"{label}_changes_closed_loop_force"] = bool(
            not np.allclose(term_series_by_level[0], term_series_by_level[2])
        )
        checks[f"{label}_changes_closed_loop_transition"] = bool(
            not np.allclose(endpoints[0], endpoints[2])
        )
    return {
        "seed": seed,
        "options": options,
        "audit_only_changes": {
            "episode_seconds": audit_config.episode_seconds,
            "axis_force_limit_n": audit_config.axis_force_limit_n,
            "random_external_disturbance_enabled": False,
        },
        "rows": rows,
        "checks": checks,
        "passed": all(checks.values()),
    }
