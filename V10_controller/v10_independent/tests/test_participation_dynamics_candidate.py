from __future__ import annotations

from dataclasses import replace

import numpy as np

from v10_candidates.participation_dynamics import (
    CandidateDelayedGazeEventTargetUncertainty,
    CandidateGazeEventTargetUncertaintyEnv,
    CandidateObservationOnlyGazeCoupling,
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import build_behavior_archetypes
from v10_env.config import V10EnvConfig


def _config() -> V10EnvConfig:
    base = V10EnvConfig.from_yaml("configs/v10_default.yaml")
    return replace(
        base,
        episode_seconds=5.0,
        gaze=replace(
            base.gaze,
            mode="legacy_measured_iid_v1",
            classification_window_seconds=0.04,
            natural_sigma_task_xy=(1.0e-9, 1.0e-9),
            natural_burst_probability_per_sample=0.0,
            fatigue_drift_linear_coeff=0.0,
        ),
    )


def _profile(name: str):
    return next(
        profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=2.0,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
        if profile.name == name
    )


def test_candidate_environment_forces_declared_gaze_lapse_before_motor_drop() -> None:
    env = CandidateParticipationDynamicsEnv(
        _config(),
        profile=_profile("single_lapse_then_persistent_low"),
        ability=0.8,
        seed=41,
    )
    _, info = env.reset(
        seed=41,
        options={"trajectory_period_seconds": 8.0, "initial_phase_rad": 0.0},
    )
    zero = np.zeros(env.action_contract.dimension, dtype=np.float32)
    onset_info = None
    history = []
    while env.time_seconds < 2.14:
        _, _, terminated, truncated, info = env.step(zero)
        assert not terminated and not truncated
        history.append((env.time_seconds, info))
        if info["gaze_deviation_event_onset"]:
            onset_info = info
    env.close()
    assert onset_info is not None
    assert onset_info["participation_state"] == "high"
    later = next(info for time, info in history if time >= 2.10)
    assert later["participation_state"] == "low"


def test_candidate_gaze_coupling_is_observation_only() -> None:
    coupling = CandidateObservationOnlyGazeCoupling()
    target = np.array([0.31, -0.18], dtype=np.float64)
    coupling.reset(initial_gaze_relative_error=0.12)
    state = coupling.step(
        gaze_relative_error=0.35,
        target_position_m=target,
        target_velocity_mps=np.array([0.02, 0.03], dtype=np.float64),
        trajectory_radius_m=0.08,
        dt_seconds=0.02,
        gaze_attention_state="deviated",
        gaze_event_onset=True,
    )
    assert state.extra_delay_seconds == 0.0
    assert state.activation == 0.0
    np.testing.assert_allclose(state.perceived_target_position_m, target)
    np.testing.assert_allclose(state.target_offset_xy_m, 0.0)
    np.testing.assert_allclose(state.patient_motor_disturbance_xy_n, 0.0)


def _gaze_event_coupling(*, delay_seconds: float = 0.08, seed: int = 3):
    return CandidateDelayedGazeEventTargetUncertainty(
        np.random.default_rng(seed),
        event_baseline_seconds=0.50,
        motor_expression_delay_seconds=delay_seconds,
        gaze_saturation_relative_error=0.22,
        motion_noise_std_radius_fraction=0.05,
        normal_noise_std_radius_fraction=0.04,
        motion_normal_correlation=0.35,
        noise_refresh_seconds=0.10,
        student_t_degrees_of_freedom=4.0,
        maximum_offset_radius_fraction=0.25,
    )


def _coupling_step(
    coupling: CandidateDelayedGazeEventTargetUncertainty,
    *,
    gaze_error: float,
    state: str,
    onset: bool = False,
):
    return coupling.step(
        gaze_relative_error=gaze_error,
        target_position_m=np.array([0.31, -0.18], dtype=np.float64),
        target_velocity_mps=np.array([0.02, 0.03], dtype=np.float64),
        trajectory_radius_m=0.08,
        dt_seconds=0.02,
        gaze_attention_state=state,
        gaze_event_onset=onset,
    )


def test_gaze_event_target_uncertainty_keeps_normal_gaze_mechanically_zero() -> None:
    coupling = _gaze_event_coupling()
    coupling.reset(initial_gaze_relative_error=0.02)
    target = np.array([0.31, -0.18], dtype=np.float64)
    for gaze_error in (0.04, 0.05, 0.03):
        result = _coupling_step(
            coupling, gaze_error=gaze_error, state="normal"
        )
        np.testing.assert_allclose(result.target_offset_xy_m, 0.0)
        np.testing.assert_allclose(result.perceived_target_position_m, target)
        np.testing.assert_allclose(result.patient_motor_disturbance_xy_n, 0.0)
        assert result.extra_delay_seconds == 0.0


def test_gaze_event_target_uncertainty_delays_without_direct_force() -> None:
    coupling = _gaze_event_coupling()
    coupling.reset(initial_gaze_relative_error=0.0)
    for _ in range(25):
        _coupling_step(coupling, gaze_error=0.05, state="normal")

    delayed = []
    for index in range(5):
        delayed.append(
            _coupling_step(
                coupling,
                gaze_error=0.45,
                state="deviated",
                onset=index == 0,
            )
        )
    for result in delayed[:4]:
        np.testing.assert_allclose(result.target_offset_xy_m, 0.0)
    expressed = delayed[4]
    assert np.linalg.norm(expressed.target_offset_xy_m) > 0.0
    np.testing.assert_allclose(expressed.patient_motor_disturbance_xy_n, 0.0)
    assert expressed.extra_delay_seconds == 0.0


def test_gaze_event_severity_scales_same_sampled_target_uncertainty() -> None:
    small_coupling = _gaze_event_coupling(delay_seconds=0.0, seed=19)
    large_coupling = _gaze_event_coupling(delay_seconds=0.0, seed=19)
    for coupling in (small_coupling, large_coupling):
        coupling.reset(initial_gaze_relative_error=0.05)
        _coupling_step(coupling, gaze_error=0.05, state="normal")
    small = _coupling_step(
        small_coupling, gaze_error=0.20, state="deviated", onset=True
    )
    large = _coupling_step(
        large_coupling, gaze_error=0.40, state="deviated", onset=True
    )
    assert 0.0 < np.linalg.norm(small.target_offset_xy_m)
    assert np.linalg.norm(small.target_offset_xy_m) < np.linalg.norm(
        large.target_offset_xy_m
    )


def test_gaze_event_target_uncertainty_is_not_tied_to_gaze_direction() -> None:
    offsets = []
    for seed in range(200):
        coupling = _gaze_event_coupling(delay_seconds=0.0, seed=seed)
        coupling.reset(initial_gaze_relative_error=0.05)
        _coupling_step(coupling, gaze_error=0.05, state="normal")
        result = _coupling_step(
            coupling, gaze_error=0.45, state="deviated", onset=True
        )
        offsets.append(result.target_offset_xy_m)
        assert np.linalg.norm(result.target_offset_xy_m) <= 0.020 + 1e-12
    offsets = np.asarray(offsets)
    assert np.all(np.abs(np.mean(offsets, axis=0)) < 0.001)
    assert np.all(np.std(offsets, axis=0) > 0.001)
    assert np.any(offsets[:, 0] > 0.0) and np.any(offsets[:, 0] < 0.0)
    assert np.any(offsets[:, 1] > 0.0) and np.any(offsets[:, 1] < 0.0)


def test_gaze_event_candidate_matches_observation_only_until_delayed_expression() -> None:
    config = _config()
    profile = _profile("single_lapse_then_persistent_low")
    common = dict(
        config=config,
        profile=profile,
        ability=0.8,
        low_participation_recruitment_fraction=0.5,
        seed=211,
    )
    observation_only = CandidateParticipationDynamicsEnv(**common)
    gaze_event = CandidateGazeEventTargetUncertaintyEnv(**common)
    options = {
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": 0.0,
        "initial_joint_offset_rad": [0.01, -0.01],
    }
    observation_only.reset(seed=211, options=options)
    gaze_event.reset(seed=211, options=options)
    zero = np.zeros(1, dtype=np.float32)
    first_expression_time = None
    while gaze_event.time_seconds < 2.30 - 1e-12:
        obs_reference, _, _, _, info_reference = observation_only.step(zero)
        obs_gaze_event, _, _, _, info_gaze_event = gaze_event.step(zero)
        offset = np.asarray(info_gaze_event["gaze_motor_target_offset_xy_m"])
        if first_expression_time is None and np.linalg.norm(offset) > 1e-12:
            first_expression_time = float(info_gaze_event["time_seconds"])
        if first_expression_time is None:
            np.testing.assert_allclose(obs_gaze_event, obs_reference, atol=1e-12)
            np.testing.assert_allclose(
                info_gaze_event["endpoint_position_m"],
                info_reference["endpoint_position_m"],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                info_gaze_event["endpoint_velocity_mps"],
                info_reference["endpoint_velocity_mps"],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                info_gaze_event["patient_active_joint_torque_n_m"],
                info_reference["patient_active_joint_torque_n_m"],
                atol=1e-12,
            )
        np.testing.assert_allclose(
            info_gaze_event["gaze_motor_patient_disturbance_xy_n"], 0.0
        )
        assert info_gaze_event["gaze_motor_extra_delay_seconds"] == 0.0
    observation_only.close()
    gaze_event.close()
    assert first_expression_time is not None
    assert first_expression_time >= 2.08 - 1e-12


def test_gaze_recovery_does_not_change_mechanics_before_motor_expression() -> None:
    config = _config()
    zero = np.zeros(1, dtype=np.float32)
    histories = {}
    for name in (
        "single_lapse_then_recovery",
        "single_lapse_then_persistent_low",
    ):
        env = CandidateParticipationDynamicsEnv(
            config,
            profile=_profile(name),
            ability=0.5,
            low_participation_recruitment_fraction=0.5,
            seed=83,
        )
        env.reset(
            seed=83,
            options={
                "trajectory_period_seconds": 8.0,
                "initial_phase_rad": 0.0,
                "initial_joint_offset_rad": [0.01, -0.01],
            },
        )
        rows = {}
        while env.time_seconds < 3.08 - 1e-12:
            _, _, terminated, truncated, info = env.step(zero)
            assert not terminated and not truncated
            if info["time_seconds"] >= 3.0 - 1e-12:
                rows[round(float(info["time_seconds"]), 2)] = {
                    "gaze": info["gaze_attention_state"],
                    "position": np.asarray(info["endpoint_position_m"]),
                    "velocity": np.asarray(info["endpoint_velocity_mps"]),
                    "torque": np.asarray(
                        info["patient_active_joint_torque_n_m"]
                    ),
                }
        histories[name] = rows
        env.close()

    recovery = histories["single_lapse_then_recovery"]
    persistent = histories["single_lapse_then_persistent_low"]
    assert any(
        recovery[time]["gaze"] != persistent[time]["gaze"]
        for time in recovery
    )
    for time in recovery:
        np.testing.assert_allclose(
            recovery[time]["position"], persistent[time]["position"], atol=1e-12
        )
        np.testing.assert_allclose(
            recovery[time]["velocity"], persistent[time]["velocity"], atol=1e-12
        )
        np.testing.assert_allclose(
            recovery[time]["torque"], persistent[time]["torque"], atol=1e-12
        )


def test_persistent_profile_gaze_cannot_recover_from_mechanical_inputs() -> None:
    base = V10EnvConfig.from_yaml("configs/v10_default.yaml")
    config = replace(base, episode_seconds=6.0)
    env = CandidateParticipationDynamicsEnv(
        config,
        profile=_profile("single_lapse_then_persistent_low"),
        ability=0.8,
        low_participation_recruitment_fraction=0.75,
        seed=127,
    )
    env.reset(
        seed=127,
        options={
            "trajectory_period_seconds": 8.0,
            "initial_phase_rad": 0.0,
            "initial_joint_offset_rad": [0.01, -0.01],
        },
    )
    zero = np.zeros(1, dtype=np.float32)
    while env.time_seconds < 5.0:
        _, _, terminated, truncated, info = env.step(zero)
        assert not terminated and not truncated
    assert info["gaze_attention_state"] == "mild"
    assert info["participation_state"] == "low"
    assert info["gaze_recovery_clock_multiplier"] == 1.0
    assert info["gaze_patient_support_replacement_fraction"] == 0.0
    env.close()


def test_candidate_can_hold_motor_participation_high_during_gaze_lapse() -> None:
    env = CandidateParticipationDynamicsEnv(
        _config(),
        profile=_profile("single_lapse_then_persistent_low"),
        motor_profile=_profile("stable_high_participation"),
        ability=0.8,
        low_participation_recruitment_fraction=0.5,
        seed=131,
    )
    env.reset(
        seed=131,
        options={"trajectory_period_seconds": 8.0, "initial_phase_rad": 0.0},
    )
    zero = np.zeros(1, dtype=np.float32)
    while env.time_seconds < 2.30:
        _, _, terminated, truncated, info = env.step(zero)
        assert not terminated and not truncated
    assert info["gaze_attention_state"] == "mild"
    assert info["participation_state"] == "high"
    env.close()


def test_recovery_and_persistent_profiles_diverge_without_action_causing_branch() -> None:
    config = _config()
    zero = np.zeros(1, dtype=np.float32)
    final_engagement = {}
    for name in (
        "single_lapse_then_recovery",
        "single_lapse_then_persistent_low",
    ):
        env = CandidateParticipationDynamicsEnv(
            config,
            profile=_profile(name),
            ability=0.8,
            seed=73,
        )
        env.reset(
            seed=73,
            options={"trajectory_period_seconds": 8.0, "initial_phase_rad": 0.0},
        )
        while env.time_seconds < 3.14:
            _, _, terminated, truncated, info = env.step(zero)
            assert not terminated and not truncated
        final_engagement[name] = info["participation_state"]
        env.close()
    assert final_engagement["single_lapse_then_recovery"] == "high"
    assert final_engagement["single_lapse_then_persistent_low"] == "low"


def test_active_patient_torque_is_not_directly_commanded_by_robot_action() -> None:
    config = _config()
    profile = _profile("stable_high_participation")
    env = CandidateParticipationDynamicsEnv(
        config,
        profile=profile,
        ability=0.8,
        seed=99,
    )
    env.reset(
        seed=99,
        options={"trajectory_period_seconds": 8.0, "initial_phase_rad": 0.0},
    )
    # Clone before applying different actions. The current active command is
    # computed from the same goal state; robot action may affect only later state.
    import copy

    low = copy.deepcopy(env)
    high = copy.deepcopy(env)
    low_action = low.action_contract.residual_to_normalized([-0.8]).astype(np.float32)
    high_action = high.action_contract.residual_to_normalized([1.0]).astype(np.float32)
    _, _, _, _, low_info = low.step(low_action)
    _, _, _, _, high_info = high.step(high_action)
    np.testing.assert_allclose(
        low_info["patient_active_joint_torque_n_m"],
        high_info["patient_active_joint_torque_n_m"],
        atol=1e-12,
    )
    low.close()
    high.close()
    env.close()


def test_partial_low_recruitment_preserves_binary_state_without_zeroing_force() -> None:
    env = CandidateParticipationDynamicsEnv(
        _config(),
        profile=_profile("single_lapse_then_persistent_low"),
        ability=0.8,
        low_participation_recruitment_fraction=0.5,
        seed=107,
    )
    env.reset(
        seed=107,
        options={
            "trajectory_period_seconds": 8.0,
            "initial_phase_rad": 0.0,
            "initial_joint_offset_rad": [0.01, -0.01],
        },
    )
    zero = np.zeros(1, dtype=np.float32)
    while env.time_seconds < 2.14:
        _, _, terminated, truncated, info = env.step(zero)
        assert not terminated and not truncated
    assert info["participation_state"] == "low"
    assert np.linalg.norm(info["patient_active_joint_torque_n_m"]) > 0.0
    env.close()
