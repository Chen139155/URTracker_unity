from dataclasses import replace

import numpy as np

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_env.gaze_motor import (
    GazeConditionedMotorCoupling,
    GazeMotorConfig,
)


def _event_step(
    coupling: GazeConditionedMotorCoupling,
    gaze_error: float,
):
    return coupling.step(
        gaze_relative_error=gaze_error,
        target_position_m=np.array([0.4, -0.2]),
        target_velocity_mps=np.array([0.05, 0.0]),
        trajectory_radius_m=0.08,
        dt_seconds=0.02,
    )


def test_high_gaze_history_increases_delay_and_then_recovers() -> None:
    coupling = GazeConditionedMotorCoupling(
        np.random.default_rng(7),
        config=GazeMotorConfig(mode="legacy_perceived_target_v1"),
    )
    coupling.reset(initial_gaze_relative_error=0.18)
    target = np.array([0.4, -0.2])
    velocity = np.array([0.0, 0.05])
    low = None
    high = None
    for _ in range(150):
        low = coupling.step(
            gaze_relative_error=0.10,
            target_position_m=target,
            target_velocity_mps=velocity,
            trajectory_radius_m=0.08,
            dt_seconds=0.02,
        )
    for _ in range(100):
        high = coupling.step(
            gaze_relative_error=0.40,
            target_position_m=target,
            target_velocity_mps=velocity,
            trajectory_radius_m=0.08,
            dt_seconds=0.02,
        )
    assert low is not None and high is not None
    assert low.extra_delay_seconds == 0.0
    assert high.extra_delay_seconds > 0.07
    recovered = high
    for _ in range(150):
        recovered = coupling.step(
            gaze_relative_error=0.10,
            target_position_m=target,
            target_velocity_mps=velocity,
            trajectory_radius_m=0.08,
            dt_seconds=0.02,
        )
    assert recovered.extra_delay_seconds < 0.005


def test_visual_motor_noise_is_zero_mean_and_not_one_directional() -> None:
    cfg = GazeMotorConfig(
        mode="legacy_perceived_target_v1",
        gaze_history_seconds=0.01,
        gaze_low_reference_relative_error=0.0,
        gaze_saturation_relative_error=0.01,
        noise_refresh_seconds=0.02,
    )
    coupling = GazeConditionedMotorCoupling(
        np.random.default_rng(8), config=cfg
    )
    coupling.reset(initial_gaze_relative_error=0.5)
    offsets = []
    for _ in range(30000):
        state = coupling.step(
            gaze_relative_error=0.5,
            target_position_m=np.array([0.4, -0.2]),
            target_velocity_mps=np.array([0.05, 0.0]),
            trajectory_radius_m=0.08,
            dt_seconds=0.02,
        )
        offsets.append(state.target_offset_motion_normal_m)
    offsets = np.asarray(offsets)
    np.testing.assert_allclose(np.mean(offsets, axis=0), 0.0, atol=1.5e-4)
    positive_fraction = np.mean(offsets > 0.0, axis=0)
    np.testing.assert_allclose(positive_fraction, 0.5, atol=0.025)
    assert np.std(offsets[:, 0]) > np.std(offsets[:, 1])


def test_disabled_coupling_consumes_the_same_random_stream() -> None:
    enabled_rng = np.random.default_rng(9)
    disabled_rng = np.random.default_rng(9)
    legacy_config = GazeMotorConfig(mode="legacy_perceived_target_v1")
    enabled = GazeConditionedMotorCoupling(
        enabled_rng,
        config=legacy_config,
    )
    disabled = GazeConditionedMotorCoupling(
        disabled_rng,
        config=replace(legacy_config, enabled=False),
    )
    enabled.reset(initial_gaze_relative_error=0.3)
    disabled.reset(initial_gaze_relative_error=0.3)
    for _ in range(20):
        enabled.step(
            gaze_relative_error=0.3,
            target_position_m=np.array([0.4, -0.2]),
            target_velocity_mps=np.array([0.05, 0.0]),
            trajectory_radius_m=0.08,
            dt_seconds=0.02,
        )
        state = disabled.step(
            gaze_relative_error=0.3,
            target_position_m=np.array([0.4, -0.2]),
            target_velocity_mps=np.array([0.05, 0.0]),
            trajectory_radius_m=0.08,
            dt_seconds=0.02,
        )
        np.testing.assert_allclose(state.target_offset_xy_m, 0.0)
    assert enabled_rng.random() == disabled_rng.random()


def test_delay_and_target_uncertainty_can_be_identified_separately() -> None:
    target = np.array([0.4, -0.2])
    velocity = np.array([0.05, 0.0])
    common = {
        "mode": "legacy_perceived_target_v1",
        "gaze_history_seconds": 0.01,
        "gaze_low_reference_relative_error": 0.0,
        "gaze_saturation_relative_error": 0.01,
    }
    delay_only = GazeConditionedMotorCoupling(
        np.random.default_rng(10),
        config=GazeMotorConfig(
            **common,
            maximum_extra_delay_seconds=0.08,
            motion_noise_std_radius_fraction=0.0,
            normal_noise_std_radius_fraction=0.0,
        ),
    )
    motion_only = GazeConditionedMotorCoupling(
        np.random.default_rng(10),
        config=GazeMotorConfig(
            **common,
            maximum_extra_delay_seconds=0.0,
            motion_noise_std_radius_fraction=0.05,
            normal_noise_std_radius_fraction=0.0,
        ),
    )
    delay_only.reset(initial_gaze_relative_error=0.5)
    motion_only.reset(initial_gaze_relative_error=0.5)
    delayed = delay_only.step(
        gaze_relative_error=0.5,
        target_position_m=target,
        target_velocity_mps=velocity,
        trajectory_radius_m=0.08,
        dt_seconds=0.02,
    )
    perturbed = motion_only.step(
        gaze_relative_error=0.5,
        target_position_m=target,
        target_velocity_mps=velocity,
        trajectory_radius_m=0.08,
        dt_seconds=0.02,
    )
    assert delayed.extra_delay_seconds == 0.08
    np.testing.assert_allclose(delayed.target_offset_xy_m, 0.0)
    assert perturbed.extra_delay_seconds == 0.0
    assert perturbed.target_offset_motion_normal_m[1] == 0.0


def test_steady_well_controlled_gaze_does_not_trigger_motor_event() -> None:
    coupling = GazeConditionedMotorCoupling(
        np.random.default_rng(11),
        config=GazeMotorConfig(
            mode="binary_event_delay_v1",
            motor_disturbance_std_n=1.0,
        ),
    )
    coupling.reset(initial_gaze_relative_error=0.10)
    state = None
    for _ in range(100):
        state = _event_step(coupling, 0.10)
    assert state is not None
    assert state.gaze_increment_relative_error == 0.0
    assert state.event_activation == 0.0
    np.testing.assert_allclose(state.patient_motor_disturbance_xy_n, 0.0)


def test_stateful_gaze_delay_applies_throughout_deviation_without_force() -> None:
    coupling = GazeConditionedMotorCoupling(
        np.random.default_rng(111),
        config=GazeMotorConfig(
            mode="gaze_state_delay_v2",
            event_reaction_delay_seconds=0.08,
            motor_disturbance_std_n=10.0,
        ),
    )
    coupling.reset(initial_gaze_relative_error=0.10)
    target = np.array([0.4, -0.2])
    common = {
        "target_position_m": target,
        "target_velocity_mps": np.array([0.05, 0.0]),
        "trajectory_radius_m": 0.08,
        "dt_seconds": 0.02,
    }
    normal = coupling.step(
        gaze_relative_error=0.10,
        gaze_attention_state="normal",
        **common,
    )
    onset = coupling.step(
        gaze_relative_error=0.45,
        gaze_attention_state="deviated",
        gaze_event_onset=True,
        **common,
    )
    continuing = coupling.step(
        gaze_relative_error=0.30,
        gaze_attention_state="deviated",
        **common,
    )
    recovered = coupling.step(
        gaze_relative_error=0.12,
        gaze_attention_state="normal",
        **common,
    )

    assert normal.extra_delay_seconds == 0.0
    assert onset.extra_delay_seconds == 0.08
    assert continuing.extra_delay_seconds == 0.08
    assert recovered.extra_delay_seconds == 0.0
    assert onset.instantaneous_event_activation == 1.0
    assert continuing.instantaneous_event_activation == 0.0
    for state in (normal, onset, continuing, recovered):
        np.testing.assert_allclose(state.perceived_target_position_m, target)
        np.testing.assert_allclose(
            state.patient_motor_disturbance_xy_n,
            0.0,
        )


def test_active_graded_visual_target_maps_each_grade_to_its_response() -> None:
    coupling = GazeConditionedMotorCoupling(
        np.random.default_rng(112),
        config=GazeMotorConfig(mode="graded_visual_target_v1"),
    )
    coupling.reset(initial_gaze_relative_error=0.10)
    common = {
        "target_position_m": np.array([0.4, -0.2]),
        "target_velocity_mps": np.array([0.05, 0.0]),
        "trajectory_radius_m": 0.08,
        "dt_seconds": 0.02,
    }
    normal = coupling.step(
        gaze_relative_error=0.10,
        gaze_attention_state="normal",
        **common,
    )
    mild = None
    for index in range(100):
        mild = coupling.step(
            gaze_relative_error=0.50,
            gaze_attention_state="mild",
            gaze_event_onset=index == 0,
            **common,
        )
    assert mild is not None
    mild_offset = mild.target_offset_motion_normal_m.copy()
    severe = None
    for _ in range(100):
        severe = coupling.step(
            gaze_relative_error=1.20,
            gaze_attention_state="severe",
            **common,
        )
    assert severe is not None
    severe_offset = severe.target_offset_motion_normal_m.copy()

    np.testing.assert_allclose(normal.target_offset_xy_m, 0.0)
    assert np.linalg.norm(mild_offset) > 0.0
    assert np.linalg.norm(severe_offset) > np.linalg.norm(mild_offset)
    assert float(np.dot(mild_offset, severe_offset)) > 0.0
    assert normal.extra_delay_seconds == 0.0
    assert mild.extra_delay_seconds == 0.0
    assert severe.extra_delay_seconds == 0.0
    np.testing.assert_allclose(severe.patient_motor_disturbance_xy_n, 0.0)


def test_binary_gaze_event_has_fixed_magnitude_and_duration() -> None:
    def response(event_gaze_error: float):
        coupling = GazeConditionedMotorCoupling(
            np.random.default_rng(12),
            config=GazeMotorConfig(
                mode="binary_event_delay_v1",
                event_reaction_delay_seconds=0.08,
                motor_disturbance_std_n=1.0,
            ),
        )
        coupling.reset(initial_gaze_relative_error=0.10)
        for _ in range(30):
            _event_step(coupling, 0.10)
        state = None
        for _ in range(5):
            state = _event_step(coupling, event_gaze_error)
        assert state is not None
        return coupling, state

    medium_coupling, medium = response(0.30)
    _, large = response(0.50)
    assert 0.0 < medium.gaze_increment_relative_error < large.gaze_increment_relative_error
    assert medium.instantaneous_event_activation == 1.0
    assert medium.event_activation == large.event_activation == 1.0
    assert large.event_activation == 1.0
    assert medium.extra_delay_seconds == large.extra_delay_seconds == 0.08
    np.testing.assert_allclose(medium.patient_motor_disturbance_xy_n, 0.0)
    np.testing.assert_allclose(large.patient_motor_disturbance_xy_n, 0.0)

    active = [_event_step(medium_coupling, 0.10) for _ in range(24)]
    assert all(state.event_activation == 1.0 for state in active)
    recovered = _event_step(medium_coupling, 0.10)
    assert recovered.event_activation == 0.0
    assert recovered.extra_delay_seconds == 0.0


def test_binary_gaze_event_requires_data_defined_increment_threshold() -> None:
    coupling = GazeConditionedMotorCoupling(
        np.random.default_rng(13),
        config=GazeMotorConfig(
            mode="binary_event_delay_v1",
            event_reaction_delay_seconds=0.04,
        ),
    )
    coupling.reset(initial_gaze_relative_error=0.10)
    for _ in range(30):
        _event_step(coupling, 0.10)
    subthreshold = None
    for _ in range(5):
        subthreshold = _event_step(coupling, 0.20)
    assert subthreshold is not None
    assert subthreshold.gaze_increment_relative_error < 0.10312053719971924
    assert subthreshold.event_activation == 0.0
    assert subthreshold.extra_delay_seconds == 0.0


def test_environment_uses_identical_gaze_stream_for_coupling_ablation() -> None:
    base = V10EnvConfig(
        episode_seconds=3.0,
        visual_motor=GazeMotorConfig(
            mode="legacy_perceived_target_v1",
            gaze_low_reference_relative_error=0.0,
            gaze_saturation_relative_error=0.05,
        ),
    )
    enabled = V10AssistEnv(base, seed=12)
    disabled = V10AssistEnv(
        replace(
            base,
            visual_motor=replace(base.visual_motor, enabled=False),
        ),
        seed=12,
    )
    options = {
        "ability": 0.8,
        "engagement_level": 0.8,
        "attention_level": 0.5,
        "trajectory_period_seconds": 10.0,
        "initial_phase_rad": 0.0,
        "initial_joint_offset_rad": [0.001, -0.001],
    }
    enabled.reset(seed=12, options=options)
    disabled.reset(seed=12, options=options)
    gaze_enabled = []
    gaze_disabled = []
    position_difference = []
    action = np.zeros(enabled.action_space.shape, dtype=np.float32)
    for _ in range(150):
        _, _, _, _, enabled_info = enabled.step(action)
        _, _, _, _, disabled_info = disabled.step(action)
        gaze_enabled.append(enabled_info["gaze_motor_input_relative_error"])
        gaze_disabled.append(disabled_info["gaze_motor_input_relative_error"])
        position_difference.append(
            np.linalg.norm(
                enabled_info["endpoint_position_m"]
                - disabled_info["endpoint_position_m"]
            )
        )
    np.testing.assert_array_equal(gaze_enabled, gaze_disabled)
    assert max(position_difference) > 1e-5
