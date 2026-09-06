from dataclasses import replace

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from v10_env.config import DisturbanceConfig, V10EnvConfig
from v10_env.env import V10AssistEnv


def _short_config(profile: str = "multimodal_v1") -> V10EnvConfig:
    return V10EnvConfig(
        episode_seconds=1.0,
        observation_profile=profile,
    )


def test_environment_passes_sb3_contract() -> None:
    env = V10AssistEnv(_short_config(), seed=7)
    check_env(env, warn=True)


def test_environment_rollout_is_finite_and_logs_physical_outputs() -> None:
    env = V10AssistEnv(_short_config(), seed=11)
    observation, info = env.reset(seed=11, options={"ability": 0.7})
    assert observation.shape == (9,)
    total_reward = 0.0
    final_info = info
    for _ in range(50):
        observation, reward, terminated, truncated, final_info = env.step(
            np.array([0.0, 0.0], dtype=np.float32)
        )
        total_reward += reward
        assert np.all(np.isfinite(observation))
        assert np.isfinite(reward)
        if terminated or truncated:
            break
    assert truncated and not terminated
    assert np.isfinite(total_reward)
    for field in (
        "robot_command_force_n",
        "robot_pre_limit_force_n",
        "interaction_force_n",
        "participation_state",
        "patient_recruitment_fraction",
        "patient_relative_task_demand",
        "task_direction_unit_xy",
        "task_direction_endpoint_speed_mps",
        "patient_active_task_force_signed_n",
        "robot_task_force_signed_n",
        "patient_active_task_support_n",
        "robot_instantaneous_task_support_n",
        "patient_active_support_share",
        "patient_active_task_power_w",
        "robot_task_power_w",
        "policy_k",
        "applied_k",
        "patient_support_share",
        "patient_contribution_adequate",
        "mechanical_state_qualified",
        "plant_endpoint_acceleration_mps2",
        "gaze_error_xy_task",
        "gaze_radial_error_task",
        "gaze_relative_error",
        "gaze_source_sequence_index",
        "gaze_source_start_index",
        "gaze_source_sample_index",
    ):
        assert field in final_info
    np.testing.assert_allclose(
        np.linalg.norm(final_info["gaze_error_xy_task"]),
        final_info["gaze_radial_error_task"],
    )


def test_patient_response_profile_is_finite_and_uses_history() -> None:
    config = V10EnvConfig(
        episode_seconds=1.0,
        observation_profile="multimodal_patient_response_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    env = V10AssistEnv(config, seed=13)
    observation, _ = env.reset(seed=13)
    assert observation.shape == (18,)
    response_std_index = env.observation_contract.order.index(
        "response_e_std_norm"
    )
    gaze_index = env.observation_contract.order.index("e_c_norm")
    assert observation[response_std_index] == 0.0
    for _ in range(10):
        observation, _, _, _, _ = env.step(
            np.zeros(1, dtype=np.float32)
        )
    assert np.all(np.isfinite(observation))
    assert observation[response_std_index] > 0.0
    assert observation[gaze_index] > 0.05
    env.close()


def test_gaze_history_profile_exposes_four_second_mean_and_std() -> None:
    config = V10EnvConfig(
        episode_seconds=1.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    env = V10AssistEnv(config, seed=14)
    observation, _ = env.reset(seed=14)
    assert observation.shape == (20,)
    mean_index = env.observation_contract.order.index(
        "response_gaze_mean_norm"
    )
    std_index = env.observation_contract.order.index(
        "response_gaze_std_norm"
    )
    assert observation[mean_index] > 0.0
    assert observation[std_index] == 0.0
    for _ in range(10):
        observation, _, _, _, _ = env.step(
            np.zeros(1, dtype=np.float32)
        )
    assert observation[mean_index] > 0.0
    assert observation[std_index] > 0.0
    env.close()


def test_multimodal_response_windows_share_one_time_axis() -> None:
    config = V10EnvConfig(
        episode_seconds=5.0,
        patient_response_window_seconds=4.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_damping_coupled_fixed_inertia_v1",
    )
    env = V10AssistEnv(config, seed=15)
    env.reset(
        seed=15,
        options={
            "ability": 0.8,
            "engagement_level": 0.95,
            "attention_level": 0.6,
        },
    )
    final_info = None
    for _ in range(225):
        _, _, terminated, truncated, final_info = env.step(
            np.zeros(1, dtype=np.float32)
        )
        assert not terminated and not truncated

    windows = (
        env.response_error_window,
        env.response_patient_support_window,
        env.response_motion_force_window,
        env.response_correction_force_window,
        env.response_gaze_error_window,
    )
    assert all(window.duration_seconds == 4.0 for window in windows)
    timestamp_sequences = [
        tuple(timestamp for timestamp, _ in window._samples)
        for window in windows
    ]
    assert all(
        timestamps == timestamp_sequences[0]
        for timestamps in timestamp_sequences[1:]
    )
    assert timestamp_sequences[0][-1] == pytest.approx(4.5)
    assert timestamp_sequences[0][0] >= 0.5 - 1e-12

    required_fields = {
        "response_e_mean_m",
        "response_e_std_m",
        "response_patient_support_mean_n",
        "response_patient_support_std_n",
        "response_f_motion_mean_n",
        "response_f_motion_std_n",
        "response_f_correction_mean_n",
        "response_f_correction_std_n",
        "response_gaze_mean_relative",
        "response_gaze_std_relative",
    }
    assert final_info is not None
    assert required_fields <= set(final_info["raw_observation"])
    assert required_fields <= set(
        env.observation_contract.RAW_REQUIRED[
            env.observation_contract.profile
        ]
    )
    env.close()


def test_action_changes_physical_transition_under_matched_seed() -> None:
    config = _short_config()
    low_env = V10AssistEnv(config, seed=19)
    high_env = V10AssistEnv(config, seed=19)
    options = {"ability": 0.55, "attention_level": 0.8}
    low_obs, _ = low_env.reset(seed=19, options=options)
    high_obs, _ = high_env.reset(seed=19, options=options)
    np.testing.assert_allclose(low_obs, high_obs)

    low_info = high_info = None
    for _ in range(10):
        _, _, _, _, low_info = low_env.step(
            np.array([-1.0, -1.0], dtype=np.float32)
        )
        _, _, _, _, high_info = high_env.step(
            np.array([1.0, 1.0], dtype=np.float32)
        )
    assert not np.allclose(
        low_info["endpoint_position_m"], high_info["endpoint_position_m"]
    )
    assert not np.allclose(
        low_info["robot_command_force_n"], high_info["robot_command_force_n"]
    )


def test_inertia_residual_uses_measured_acceleration_and_changes_transition() -> None:
    config = V10EnvConfig(
        episode_seconds=1.0,
        action_profile="kdm_experimental_v1",
        axis_force_limit_n=100.0,
    )
    low_env = V10AssistEnv(config, seed=23)
    high_env = V10AssistEnv(config, seed=23)
    options = {
        "ability": 0.55,
        "attention_level": 0.6,
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": 0.4,
    }
    low_observation, _ = low_env.reset(seed=23, options=options)
    high_observation, _ = high_env.reset(seed=23, options=options)
    np.testing.assert_allclose(low_observation, high_observation)

    low_info = high_info = None
    measured_acceleration_seen = False
    inertia_force_difference_seen = False
    for _ in range(20):
        _, _, _, _, low_info = low_env.step(
            np.array([0.0, 0.0, -1.0], dtype=np.float32)
        )
        _, _, _, _, high_info = high_env.step(
            np.array([0.0, 0.0, 1.0], dtype=np.float32)
        )
        measured_acceleration_seen = measured_acceleration_seen or bool(
            low_info["controller_endpoint_acceleration_valid"]
        )
        inertia_force_difference_seen = inertia_force_difference_seen or (
            not np.allclose(
                low_info["robot_inertia_force_n"],
                high_info["robot_inertia_force_n"],
            )
        )

    assert measured_acceleration_seen
    assert inertia_force_difference_seen
    assert np.linalg.norm(
        low_info["controller_endpoint_acceleration_mps2"]
    ) > 0.0
    assert not np.allclose(
        low_info["endpoint_position_m"], high_info["endpoint_position_m"]
    )


def test_fixed_inertia_profile_separates_enabling_m_from_learning_delta_m() -> None:
    kd = V10AssistEnv(
        V10EnvConfig(
            episode_seconds=1.0,
            action_profile="kd_v1",
            axis_force_limit_n=100.0,
        ),
        seed=29,
    )
    fixed_m = V10AssistEnv(
        V10EnvConfig(
            episode_seconds=1.0,
            action_profile="kd_fixed_inertia_v1",
            axis_force_limit_n=100.0,
        ),
        seed=29,
    )
    options = {
        "ability": 0.55,
        "engagement_level": 0.70,
        "attention_level": 0.60,
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": 0.4,
    }
    kd.reset(seed=29, options=options)
    fixed_m.reset(seed=29, options=options)
    action = np.zeros(2, dtype=np.float32)
    inertia_force_seen = False
    for _ in range(20):
        _, _, _, _, kd_info = kd.step(action)
        _, _, _, _, fixed_m_info = fixed_m.step(action)
        inertia_force_seen = inertia_force_seen or (
            np.linalg.norm(fixed_m_info["robot_inertia_force_n"]) > 0.0
        )
    assert inertia_force_seen
    np.testing.assert_allclose(kd_info["robot_inertia_force_n"], 0.0)
    assert not np.allclose(
        kd_info["endpoint_position_m"],
        fixed_m_info["endpoint_position_m"],
    )


def test_mechanical_ablation_profile_has_eight_observations() -> None:
    env = V10AssistEnv(_short_config("mechanical_v1"), seed=3)
    observation, _ = env.reset(seed=3)
    assert observation.shape == (8,)


def test_v2_profiles_use_relative_gaze_and_paired_mechanical_ablation() -> None:
    multimodal = V10AssistEnv(_short_config("multimodal_v2"), seed=3)
    observation, info = multimodal.reset(
        seed=3,
        options={
            "ability": 0.5,
            "engagement_level": 0.7,
            "attention_level": 0.6,
        },
    )
    assert observation.shape == (9,)
    assert "e_c_relative" in info["raw_observation"]
    assert "e_c_m" not in info["raw_observation"]

    mechanical = V10AssistEnv(_short_config("mechanical_v2"), seed=3)
    observation, info = mechanical.reset(
        seed=3,
        options={
            "ability": 0.5,
            "engagement_level": 0.7,
            "attention_level": 0.6,
        },
    )
    assert observation.shape == (8,)
    assert "e_c_relative" not in info["raw_observation"]


def test_mixed_task_frame_profile_uses_relative_gaze_scale() -> None:
    class _GazeSample:
        relative_error = 0.4
        radial_error_task = 10.0

    environment = V10AssistEnv(
        _short_config(
            "global_target_task_local_motion_force_gaze_history_applied_k"
        ),
        seed=3,
    )
    assert environment._gaze_feature_value(_GazeSample()) == pytest.approx(0.4)


def test_v3_profiles_add_observable_patient_robot_support_and_need() -> None:
    multimodal = V10AssistEnv(_short_config("multimodal_v3"), seed=17)
    observation, info = multimodal.reset(
        seed=17,
        options={
            "ability": 0.5,
            "engagement_level": 0.7,
            "attention_level": 0.6,
        },
    )
    assert observation.shape == (12,)
    for field in (
        "patient_task_support_n",
        "robot_task_support_n",
        "assistance_need_score",
        "e_c_relative",
    ):
        assert field in info["raw_observation"]

    mechanical = V10AssistEnv(_short_config("mechanical_v3"), seed=17)
    observation, info = mechanical.reset(
        seed=17,
        options={
            "ability": 0.5,
            "engagement_level": 0.7,
            "attention_level": 0.6,
        },
    )
    assert observation.shape == (11,)


def test_v4_profiles_add_signed_assistance_gap() -> None:
    config = _short_config("mechanical_v4")
    environment = V10AssistEnv(config, seed=71)
    observation, info = environment.reset(seed=71)
    assert observation.shape == (12,)
    reference = config.mechanical_capable_patient_task_force_reference_n
    raw = info["raw_observation"]
    expected = raw["assistance_need_score"] - np.clip(
        raw["robot_task_support_n"] / reference,
        0.0,
        1.0,
    )
    assert observation[-1] == pytest.approx(expected)
    assert "e_c_relative" not in raw


def test_direct_profiles_exclude_hand_designed_need_scores() -> None:
    multimodal = V10AssistEnv(_short_config("multimodal_direct_v1"), seed=73)
    observation, info = multimodal.reset(seed=73)
    assert observation.shape == (11,)
    raw = info["raw_observation"]
    assert "patient_task_support_n" in raw
    assert "robot_task_support_n" in raw
    assert "e_c_relative" in raw
    assert "assistance_need_score" not in raw
    assert "assistance_gap_score" not in raw

    mechanical = V10AssistEnv(_short_config("mechanical_direct_v1"), seed=73)
    observation, info = mechanical.reset(seed=73)
    assert observation.shape == (10,)
    assert "e_c_relative" not in info["raw_observation"]


def test_v2_gaze_ablation_preserves_matched_physics() -> None:
    multimodal = V10AssistEnv(
        _short_config("multimodal_v2"),
        seed=47,
    )
    mechanical = V10AssistEnv(
        _short_config("mechanical_v2"),
        seed=47,
    )
    options = {
        "ability": 0.45,
        "engagement_level": 0.65,
        "attention_level": 0.35,
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": 0.4,
    }
    multimodal.reset(seed=47, options=options)
    mechanical.reset(seed=47, options=options)
    action = np.asarray([0.1, -0.05], dtype=np.float32)
    for _ in range(20):
        _, _, _, _, multimodal_info = multimodal.step(action)
        _, _, _, _, mechanical_info = mechanical.step(action)
        np.testing.assert_allclose(
            multimodal_info["endpoint_position_m"],
            mechanical_info["endpoint_position_m"],
        )
        np.testing.assert_allclose(
            multimodal_info["interaction_force_n"],
            mechanical_info["interaction_force_n"],
        )
        np.testing.assert_allclose(
            multimodal_info["robot_command_force_n"],
            mechanical_info["robot_command_force_n"],
        )


def test_v3_gaze_ablation_preserves_matched_physics() -> None:
    multimodal = V10AssistEnv(
        _short_config("multimodal_v3"),
        seed=53,
    )
    mechanical = V10AssistEnv(
        _short_config("mechanical_v3"),
        seed=53,
    )
    options = {
        "ability": 0.45,
        "engagement_level": 0.65,
        "attention_level": 0.35,
        "trajectory_period_seconds": 8.0,
        "initial_phase_rad": 0.4,
    }
    multimodal.reset(seed=53, options=options)
    mechanical.reset(seed=53, options=options)
    action = np.asarray([0.1, -0.05], dtype=np.float32)
    for _ in range(20):
        _, _, _, _, multimodal_info = multimodal.step(action)
        _, _, _, _, mechanical_info = mechanical.step(action)
        np.testing.assert_allclose(
            multimodal_info["endpoint_position_m"],
            mechanical_info["endpoint_position_m"],
        )
        np.testing.assert_allclose(
            multimodal_info["interaction_force_n"],
            mechanical_info["interaction_force_n"],
        )
        np.testing.assert_allclose(
            multimodal_info["robot_command_force_n"],
            mechanical_info["robot_command_force_n"],
        )


def test_controlled_force_injection_has_declared_task_relative_sign() -> None:
    cases = {
        "along_motion": ("force_motion_n", 1.0),
        "against_motion": ("force_motion_n", -1.0),
        "toward_target": ("force_correction_n", 1.0),
        "away_target": ("force_correction_n", -1.0),
    }
    for mode, (field, sign) in cases.items():
        baseline = V10AssistEnv(_short_config(), seed=31)
        env = V10AssistEnv(_short_config(), seed=31)
        common = {"ability": 0.6}
        baseline.reset(seed=31, options=common)
        env.reset(seed=31, options={
            **common,
            "controlled_force_mode": mode,
            "controlled_force_magnitude_n": 4.0,
        })
        _, _, _, _, baseline_info = baseline.step(np.zeros(2, dtype=np.float32))
        _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
        assert sign * (info[field] - baseline_info[field]) > 3.5
        assert np.linalg.norm(info["controlled_interaction_force_n"]) > 0.0


def test_external_disturbance_is_not_labelled_as_patient_interaction() -> None:
    config = V10EnvConfig(
        episode_seconds=1.0,
        disturbance=DisturbanceConfig(
            trigger_probability_per_step=1.0,
            duration_steps=1,
            force_min_n=4.0,
            force_max_n=4.0,
        ),
    )
    env = V10AssistEnv(config, seed=32)
    env.reset(
        seed=32,
        options={
            "ability": 0.6,
            "engagement_level": 0.7,
            "attention_level": 0.8,
        },
    )
    _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
    assert np.linalg.norm(info["external_disturbance_force_n"]) > 0.0
    np.testing.assert_allclose(info["controlled_interaction_force_n"], 0.0)
    np.testing.assert_allclose(
        info["interaction_force_n"],
        info["patient_active_endpoint_force_n"]
        + info["patient_passive_endpoint_force_n"],
        atol=1e-8,
    )


def test_invalid_controlled_force_mode_fails_loudly() -> None:
    env = V10AssistEnv(_short_config(), seed=4)
    with np.testing.assert_raises(ValueError):
        env.reset(options={"controlled_force_mode": "sideways"})


def test_random_initial_phase_is_reproducible_and_can_be_overridden() -> None:
    first = V10AssistEnv(_short_config())
    second = V10AssistEnv(_short_config())
    _, first_info = first.reset(seed=88)
    _, second_info = second.reset(seed=88)
    assert first_info["initial_phase_rad"] == second_info["initial_phase_rad"]

    _, overridden = first.reset(seed=88, options={"initial_phase_rad": 1.25})
    assert overridden["initial_phase_rad"] == 1.25


def test_task_kinematics_observation_is_finite_at_reset_and_step() -> None:
    config = _short_config("tracking_vector_force_gaze_history_applied_k")
    env = V10AssistEnv(config, seed=31)
    observation, info = env.reset(
        seed=31,
        options={
            "initial_phase_rad": 0.0,
            "trajectory_period_seconds": 8.0,
            "initial_joint_offset_rad": np.array([0.001, -0.001]),
        },
    )
    assert observation.shape == (19,)
    assert np.all(np.isfinite(observation))
    raw = info["raw_observation"]
    assert raw["target_x_m"] == pytest.approx(config.trajectory.center_x_m + config.trajectory.radius_m)
    assert raw["target_y_m"] == pytest.approx(config.trajectory.center_y_m)
    assert raw["target_vx_mps"] == pytest.approx(0.0, abs=1e-12)
    assert raw["target_vy_mps"] > 0.0
    assert np.hypot(raw["error_x_m"], raw["error_y_m"]) == pytest.approx(
        raw["e_current_m"]
    )

    next_observation, _, _, _, next_info = env.step(
        np.zeros(env.action_space.shape, dtype=np.float32)
    )
    assert next_observation.shape == (19,)
    assert np.all(np.isfinite(next_observation))
    assert next_info["raw_observation"]["target_vy_mps"] > 0.0


def test_active_immediate_observation_routes_current_gaze_and_robot_force() -> None:
    config = _short_config(
        "global_target_task_local_interaction_robot_force_gaze_applied_k"
    )
    env = V10AssistEnv(config, seed=37)
    observation, reset_info = env.reset(
        seed=37,
        options={
            "initial_phase_rad": 0.0,
            "trajectory_period_seconds": 8.0,
            "initial_joint_offset_rad": np.array([0.001, -0.001]),
        },
    )
    assert observation.shape == (13,)
    assert set(reset_info["raw_observation"]) == {
        "e_m_m",
        "e_current_m",
        "e_bar_m",
        "e_rate_mps",
        "rho",
        "is_active",
        "f_motion_n",
        "f_correction_n",
        "e_c_relative",
        "current_delta_k_norm",
        "target_x_m",
        "target_y_m",
        "target_vx_mps",
        "target_vy_mps",
        "error_x_m",
        "error_y_m",
        "robot_force_motion_n",
        "robot_force_correction_n",
    }

    next_observation, _, _, _, info = env.step(
        np.zeros(env.action_space.shape, dtype=np.float32)
    )
    raw = info["raw_observation"]
    assert next_observation.shape == (13,)
    assert raw["e_c_relative"] == pytest.approx(
        env.last_gaze_sample.relative_error
    )
    assert raw["robot_force_motion_n"] == pytest.approx(
        np.dot(env.last_robot_wrench.applied_n, env.last_force_projection.motion_unit)
    )
    assert raw["robot_force_correction_n"] == pytest.approx(
        np.dot(
            env.last_robot_wrench.applied_n,
            env.last_force_projection.correction_unit,
        )
    )
    assert not any(name.startswith("response_") for name in raw)


def test_no_gaze_profile_preserves_identical_closed_loop_physics() -> None:
    multimodal_config = _short_config(
        "global_target_task_local_interaction_robot_force_gaze_applied_k"
    )
    no_gaze_config = replace(
        multimodal_config,
        observation_profile=(
            "global_target_task_local_interaction_robot_force_applied_k"
        ),
    )
    multimodal = V10AssistEnv(multimodal_config, seed=41)
    no_gaze = V10AssistEnv(no_gaze_config, seed=41)
    options = {
        "initial_phase_rad": np.pi / 2.0,
        "trajectory_period_seconds": 8.0,
        "initial_joint_offset_rad": np.array([0.02, -0.01]),
    }
    multimodal_observation, multimodal_info = multimodal.reset(
        seed=41, options=options
    )
    no_gaze_observation, no_gaze_info = no_gaze.reset(seed=41, options=options)

    assert multimodal_observation.shape == (13,)
    assert no_gaze_observation.shape == (12,)
    np.testing.assert_array_equal(no_gaze_observation, multimodal_observation[1:])
    assert "e_c_relative" in multimodal_info["raw_observation"]
    assert "e_c_relative" not in no_gaze_info["raw_observation"]

    action = np.asarray([0.25, -0.10], dtype=np.float32)
    for _ in range(5):
        multimodal_step = multimodal.step(action)
        no_gaze_step = no_gaze.step(action)
        np.testing.assert_array_equal(no_gaze_step[0], multimodal_step[0][1:])
        assert no_gaze_step[1:4] == multimodal_step[1:4]
        for field in (
            "endpoint_position_m",
            "endpoint_velocity_mps",
            "patient_active_endpoint_force_n",
            "robot_command_force_n",
            "interaction_force_n",
            "policy_k",
            "applied_k",
            "gaze_relative_error",
            "patient_recruitment_fraction",
        ):
            np.testing.assert_array_equal(
                np.asarray(no_gaze_step[4][field]),
                np.asarray(multimodal_step[4][field]),
            )


def test_unseeded_resets_advance_one_reproducible_episode_sequence() -> None:
    first = V10AssistEnv(_short_config(), seed=77)
    second = V10AssistEnv(_short_config(), seed=77)

    def episode_signature(env: V10AssistEnv) -> tuple[float, ...]:
        _, info = env.reset()
        return (
            info["episode_initial_ability"],
            info["episode_initial_participation_state"],
            info["episode_behavior_profile"],
            info["trajectory_period_seconds"],
            info["initial_phase_rad"],
        )

    first_sequence = [episode_signature(first) for _ in range(4)]
    second_sequence = [episode_signature(second) for _ in range(4)]
    assert first_sequence == second_sequence
    assert len(set(first_sequence)) == len(first_sequence)


def test_explicit_reset_seed_restarts_the_episode_sequence() -> None:
    env = V10AssistEnv(_short_config(), seed=91)
    _, first = env.reset(seed=123)
    env.reset()
    _, restarted = env.reset(seed=123)
    fields = (
        "episode_initial_ability",
        "episode_initial_participation_state",
        "episode_behavior_profile",
        "trajectory_period_seconds",
        "initial_phase_rad",
    )
    assert tuple(first[field] for field in fields) == tuple(
        restarted[field] for field in fields
    )


def test_action_saturation_remains_a_diagnostic_not_a_reward_term() -> None:
    env = V10AssistEnv(_short_config(), seed=12)
    env.reset(seed=12)
    _, _, _, _, saturated = env.step(
        np.array([1.0, -1.0], dtype=np.float32)
    )
    applied = np.abs(saturated["normalized_policy_action"])
    assert np.all(applied < 1.0)
    assert np.any(applied > 0.0)
    assert saturated["safety_state"] == "clipped"
    assert "r_saturation" not in saturated

    env.reset(seed=12)
    _, _, _, _, interior = env.step(
        np.array([0.0, 0.0], dtype=np.float32)
    )
    assert np.allclose(interior["normalized_policy_action"], 0.0)
    assert "r_saturation" not in interior


def test_simulation_can_disable_protective_stiffness_layer_without_hidden_clamp() -> None:
    config = replace(
        _short_config(),
        action_profile="k_coupled_d_fixed_m_dk_m080_p120",
        base_k_n_per_m=30.0,
        base_d_n_s_per_m=4.488365792853191,
        base_m_kg=0.16787856242045548,
        impedance_parameter_mapping="simulation_piecewise_k6_k30_k60",
        simulation_safety_layer_enabled=False,
    )
    env = V10AssistEnv(config, seed=12)
    env.reset(
        seed=12,
        options={
            "controlled_force_mode": "against_motion",
            "controlled_force_magnitude_n": 60.0,
        },
    )
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    np.testing.assert_allclose(info["policy_k"], [32.5, 32.5])
    np.testing.assert_allclose(info["applied_k"], info["policy_k"])
    assert info["policy_command_suppressed"] is False
    assert info["safety_trigger_reason"] != "force_threshold"
