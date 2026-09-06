import numpy as np
import pytest

from v10_bridge.observation_contract import (
    ObservationContract,
    ObservationProfile,
    ObservationScales,
)
from v10_bridge.replay_vectors import REPLAY_VECTORS


def test_multimodal_observation_has_fixed_order_and_float32() -> None:
    contract = ObservationContract(
        ObservationProfile.MULTIMODAL_V1,
        scales=ObservationScales(
            e_m_m=0.10,
            e_c_m=0.20,
            e_current_m=0.10,
            e_bar_m=0.10,
            e_rate_mps=0.02,
            force_n=20.0,
        ),
    )
    raw = dict(REPLAY_VECTORS[1])
    obs = contract.normalize(raw)
    assert obs.shape == (9,)
    assert obs.dtype == np.float32
    np.testing.assert_allclose(
        obs,
        [
            raw["e_m_m"] / 0.10,
            raw["e_c_m"] / 0.20,
            raw["e_current_m"] / 0.10,
            raw["rho"],
            raw["e_rate_mps"] / 0.02,
            raw["is_active"],
            raw["f_motion_n"] / 20.0,
            raw["f_correction_n"] / 20.0,
            raw["e_bar_m"] / 0.10,
        ],
    )


def test_mechanical_profile_requires_no_gaze_and_is_eight_dimensional() -> None:
    raw = dict(REPLAY_VECTORS[1])
    del raw["e_c_m"]
    contract = ObservationContract(ObservationProfile.MECHANICAL_V1)
    assert contract.normalize(raw).shape == (8,)


def test_v2_gaze_is_already_relative_to_visual_task_scale() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    raw["e_c_relative"] = 0.25
    contract = ObservationContract(ObservationProfile.MULTIMODAL_V2)
    observation = contract.normalize(raw)
    assert observation.shape == (9,)
    assert observation[1] == pytest.approx(0.25)


def test_mechanical_v2_is_the_paired_gaze_ablation_profile() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    contract = ObservationContract(ObservationProfile.MECHANICAL_V2)
    assert contract.normalize(raw).shape == (8,)


def test_v3_exposes_observable_mechanical_reward_state() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    raw.update(
        {
            "e_c_relative": 0.25,
            "patient_task_support_n": 0.40,
            "robot_task_support_n": 0.20,
            "assistance_need_score": 0.70,
        }
    )
    scales = ObservationScales(task_support_n=1.0)
    multimodal = ObservationContract(
        ObservationProfile.MULTIMODAL_V3,
        scales=scales,
    ).normalize(raw)
    mechanical = ObservationContract(
        ObservationProfile.MECHANICAL_V3,
        scales=scales,
    ).normalize(raw)
    assert multimodal.shape == (12,)
    assert mechanical.shape == (11,)
    np.testing.assert_allclose(multimodal[-3:], [0.4, 0.2, 0.7])
    np.testing.assert_allclose(mechanical[-3:], [0.4, 0.2, 0.7])


def test_v4_exposes_signed_assistance_gap() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    raw.update(
        {
            "e_c_relative": 0.25,
            "patient_task_support_n": 0.40,
            "robot_task_support_n": 0.20,
            "assistance_need_score": 0.70,
            "assistance_gap_score": -0.30,
        }
    )
    multimodal = ObservationContract(
        ObservationProfile.MULTIMODAL_V4,
    ).normalize(raw)
    mechanical = ObservationContract(
        ObservationProfile.MECHANICAL_V4,
    ).normalize(raw)
    assert multimodal.shape == (13,)
    assert mechanical.shape == (12,)
    assert multimodal[-1] == pytest.approx(-0.30)
    assert mechanical[-1] == pytest.approx(-0.30)


def test_direct_profiles_use_measured_support_without_need_scores() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    raw.update(
        {
            "e_c_relative": 0.25,
            "patient_task_support_n": 4.0,
            "robot_task_support_n": 2.0,
        }
    )
    scales = ObservationScales(task_support_n=10.0)
    multimodal = ObservationContract(
        ObservationProfile.MULTIMODAL_DIRECT_V1,
        scales=scales,
    ).normalize(raw)
    mechanical = ObservationContract(
        ObservationProfile.MECHANICAL_DIRECT_V1,
        scales=scales,
    ).normalize(raw)
    assert multimodal.shape == (11,)
    assert mechanical.shape == (10,)
    np.testing.assert_allclose(multimodal[-2:], [0.4, 0.2])
    np.testing.assert_allclose(mechanical[-2:], [0.4, 0.2])


def test_patient_support_profiles_exclude_robot_action_dependent_input() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    raw.update(
        {
            "e_c_relative": 0.25,
            "patient_task_support_n": 4.0,
        }
    )
    scales = ObservationScales(task_support_n=10.0)
    multimodal_contract = ObservationContract(
        ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1,
        scales=scales,
    )
    mechanical_contract = ObservationContract(
        ObservationProfile.MECHANICAL_PATIENT_SUPPORT_V1,
        scales=scales,
    )
    multimodal = multimodal_contract.normalize(raw)
    mechanical = mechanical_contract.normalize(raw)
    assert multimodal.shape == (10,)
    assert mechanical.shape == (9,)
    assert "robot_task_support_norm" not in multimodal_contract.order
    assert "robot_task_support_norm" not in mechanical_contract.order
    assert multimodal[-1] == pytest.approx(0.4)
    assert mechanical[-1] == pytest.approx(0.4)


def test_patient_response_profiles_add_only_observable_window_statistics() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    raw.update(
        {
            "e_c_relative": 0.25,
            "patient_task_support_n": 4.0,
            "response_e_mean_m": 0.03,
            "response_e_std_m": 0.01,
            "response_patient_support_mean_n": 3.0,
            "response_patient_support_std_n": 1.0,
            "response_f_motion_mean_n": -2.0,
            "response_f_motion_std_n": 4.0,
            "response_f_correction_mean_n": 5.0,
            "response_f_correction_std_n": 6.0,
        }
    )
    scales = ObservationScales(
        e_current_m=0.10,
        force_n=20.0,
        task_support_n=10.0,
    )
    multimodal_contract = ObservationContract(
        ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
        scales=scales,
    )
    mechanical_contract = ObservationContract(
        ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1,
        scales=scales,
    )
    multimodal = multimodal_contract.normalize(raw)
    mechanical = mechanical_contract.normalize(raw)
    assert multimodal.shape == (18,)
    assert mechanical.shape == (17,)
    assert "robot_task_support_norm" not in multimodal_contract.order
    np.testing.assert_allclose(
        multimodal[-8:],
        [0.3, 0.1, 0.3, 0.1, -0.1, 0.2, 0.25, 0.3],
    )
    np.testing.assert_allclose(mechanical[-8:], multimodal[-8:])


def test_gaze_history_profile_adds_only_observable_gaze_moments() -> None:
    raw = dict(REPLAY_VECTORS[1])
    raw.pop("e_c_m")
    raw.update(
        {
            "e_c_relative": 0.25,
            "patient_task_support_n": 4.0,
            "response_e_mean_m": 0.03,
            "response_e_std_m": 0.01,
            "response_patient_support_mean_n": 3.0,
            "response_patient_support_std_n": 1.0,
            "response_f_motion_mean_n": -2.0,
            "response_f_motion_std_n": 4.0,
            "response_f_correction_mean_n": 5.0,
            "response_f_correction_std_n": 6.0,
            "response_gaze_mean_relative": 0.20,
            "response_gaze_std_relative": 0.12,
        }
    )
    contract = ObservationContract(
        ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
    )
    observation = contract.normalize(raw)
    assert observation.shape == (20,)
    assert contract.order[-2:] == (
        "response_gaze_mean_norm",
        "response_gaze_std_norm",
    )
    np.testing.assert_allclose(observation[-2:], [0.20, 0.12])


def test_task_kinematics_profile_has_signed_deployable_vectors() -> None:
    raw = {
        "e_c_relative": 0.25,
        "target_x_m": 0.40,
        "target_y_m": -0.20,
        "target_vx_mps": 0.0,
        "target_vy_mps": 0.04,
        "error_x_m": 0.01,
        "error_y_m": -0.02,
        "e_rate_mps": -0.01,
        "f_motion_n": 3.0,
        "f_correction_n": -6.0,
        "response_e_mean_m": 0.025,
        "response_e_std_m": 0.005,
        "response_f_motion_mean_n": 1.5,
        "response_f_motion_std_n": 3.0,
        "response_f_correction_mean_n": -1.5,
        "response_f_correction_std_n": 6.0,
        "response_gaze_mean_relative": 0.20,
        "response_gaze_std_relative": 0.10,
        "current_delta_k_norm": -0.50,
    }
    scales = ObservationScales(
        e_current_m=0.05,
        e_rate_mps=0.02,
        force_n=30.0,
        target_center_x_m=0.32,
        target_center_y_m=-0.20,
        target_radius_m=0.08,
        target_velocity_mps=0.08,
    )
    contract = ObservationContract(
        ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K,
        scales=scales,
    )
    observation = contract.normalize(raw)

    assert contract.dimension == 19
    assert contract.order[:7] == (
        "e_c_norm",
        "target_x_norm",
        "target_y_norm",
        "target_vx_norm",
        "target_vy_norm",
        "error_x_norm",
        "error_y_norm",
    )
    assert "e_norm" not in contract.order
    assert observation.dtype == np.float32
    np.testing.assert_allclose(
        observation[:10],
        [0.25, 1.0, 0.0, 0.0, 0.5, 0.2, -0.4, -0.5, 0.1, -0.2],
    )


def test_task_kinematics_profile_clips_declared_physical_ranges() -> None:
    raw = {
        "e_c_relative": 2.0,
        "target_x_m": 1.0,
        "target_y_m": -1.0,
        "target_vx_mps": 2.0,
        "target_vy_mps": -2.0,
        "error_x_m": 1.0,
        "error_y_m": -1.0,
        "e_rate_mps": 1.0,
        "f_motion_n": 100.0,
        "f_correction_n": -100.0,
        "response_e_mean_m": 1.0,
        "response_e_std_m": 1.0,
        "response_f_motion_mean_n": 100.0,
        "response_f_motion_std_n": 100.0,
        "response_f_correction_mean_n": -100.0,
        "response_f_correction_std_n": 100.0,
        "response_gaze_mean_relative": 2.0,
        "response_gaze_std_relative": 2.0,
        "current_delta_k_norm": -2.0,
    }
    observation = ObservationContract(
        ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K
    ).normalize(raw)
    assert observation.shape == (19,)
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)


def _mixed_task_frame_raw() -> dict[str, float]:
    return {
        "e_c_relative": 0.25,
        "target_x_m": 0.40,
        "target_y_m": -0.20,
        "target_vx_mps": 0.0,
        "target_vy_mps": 0.04,
        "error_x_m": 0.01,
        "error_y_m": -0.02,
        "e_rate_mps": -0.01,
        "f_motion_n": 3.0,
        "f_correction_n": -6.0,
        "response_e_mean_m": 0.025,
        "response_e_std_m": 0.005,
        "response_f_motion_mean_n": 1.5,
        "response_f_motion_std_n": 3.0,
        "response_f_correction_mean_n": -1.5,
        "response_f_correction_std_n": 6.0,
        "response_gaze_mean_relative": 0.20,
        "response_gaze_std_relative": 0.10,
        "current_delta_k_norm": -0.50,
    }


def _mixed_task_frame_contract() -> ObservationContract:
    return ObservationContract(
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
        scales=ObservationScales(
            e_current_m=0.05,
            e_rate_mps=0.02,
            force_n=30.0,
            target_center_x_m=0.32,
            target_center_y_m=-0.20,
            target_radius_m=0.08,
            target_velocity_mps=0.08,
        ),
    )


def test_mixed_task_frame_keeps_global_target_and_projects_motion() -> None:
    contract = _mixed_task_frame_contract()
    observation = contract.normalize(_mixed_task_frame_raw())

    assert contract.dimension == 19
    assert observation.dtype == np.float32
    np.testing.assert_allclose(
        observation[:10],
        [0.25, 1.0, 0.0, 0.0, 0.5, 0.2, -0.4, -0.5, 0.1, -0.2],
    )
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)


def test_mixed_task_frame_rotation_preserves_local_motion_and_error() -> None:
    contract = _mixed_task_frame_contract()
    right = contract.normalize(_mixed_task_frame_raw())
    top_raw = _mixed_task_frame_raw()
    top_raw.update(
        {
            "target_x_m": 0.32,
            "target_y_m": -0.12,
            "target_vx_mps": -0.04,
            "target_vy_mps": 0.0,
            "error_x_m": 0.02,
            "error_y_m": 0.01,
        }
    )
    top = contract.normalize(top_raw)

    np.testing.assert_allclose(right[3:7], top[3:7])
    assert not np.allclose(right[1:3], top[1:3])


def test_mixed_task_frame_rejects_target_at_trajectory_center() -> None:
    raw = _mixed_task_frame_raw()
    raw.update({"target_x_m": 0.32, "target_y_m": -0.20})
    with pytest.raises(ValueError, match="task-local frame"):
        _mixed_task_frame_contract().normalize(raw)


def test_immediate_task_frame_has_only_deployable_instantaneous_fields() -> None:
    raw = _mixed_task_frame_raw()
    for name in (
        "response_e_mean_m",
        "response_e_std_m",
        "response_f_motion_mean_n",
        "response_f_motion_std_n",
        "response_f_correction_mean_n",
        "response_f_correction_std_n",
        "response_gaze_mean_relative",
        "response_gaze_std_relative",
    ):
        raw.pop(name)
    raw.update(
        {
            "robot_force_motion_n": -3.0,
            "robot_force_correction_n": 6.0,
        }
    )
    contract = ObservationContract(
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K,
        scales=ObservationScales(
            e_current_m=0.05,
            e_rate_mps=0.02,
            force_n=30.0,
            target_center_x_m=0.32,
            target_center_y_m=-0.20,
            target_radius_m=0.08,
            target_velocity_mps=0.08,
        ),
    )

    observation = contract.normalize(raw)

    assert contract.dimension == 13
    assert contract.order == (
        "e_c_norm",
        "target_x_norm",
        "target_y_norm",
        "target_v_radial_norm",
        "target_v_tangential_norm",
        "error_radial_norm",
        "error_tangential_norm",
        "d_e_norm",
        "f_motion_norm",
        "f_correction_norm",
        "robot_force_motion_norm",
        "robot_force_correction_norm",
        "current_delta_k_norm",
    )
    assert not any(name.startswith("response_") for name in contract.order)
    assert observation.dtype == np.float32
    np.testing.assert_allclose(
        observation,
        [
            0.25,
            1.0,
            0.0,
            0.0,
            0.5,
            0.2,
            -0.4,
            -0.5,
            0.1,
            -0.2,
            -0.1,
            0.2,
            -0.5,
        ],
    )


def test_no_gaze_immediate_task_frame_is_exact_multimodal_projection() -> None:
    raw = _mixed_task_frame_raw()
    for name in (
        "response_e_mean_m",
        "response_e_std_m",
        "response_f_motion_mean_n",
        "response_f_motion_std_n",
        "response_f_correction_mean_n",
        "response_f_correction_std_n",
        "response_gaze_mean_relative",
        "response_gaze_std_relative",
    ):
        raw.pop(name)
    raw.update(
        {
            "robot_force_motion_n": -3.0,
            "robot_force_correction_n": 6.0,
        }
    )
    scales = ObservationScales(
        e_current_m=0.05,
        e_rate_mps=0.02,
        force_n=30.0,
        target_center_x_m=0.32,
        target_center_y_m=-0.20,
        target_radius_m=0.08,
        target_velocity_mps=0.08,
    )
    multimodal = ObservationContract(
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K,
        scales=scales,
    )
    no_gaze = ObservationContract(
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K,
        scales=scales,
    )

    assert no_gaze.dimension == 12
    assert no_gaze.order == multimodal.order[1:]
    assert "e_c_relative" not in no_gaze.RAW_REQUIRED[no_gaze.profile]
    np.testing.assert_array_equal(
        no_gaze.normalize({key: value for key, value in raw.items() if key != "e_c_relative"}),
        multimodal.normalize(raw)[1:],
    )


def test_missing_field_fails_loudly() -> None:
    raw = dict(REPLAY_VECTORS[0])
    del raw["f_motion_n"]
    with pytest.raises(KeyError, match="f_motion_n"):
        ObservationContract().normalize(raw)


def test_binary_task_condition_is_enforced() -> None:
    raw = dict(REPLAY_VECTORS[0])
    raw["is_active"] = 0.5
    with pytest.raises(ValueError, match="is_active"):
        ObservationContract().normalize(raw)
