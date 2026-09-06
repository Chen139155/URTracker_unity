"""Observation normalization shared by training and deployment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import numpy as np


class ObservationProfile(str, Enum):
    """Candidate V10 observation profiles.

    The multimodal profile remains the project default.  The mechanical profile
    is retained for the required gaze ablation and does not silently insert a
    zero gaze value.
    """

    MULTIMODAL_V1 = "multimodal_v1"
    MECHANICAL_V1 = "mechanical_v1"
    MULTIMODAL_V2 = "multimodal_v2"
    MECHANICAL_V2 = "mechanical_v2"
    MULTIMODAL_V3 = "multimodal_v3"
    MECHANICAL_V3 = "mechanical_v3"
    MULTIMODAL_V4 = "multimodal_v4"
    MECHANICAL_V4 = "mechanical_v4"
    MULTIMODAL_DIRECT_V1 = "multimodal_direct_v1"
    MECHANICAL_DIRECT_V1 = "mechanical_direct_v1"
    MULTIMODAL_PATIENT_SUPPORT_V1 = "multimodal_patient_support_v1"
    MECHANICAL_PATIENT_SUPPORT_V1 = "mechanical_patient_support_v1"
    MULTIMODAL_PATIENT_RESPONSE_V1 = "multimodal_patient_response_v1"
    MECHANICAL_PATIENT_RESPONSE_V1 = "mechanical_patient_response_v1"
    MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1 = (
        "multimodal_patient_response_gaze_history_v1"
    )
    COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K = (
        "compact_tracking_force_gaze_history_applied_k"
    )
    TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K = (
        "tracking_vector_force_gaze_history_applied_k"
    )
    GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K = (
        "global_target_task_local_motion_force_gaze_history_applied_k"
    )
    GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K = (
        "global_target_task_local_interaction_robot_force_gaze_applied_k"
    )
    GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K = (
        "global_target_task_local_interaction_robot_force_applied_k"
    )


@dataclass(frozen=True)
class ObservationScales:
    e_m_m: float = 0.35
    e_c_m: float = 0.35
    e_current_m: float = 0.35
    e_bar_m: float = 0.35
    e_rate_mps: float = 0.02
    force_n: float = 30.0
    task_support_n: float = 10.850979408344735
    target_center_x_m: float = 0.32
    target_center_y_m: float = -0.20
    target_radius_m: float = 0.08
    target_velocity_mps: float = 2.0 * np.pi * 0.08 / 6.0

    def __post_init__(self) -> None:
        values = np.asarray(
            [
                self.e_m_m,
                self.e_c_m,
                self.e_current_m,
                self.e_bar_m,
                self.e_rate_mps,
                self.force_n,
                self.task_support_n,
                self.target_radius_m,
                self.target_velocity_mps,
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("all observation scales must be finite and positive")
        centers = np.asarray(
            [self.target_center_x_m, self.target_center_y_m],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(centers)):
            raise ValueError("target center coordinates must be finite")


class ObservationContract:
    """Build an ordered float32 observation and fail on missing fields."""

    COMMON_ORDER = (
        "e_m_norm",
        "e_norm",
        "rho",
        "d_e_norm",
        "is_active",
        "f_motion_norm",
        "f_correction_norm",
        "e_bar_norm",
    )

    MULTIMODAL_ORDER = (
        "e_m_norm",
        "e_c_norm",
        "e_norm",
        "rho",
        "d_e_norm",
        "is_active",
        "f_motion_norm",
        "f_correction_norm",
        "e_bar_norm",
    )

    COMMON_V3_ORDER = (
        *COMMON_ORDER,
        "patient_task_support_norm",
        "robot_task_support_norm",
        "assistance_need_norm",
    )

    MULTIMODAL_V3_ORDER = (
        *MULTIMODAL_ORDER,
        "patient_task_support_norm",
        "robot_task_support_norm",
        "assistance_need_norm",
    )

    COMMON_V4_ORDER = (
        *COMMON_V3_ORDER,
        "assistance_gap_norm",
    )

    MULTIMODAL_V4_ORDER = (
        *MULTIMODAL_V3_ORDER,
        "assistance_gap_norm",
    )

    COMMON_DIRECT_ORDER = (
        *COMMON_ORDER,
        "patient_task_support_norm",
        "robot_task_support_norm",
    )

    MULTIMODAL_DIRECT_ORDER = (
        *MULTIMODAL_ORDER,
        "patient_task_support_norm",
        "robot_task_support_norm",
    )

    COMMON_PATIENT_SUPPORT_ORDER = (
        *COMMON_ORDER,
        "patient_task_support_norm",
    )

    MULTIMODAL_PATIENT_SUPPORT_ORDER = (
        *MULTIMODAL_ORDER,
        "patient_task_support_norm",
    )

    PATIENT_RESPONSE_ORDER = (
        "response_e_mean_norm",
        "response_e_std_norm",
        "response_patient_support_mean_norm",
        "response_patient_support_std_norm",
        "response_f_motion_mean_norm",
        "response_f_motion_std_norm",
        "response_f_correction_mean_norm",
        "response_f_correction_std_norm",
    )

    COMMON_PATIENT_RESPONSE_ORDER = (
        *COMMON_PATIENT_SUPPORT_ORDER,
        *PATIENT_RESPONSE_ORDER,
    )

    MULTIMODAL_PATIENT_RESPONSE_ORDER = (
        *MULTIMODAL_PATIENT_SUPPORT_ORDER,
        *PATIENT_RESPONSE_ORDER,
    )

    MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_ORDER = (
        *MULTIMODAL_PATIENT_RESPONSE_ORDER,
        "response_gaze_mean_norm",
        "response_gaze_std_norm",
    )

    COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K_ORDER = (
        "e_c_norm",
        "e_norm",
        "d_e_norm",
        "f_motion_norm",
        "f_correction_norm",
        "response_e_mean_norm",
        "response_e_std_norm",
        "response_f_motion_mean_norm",
        "response_f_motion_std_norm",
        "response_f_correction_mean_norm",
        "response_f_correction_std_norm",
        "response_gaze_mean_norm",
        "response_gaze_std_norm",
        "current_delta_k_norm",
    )

    TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K_ORDER = (
        "e_c_norm",
        "target_x_norm",
        "target_y_norm",
        "target_vx_norm",
        "target_vy_norm",
        "error_x_norm",
        "error_y_norm",
        "d_e_norm",
        "f_motion_norm",
        "f_correction_norm",
        "response_e_mean_norm",
        "response_e_std_norm",
        "response_f_motion_mean_norm",
        "response_f_motion_std_norm",
        "response_f_correction_mean_norm",
        "response_f_correction_std_norm",
        "response_gaze_mean_norm",
        "response_gaze_std_norm",
        "current_delta_k_norm",
    )

    GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K_ORDER = (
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
        "response_e_mean_norm",
        "response_e_std_norm",
        "response_f_motion_mean_norm",
        "response_f_motion_std_norm",
        "response_f_correction_mean_norm",
        "response_f_correction_std_norm",
        "response_gaze_mean_norm",
        "response_gaze_std_norm",
        "current_delta_k_norm",
    )

    GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K_ORDER = (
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

    GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K_ORDER = (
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

    RAW_REQUIRED = {
        ObservationProfile.MULTIMODAL_V1: (
            "e_m_m",
            "e_c_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
        ),
        ObservationProfile.MECHANICAL_V1: (
            "e_m_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
        ),
        ObservationProfile.MULTIMODAL_V2: (
            "e_m_m",
            "e_c_relative",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
        ),
        ObservationProfile.MECHANICAL_V2: (
            "e_m_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
        ),
        ObservationProfile.MULTIMODAL_V3: (
            "e_m_m",
            "e_c_relative",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "robot_task_support_n",
            "assistance_need_score",
        ),
        ObservationProfile.MECHANICAL_V3: (
            "e_m_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "robot_task_support_n",
            "assistance_need_score",
        ),
        ObservationProfile.MULTIMODAL_V4: (
            "e_m_m",
            "e_c_relative",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "robot_task_support_n",
            "assistance_need_score",
            "assistance_gap_score",
        ),
        ObservationProfile.MECHANICAL_V4: (
            "e_m_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "robot_task_support_n",
            "assistance_need_score",
            "assistance_gap_score",
        ),
        ObservationProfile.MULTIMODAL_DIRECT_V1: (
            "e_m_m",
            "e_c_relative",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "robot_task_support_n",
        ),
        ObservationProfile.MECHANICAL_DIRECT_V1: (
            "e_m_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "robot_task_support_n",
        ),
        ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1: (
            "e_m_m",
            "e_c_relative",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
        ),
        ObservationProfile.MECHANICAL_PATIENT_SUPPORT_V1: (
            "e_m_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
        ),
        ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1: (
            "e_m_m",
            "e_c_relative",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "response_e_mean_m",
            "response_e_std_m",
            "response_patient_support_mean_n",
            "response_patient_support_std_n",
            "response_f_motion_mean_n",
            "response_f_motion_std_n",
            "response_f_correction_mean_n",
            "response_f_correction_std_n",
        ),
        ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1: (
            "e_m_m",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
            "response_e_mean_m",
            "response_e_std_m",
            "response_patient_support_mean_n",
            "response_patient_support_std_n",
            "response_f_motion_mean_n",
            "response_f_motion_std_n",
            "response_f_correction_mean_n",
            "response_f_correction_std_n",
        ),
        ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1: (
            "e_m_m",
            "e_c_relative",
            "e_current_m",
            "e_bar_m",
            "e_rate_mps",
            "rho",
            "is_active",
            "f_motion_n",
            "f_correction_n",
            "patient_task_support_n",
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
        ),
        ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K: (
            "e_c_relative",
            "e_current_m",
            "e_rate_mps",
            "f_motion_n",
            "f_correction_n",
            "response_e_mean_m",
            "response_e_std_m",
            "response_f_motion_mean_n",
            "response_f_motion_std_n",
            "response_f_correction_mean_n",
            "response_f_correction_std_n",
            "response_gaze_mean_relative",
            "response_gaze_std_relative",
            "current_delta_k_norm",
        ),
        ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K: (
            "e_c_relative",
            "target_x_m",
            "target_y_m",
            "target_vx_mps",
            "target_vy_mps",
            "error_x_m",
            "error_y_m",
            "e_rate_mps",
            "f_motion_n",
            "f_correction_n",
            "response_e_mean_m",
            "response_e_std_m",
            "response_f_motion_mean_n",
            "response_f_motion_std_n",
            "response_f_correction_mean_n",
            "response_f_correction_std_n",
            "response_gaze_mean_relative",
            "response_gaze_std_relative",
            "current_delta_k_norm",
        ),
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K: (
            "e_c_relative",
            "target_x_m",
            "target_y_m",
            "target_vx_mps",
            "target_vy_mps",
            "error_x_m",
            "error_y_m",
            "e_rate_mps",
            "f_motion_n",
            "f_correction_n",
            "response_e_mean_m",
            "response_e_std_m",
            "response_f_motion_mean_n",
            "response_f_motion_std_n",
            "response_f_correction_mean_n",
            "response_f_correction_std_n",
            "response_gaze_mean_relative",
            "response_gaze_std_relative",
            "current_delta_k_norm",
        ),
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K: (
            "e_c_relative",
            "target_x_m",
            "target_y_m",
            "target_vx_mps",
            "target_vy_mps",
            "error_x_m",
            "error_y_m",
            "e_rate_mps",
            "f_motion_n",
            "f_correction_n",
            "robot_force_motion_n",
            "robot_force_correction_n",
            "current_delta_k_norm",
        ),
        ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K: (
            "target_x_m",
            "target_y_m",
            "target_vx_mps",
            "target_vy_mps",
            "error_x_m",
            "error_y_m",
            "e_rate_mps",
            "f_motion_n",
            "f_correction_n",
            "robot_force_motion_n",
            "robot_force_correction_n",
            "current_delta_k_norm",
        ),
    }

    def __init__(
        self,
        profile: ObservationProfile | str = ObservationProfile.MULTIMODAL_V1,
        *,
        scales: ObservationScales | None = None,
    ) -> None:
        self.profile = ObservationProfile(profile)
        self.scales = scales or ObservationScales()
        if (
            self.profile
            is ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K
        ):
            self.order = (
                self.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K_ORDER
            )
        elif (
            self.profile
            is ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K
        ):
            self.order = (
                self.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K_ORDER
            )
        elif (
            self.profile
            is ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K
        ):
            self.order = (
                self.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K_ORDER
            )
        elif (
            self.profile
            is ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K
        ):
            self.order = self.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K_ORDER
        elif (
            self.profile
            is ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K
        ):
            self.order = (
                self.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K_ORDER
            )
        elif (
            self.profile
            is ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1
        ):
            self.order = self.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_ORDER
        elif self.profile is ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1:
            self.order = self.MULTIMODAL_PATIENT_RESPONSE_ORDER
        elif self.profile is ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1:
            self.order = self.COMMON_PATIENT_RESPONSE_ORDER
        elif self.profile is ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1:
            self.order = self.MULTIMODAL_PATIENT_SUPPORT_ORDER
        elif self.profile is ObservationProfile.MECHANICAL_PATIENT_SUPPORT_V1:
            self.order = self.COMMON_PATIENT_SUPPORT_ORDER
        elif self.profile is ObservationProfile.MULTIMODAL_DIRECT_V1:
            self.order = self.MULTIMODAL_DIRECT_ORDER
        elif self.profile is ObservationProfile.MECHANICAL_DIRECT_V1:
            self.order = self.COMMON_DIRECT_ORDER
        elif self.profile is ObservationProfile.MULTIMODAL_V4:
            self.order = self.MULTIMODAL_V4_ORDER
        elif self.profile is ObservationProfile.MECHANICAL_V4:
            self.order = self.COMMON_V4_ORDER
        elif self.profile is ObservationProfile.MULTIMODAL_V3:
            self.order = self.MULTIMODAL_V3_ORDER
        elif self.profile is ObservationProfile.MECHANICAL_V3:
            self.order = self.COMMON_V3_ORDER
        elif self.profile in (
            ObservationProfile.MULTIMODAL_V1,
            ObservationProfile.MULTIMODAL_V2,
        ):
            self.order = self.MULTIMODAL_ORDER
        else:
            self.order = self.COMMON_ORDER

    @property
    def dimension(self) -> int:
        return len(self.order)

    def normalize(self, raw: Mapping[str, float]) -> np.ndarray:
        missing = [name for name in self.RAW_REQUIRED[self.profile] if name not in raw]
        if missing:
            raise KeyError(f"missing required observation fields: {missing}")

        values = {name: float(raw[name]) for name in self.RAW_REQUIRED[self.profile]}
        if not np.all(np.isfinite(list(values.values()))):
            raise ValueError("observation contains NaN or Inf")
        if self.profile in (
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K,
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K,
        ):
            target_offset = np.asarray(
                [
                    values["target_x_m"] - self.scales.target_center_x_m,
                    values["target_y_m"] - self.scales.target_center_y_m,
                ],
                dtype=np.float64,
            )
            radius = float(np.linalg.norm(target_offset))
            if radius <= np.finfo(np.float64).eps:
                raise ValueError("target position cannot define the task-local frame")
            radial = target_offset / radius
            tangent = np.asarray([-radial[1], radial[0]], dtype=np.float64)
            target_velocity = np.asarray(
                [values["target_vx_mps"], values["target_vy_mps"]],
                dtype=np.float64,
            )
            if float(np.dot(tangent, target_velocity)) < 0.0:
                tangent = -tangent
            signed_error = np.asarray(
                [values["error_x_m"], values["error_y_m"]],
                dtype=np.float64,
            )
            vector = {
                "target_x_norm": np.clip(
                    target_offset[0] / self.scales.target_radius_m,
                    -1.0,
                    1.0,
                ),
                "target_y_norm": np.clip(
                    target_offset[1] / self.scales.target_radius_m,
                    -1.0,
                    1.0,
                ),
                "target_v_radial_norm": np.clip(
                    np.dot(target_velocity, radial) / self.scales.target_velocity_mps,
                    -1.0,
                    1.0,
                ),
                "target_v_tangential_norm": np.clip(
                    np.dot(target_velocity, tangent) / self.scales.target_velocity_mps,
                    -1.0,
                    1.0,
                ),
                "error_radial_norm": np.clip(
                    np.dot(signed_error, radial) / self.scales.e_current_m,
                    -1.0,
                    1.0,
                ),
                "error_tangential_norm": np.clip(
                    np.dot(signed_error, tangent) / self.scales.e_current_m,
                    -1.0,
                    1.0,
                ),
                "d_e_norm": np.clip(
                    values["e_rate_mps"] / self.scales.e_rate_mps,
                    -1.0,
                    1.0,
                ),
                "f_motion_norm": np.clip(
                    values["f_motion_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "f_correction_norm": np.clip(
                    values["f_correction_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "current_delta_k_norm": np.clip(
                    values["current_delta_k_norm"], -1.0, 1.0
                ),
            }
            if (
                self.profile
                is not ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K
            ):
                vector["e_c_norm"] = np.clip(
                    values["e_c_relative"], 0.0, 1.0
                )
            if (
                self.profile
                is ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_MOTION_FORCE_GAZE_HISTORY_APPLIED_K
            ):
                vector.update(
                    {
                        "response_e_mean_norm": np.clip(
                            values["response_e_mean_m"]
                            / self.scales.e_current_m,
                            0.0,
                            1.0,
                        ),
                        "response_e_std_norm": np.clip(
                            values["response_e_std_m"]
                            / self.scales.e_current_m,
                            0.0,
                            1.0,
                        ),
                        "response_f_motion_mean_norm": np.clip(
                            values["response_f_motion_mean_n"]
                            / self.scales.force_n,
                            -1.0,
                            1.0,
                        ),
                        "response_f_motion_std_norm": np.clip(
                            values["response_f_motion_std_n"]
                            / self.scales.force_n,
                            0.0,
                            1.0,
                        ),
                        "response_f_correction_mean_norm": np.clip(
                            values["response_f_correction_mean_n"]
                            / self.scales.force_n,
                            -1.0,
                            1.0,
                        ),
                        "response_f_correction_std_norm": np.clip(
                            values["response_f_correction_std_n"]
                            / self.scales.force_n,
                            0.0,
                            1.0,
                        ),
                        "response_gaze_mean_norm": np.clip(
                            values["response_gaze_mean_relative"], 0.0, 1.0
                        ),
                        "response_gaze_std_norm": np.clip(
                            values["response_gaze_std_relative"], 0.0, 1.0
                        ),
                    }
                )
            else:
                vector.update(
                    {
                        "robot_force_motion_norm": np.clip(
                            values["robot_force_motion_n"]
                            / self.scales.force_n,
                            -1.0,
                            1.0,
                        ),
                        "robot_force_correction_norm": np.clip(
                            values["robot_force_correction_n"]
                            / self.scales.force_n,
                            -1.0,
                            1.0,
                        ),
                    }
                )
            return np.asarray([vector[name] for name in self.order], dtype=np.float32)
        if (
            self.profile
            is ObservationProfile.TRACKING_VECTOR_FORCE_GAZE_HISTORY_APPLIED_K
        ):
            vector = {
                "e_c_norm": np.clip(values["e_c_relative"], 0.0, 1.0),
                "target_x_norm": np.clip(
                    (values["target_x_m"] - self.scales.target_center_x_m)
                    / self.scales.target_radius_m,
                    -1.0,
                    1.0,
                ),
                "target_y_norm": np.clip(
                    (values["target_y_m"] - self.scales.target_center_y_m)
                    / self.scales.target_radius_m,
                    -1.0,
                    1.0,
                ),
                "target_vx_norm": np.clip(
                    values["target_vx_mps"] / self.scales.target_velocity_mps,
                    -1.0,
                    1.0,
                ),
                "target_vy_norm": np.clip(
                    values["target_vy_mps"] / self.scales.target_velocity_mps,
                    -1.0,
                    1.0,
                ),
                "error_x_norm": np.clip(
                    values["error_x_m"] / self.scales.e_current_m,
                    -1.0,
                    1.0,
                ),
                "error_y_norm": np.clip(
                    values["error_y_m"] / self.scales.e_current_m,
                    -1.0,
                    1.0,
                ),
                "d_e_norm": np.clip(
                    values["e_rate_mps"] / self.scales.e_rate_mps,
                    -1.0,
                    1.0,
                ),
                "f_motion_norm": np.clip(
                    values["f_motion_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "f_correction_norm": np.clip(
                    values["f_correction_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "response_e_mean_norm": np.clip(
                    values["response_e_mean_m"] / self.scales.e_current_m,
                    0.0,
                    1.0,
                ),
                "response_e_std_norm": np.clip(
                    values["response_e_std_m"] / self.scales.e_current_m,
                    0.0,
                    1.0,
                ),
                "response_f_motion_mean_norm": np.clip(
                    values["response_f_motion_mean_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "response_f_motion_std_norm": np.clip(
                    values["response_f_motion_std_n"] / self.scales.force_n,
                    0.0,
                    1.0,
                ),
                "response_f_correction_mean_norm": np.clip(
                    values["response_f_correction_mean_n"]
                    / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "response_f_correction_std_norm": np.clip(
                    values["response_f_correction_std_n"]
                    / self.scales.force_n,
                    0.0,
                    1.0,
                ),
                "response_gaze_mean_norm": np.clip(
                    values["response_gaze_mean_relative"],
                    0.0,
                    1.0,
                ),
                "response_gaze_std_norm": np.clip(
                    values["response_gaze_std_relative"],
                    0.0,
                    1.0,
                ),
                "current_delta_k_norm": np.clip(
                    values["current_delta_k_norm"],
                    -1.0,
                    1.0,
                ),
            }
            return np.asarray([vector[name] for name in self.order], dtype=np.float32)
        if (
            self.profile
            is ObservationProfile.COMPACT_TRACKING_FORCE_GAZE_HISTORY_APPLIED_K
        ):
            compact = {
                "e_c_norm": np.clip(values["e_c_relative"], 0.0, 1.0),
                "e_norm": np.clip(
                    values["e_current_m"] / self.scales.e_current_m,
                    0.0,
                    1.0,
                ),
                "d_e_norm": np.clip(
                    values["e_rate_mps"] / self.scales.e_rate_mps,
                    -1.0,
                    1.0,
                ),
                "f_motion_norm": np.clip(
                    values["f_motion_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "f_correction_norm": np.clip(
                    values["f_correction_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "response_e_mean_norm": np.clip(
                    values["response_e_mean_m"] / self.scales.e_current_m,
                    0.0,
                    1.0,
                ),
                "response_e_std_norm": np.clip(
                    values["response_e_std_m"] / self.scales.e_current_m,
                    0.0,
                    1.0,
                ),
                "response_f_motion_mean_norm": np.clip(
                    values["response_f_motion_mean_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "response_f_motion_std_norm": np.clip(
                    values["response_f_motion_std_n"] / self.scales.force_n,
                    0.0,
                    1.0,
                ),
                "response_f_correction_mean_norm": np.clip(
                    values["response_f_correction_mean_n"] / self.scales.force_n,
                    -1.0,
                    1.0,
                ),
                "response_f_correction_std_norm": np.clip(
                    values["response_f_correction_std_n"] / self.scales.force_n,
                    0.0,
                    1.0,
                ),
                "response_gaze_mean_norm": np.clip(
                    values["response_gaze_mean_relative"],
                    0.0,
                    1.0,
                ),
                "response_gaze_std_norm": np.clip(
                    values["response_gaze_std_relative"],
                    0.0,
                    1.0,
                ),
                "current_delta_k_norm": np.clip(
                    values["current_delta_k_norm"],
                    -1.0,
                    1.0,
                ),
            }
            return np.asarray(
                [compact[name] for name in self.order],
                dtype=np.float32,
            )
        if values["is_active"] not in (0.0, 1.0):
            raise ValueError("is_active must be exactly 0 or 1")

        normalized = {
            "e_m_norm": np.clip(values["e_m_m"] / self.scales.e_m_m, 0.0, 1.0),
            "e_norm": np.clip(
                values["e_current_m"] / self.scales.e_current_m, 0.0, 1.0
            ),
            "rho": np.clip(values["rho"], 0.0, 1.0),
            "d_e_norm": np.clip(
                values["e_rate_mps"] / self.scales.e_rate_mps, -1.0, 1.0
            ),
            "is_active": values["is_active"],
            "f_motion_norm": np.clip(
                values["f_motion_n"] / self.scales.force_n, -1.0, 1.0
            ),
            "f_correction_norm": np.clip(
                values["f_correction_n"] / self.scales.force_n, -1.0, 1.0
            ),
            "e_bar_norm": np.clip(
                values["e_bar_m"] / self.scales.e_bar_m, 0.0, 1.0
            ),
        }
        if self.profile is ObservationProfile.MULTIMODAL_V1:
            normalized["e_c_norm"] = np.clip(
                values["e_c_m"] / self.scales.e_c_m, 0.0, 1.0
            )
        elif self.profile is ObservationProfile.MULTIMODAL_V2:
            normalized["e_c_norm"] = np.clip(
                values["e_c_relative"], 0.0, 1.0
            )
        elif self.profile is ObservationProfile.MULTIMODAL_V3:
            normalized["e_c_norm"] = np.clip(
                values["e_c_relative"], 0.0, 1.0
            )
        elif self.profile in (
            ObservationProfile.MULTIMODAL_V4,
            ObservationProfile.MULTIMODAL_DIRECT_V1,
            ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
        ):
            normalized["e_c_norm"] = np.clip(
                values["e_c_relative"], 0.0, 1.0
            )
        if self.profile in (
            ObservationProfile.MULTIMODAL_V3,
            ObservationProfile.MECHANICAL_V3,
            ObservationProfile.MULTIMODAL_V4,
            ObservationProfile.MECHANICAL_V4,
        ):
            normalized["patient_task_support_norm"] = np.clip(
                values["patient_task_support_n"]
                / self.scales.task_support_n,
                0.0,
                1.0,
            )
            normalized["robot_task_support_norm"] = np.clip(
                values["robot_task_support_n"]
                / self.scales.task_support_n,
                0.0,
                1.0,
            )
            normalized["assistance_need_norm"] = np.clip(
                values["assistance_need_score"],
                0.0,
                1.0,
            )
        if self.profile in (
            ObservationProfile.MULTIMODAL_DIRECT_V1,
            ObservationProfile.MECHANICAL_DIRECT_V1,
        ):
            normalized["patient_task_support_norm"] = np.clip(
                values["patient_task_support_n"]
                / self.scales.task_support_n,
                0.0,
                1.0,
            )
            normalized["robot_task_support_norm"] = np.clip(
                values["robot_task_support_n"]
                / self.scales.task_support_n,
                0.0,
                1.0,
            )
        if self.profile in (
            ObservationProfile.MULTIMODAL_PATIENT_SUPPORT_V1,
            ObservationProfile.MECHANICAL_PATIENT_SUPPORT_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
        ):
            normalized["patient_task_support_norm"] = np.clip(
                values["patient_task_support_n"]
                / self.scales.task_support_n,
                0.0,
                1.0,
            )
        if self.profile in (
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MECHANICAL_PATIENT_RESPONSE_V1,
            ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1,
        ):
            normalized.update(
                {
                    "response_e_mean_norm": np.clip(
                        values["response_e_mean_m"]
                        / self.scales.e_current_m,
                        0.0,
                        1.0,
                    ),
                    "response_e_std_norm": np.clip(
                        values["response_e_std_m"]
                        / self.scales.e_current_m,
                        0.0,
                        1.0,
                    ),
                    "response_patient_support_mean_norm": np.clip(
                        values["response_patient_support_mean_n"]
                        / self.scales.task_support_n,
                        0.0,
                        1.0,
                    ),
                    "response_patient_support_std_norm": np.clip(
                        values["response_patient_support_std_n"]
                        / self.scales.task_support_n,
                        0.0,
                        1.0,
                    ),
                    "response_f_motion_mean_norm": np.clip(
                        values["response_f_motion_mean_n"]
                        / self.scales.force_n,
                        -1.0,
                        1.0,
                    ),
                    "response_f_motion_std_norm": np.clip(
                        values["response_f_motion_std_n"]
                        / self.scales.force_n,
                        0.0,
                        1.0,
                    ),
                    "response_f_correction_mean_norm": np.clip(
                        values["response_f_correction_mean_n"]
                        / self.scales.force_n,
                        -1.0,
                        1.0,
                    ),
                    "response_f_correction_std_norm": np.clip(
                        values["response_f_correction_std_n"]
                        / self.scales.force_n,
                        0.0,
                        1.0,
                    ),
                }
            )
        if (
            self.profile
            is ObservationProfile.MULTIMODAL_PATIENT_RESPONSE_GAZE_HISTORY_V1
        ):
            normalized.update(
                {
                    "response_gaze_mean_norm": np.clip(
                        values["response_gaze_mean_relative"],
                        0.0,
                        1.0,
                    ),
                    "response_gaze_std_norm": np.clip(
                        values["response_gaze_std_relative"],
                        0.0,
                        1.0,
                    ),
                }
            )
        if self.profile in (
            ObservationProfile.MULTIMODAL_V4,
            ObservationProfile.MECHANICAL_V4,
        ):
            normalized["assistance_gap_norm"] = np.clip(
                values["assistance_gap_score"],
                -1.0,
                1.0,
            )

        return np.asarray([normalized[name] for name in self.order], dtype=np.float32)
