from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from v10_policy.real_robot_outer_bridge_0811 import (
    CalibratedRealRobotImpedanceMap,
    EXPECTED_A_CHECKPOINT_SHA256,
    EXPECTED_B_CHECKPOINT_SHA256,
    RealRobotObservableSample,
    RealRobotOuterBridge0811,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
A_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "real_robot_abcd_comparison_set"
    / "A_full_multimodal_policy"
    / "final_policy.checkpoint.pt"
)
B_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "real_robot_abcd_comparison_set"
    / "B_no_gaze_policy"
    / "final_policy.checkpoint.pt"
)
INNER_0811 = (
    WORKSPACE_ROOT
    / "URTracker_unity"
    / "Unity_py_comunicate"
    / "UR5_admittance"
    / "RL_admittance_test_0811.py"
)
MAIN_0811 = (
    WORKSPACE_ROOT
    / "URTracker_unity"
    / "Unity_py_comunicate"
    / "main_test_0811.py"
)
PHASE1_CONFIG_0811 = (
    WORKSPACE_ROOT
    / "URTracker_unity"
    / "Unity_py_comunicate"
    / "configs"
    / "sim2real_phase1_baseline.json"
)


def test_stage3_calibrated_mapping_locks_all_eight_action_points() -> None:
    mapping = CalibratedRealRobotImpedanceMap()
    residuals = np.asarray([-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0, 1.2])
    expected_k = np.asarray(
        [300.0, 337.5, 375.0, 412.5, 450.0, 595.8333333333334,
         741.6666666666667, 800.0]
    )

    for residual, stiffness in zip(residuals, expected_k):
        parameters = mapping.residual_to_parameters(float(residual))
        np.testing.assert_allclose(parameters.k, [stiffness, stiffness])
        np.testing.assert_allclose(
            parameters.d,
            np.full(2, 225.0 * np.sqrt(stiffness / 600.0)),
        )
        np.testing.assert_array_equal(parameters.m, [100.0, 100.0])
        np.testing.assert_allclose(mapping.stiffness_to_residual(stiffness), residual)


def test_stage3_calibrated_mapping_round_trips_and_clamps_only_measured_k() -> None:
    mapping = CalibratedRealRobotImpedanceMap()
    for residual in (-0.8, -0.73, -0.2, 0.0, 0.31, 1.0, 1.2):
        stiffness = float(mapping.residual_to_parameters(residual).k[0])
        np.testing.assert_allclose(mapping.stiffness_to_residual(stiffness), residual)

    assert mapping.stiffness_to_residual(100.0) == -0.8
    assert mapping.stiffness_to_residual(1000.0) == 1.2
    with np.testing.assert_raises(ValueError):
        mapping.residual_to_parameters(-0.800001)
    with np.testing.assert_raises(ValueError):
        mapping.residual_to_parameters(1.200001)


def test_stage3_calibrated_mapping_preserves_assistance_direction() -> None:
    mapping = CalibratedRealRobotImpedanceMap()
    assert mapping.residual_to_parameters(-0.1).k[0] < 450.0
    assert mapping.residual_to_parameters(0.0).k[0] == 450.0
    assert mapping.residual_to_parameters(0.1).k[0] > 450.0


def test_0811_runtime_uses_approved_task_start_pose_for_center_and_inner_loop() -> None:
    config = json.loads(PHASE1_CONFIG_0811.read_text(encoding="utf-8"))
    start_pose = np.asarray(config["task_start_pose"], dtype=np.float64)
    main_source = MAIN_0811.read_text(encoding="utf-8")

    assert start_pose.shape == (6,)
    assert np.all(np.isfinite(start_pose))
    np.testing.assert_allclose(
        start_pose,
        [
            0.5084145643104601,
            -0.06682487831959133,
            0.1663916549181313,
            0.13337828199005158,
            3.1233095359814933,
            0.025942332499772965,
        ],
    )
    assert "pos_cg, pos_cr = [0.0, 0.0], task_start_pose[:2].tolist()" in main_source
    assert "desired_pose=task_start_pose" in main_source
    assert "queue.Queue(), queue.Queue(maxsize=10)" in main_source
    assert "if elapsed_time < target_period and r2g_q.empty():" in main_source
    assert "robot_state_sample_updated = False" in main_source
    assert "not use_robot or robot_state_sample_updated" in main_source
    assert 'state.get("robot_monotonic_time_s", time.perf_counter())' in main_source
    assert "physical_sample_monotonic_s" in main_source
    assert '"task_center_xy_m": task_start_pose[:2].tolist()' in main_source
    assert 'getattr(ur5, "start_pose_reset", None)' in main_source
    assert '"task_start_pose_m_rad": task_start_pose.tolist()' in main_source
    assert "r_g, r_r = 4.0, 0.08" in main_source


def test_0811_runtime_accepts_clean_operator_stop_as_complete() -> None:
    main_source = MAIN_0811.read_text(encoding="utf-8")
    assert '"operator_requested_exit",' in main_source
    assert '"keyboard_interrupt",' in main_source
    assert "and runtime_exception is None" in main_source


def test_0811_stationary_commissioning_is_isolated_and_self_terminating() -> None:
    main_source = MAIN_0811.read_text(encoding="utf-8")
    inner_source = INNER_0811.read_text(encoding="utf-8")
    passive_source = inner_source.split(
        "class PassiveStationaryRecorder0811:", 1
    )[1].split("class KalmanFilter:", 1)[0]

    assert 'choices=["none", "stationary", "k-neutral"]' in main_source
    assert 'stationary_active = args.commissioning_mode == "stationary"' in main_source
    assert "PassiveStationaryRecorder0811 if stationary_active else AdmittanceForceMode" in main_source
    assert "if use_robot and not stationary_active:" in main_source
    assert "if not stationary_active and not target_queue.empty():" in main_source
    assert "if not stationary_active and not task_stage_queue.empty():" in main_source
    assert "if use_robot and not stationary_active:" in main_source
    assert "stationary_recording_duration_s = 20.0" in main_source
    assert 'runtime_stop_reason = "stationary_recording_complete"' in main_source
    assert 'runtime_stop_reason = "stationary_interaction_force_limit"' in main_source
    assert '"outer_parameter_updates_enabled": False' in main_source
    assert '"passive_rtde_force_sensor_only": True' in main_source
    assert "getDataSnapshot(RTDE_RECORDING_FIELDS_0811)" in passive_source
    assert "hex.udp_get()" in passive_source
    for forbidden in (
        "reset_error",
        "init_force_remote",
        "set_force_remote",
        "send_force_mode_command",
        "update_admittance_params",
    ):
        assert forbidden not in passive_source


def _sample(
    timestamp_s: float,
    *,
    target_xy_m: tuple[float, float] = (0.68, -0.05),
    endpoint_xy_m: tuple[float, float] = (0.65, -0.05),
    current_k_n_per_m: float = 450.0,
    gaze_relative_error: float = 0.1,
) -> RealRobotObservableSample:
    return RealRobotObservableSample(
        timestamp_s=timestamp_s,
        target_xy_m=np.asarray(target_xy_m, dtype=np.float64),
        endpoint_xy_m=np.asarray(endpoint_xy_m, dtype=np.float64),
        gaze_relative_error=gaze_relative_error,
        interaction_force_xy_n=np.asarray([1.5, -0.5], dtype=np.float64),
        robot_command_force_xy_n=np.asarray([2.0, 0.25], dtype=np.float64),
        current_k_n_per_m=current_k_n_per_m,
    )


def test_condition_d_emits_the_fixed_real_robot_reference() -> None:
    bridge = RealRobotOuterBridge0811(
        condition="D",
        task_center_xy_m=(0.6, -0.05),
    )

    decision = bridge.step(_sample(0.0))

    assert decision is not None
    np.testing.assert_array_equal(decision.parameters["K"], [450.0] * 3)
    np.testing.assert_allclose(
        decision.parameters["D"], [194.85571585149867] * 3
    )
    np.testing.assert_array_equal(decision.parameters["M"], [100.0] * 3)


def test_condition_c_switches_at_the_20_mm_task_boundary() -> None:
    bridge = RealRobotOuterBridge0811(
        condition="C",
        task_center_xy_m=(0.6, -0.05),
    )

    inside = bridge.step(
        _sample(0.0, endpoint_xy_m=(0.661, -0.05))
    )
    outside = bridge.step(
        _sample(0.5, endpoint_xy_m=(0.659, -0.05))
    )

    assert inside is not None and outside is not None
    assert inside.mode == "inside_tolerance"
    assert inside.requested_delta_k is None
    np.testing.assert_array_equal(inside.parameters["K"], [450.0] * 3)
    assert outside.mode == "outside_tolerance"
    np.testing.assert_array_equal(outside.parameters["K"], [800.0] * 3)


def test_condition_a_loads_the_frozen_checkpoint_and_never_updates_it() -> None:
    bridge = RealRobotOuterBridge0811(
        condition="A",
        task_center_xy_m=(0.6, -0.05),
        a_checkpoint=A_CHECKPOINT,
    )
    assert bridge.learner is not None
    update_count = bridge.learner.update_count

    first = bridge.step(_sample(0.0))
    too_early = bridge.step(_sample(0.49))
    second = bridge.step(_sample(0.5))

    assert first is not None and second is not None
    assert too_early is None
    assert first.decision_index == 0
    assert second.decision_index == 1
    assert bridge.history.valid.sum() == 2.0
    assert bridge.checkpoint_sha256 == EXPECTED_A_CHECKPOINT_SHA256
    assert bridge.learner.update_count == update_count
    assert all(np.isfinite(value).all() for value in second.parameters.values())
    assert second.observation_profile is not None
    assert second.observation_order is not None and len(second.observation_order) == 13
    assert second.raw_observation is not None
    assert second.normalized_observation is not None
    assert second.history_observations is not None
    assert second.history_previous_actions is not None
    assert second.history_valid is not None
    assert second.inference_started_monotonic_s is not None
    assert second.inference_completed_monotonic_s is not None
    assert second.inference_completed_monotonic_s >= second.inference_started_monotonic_s
    assert second.inference_latency_s is not None and second.inference_latency_s >= 0.0
    assert second.requested_delta_k is not None
    expected = bridge.impedance_map.residual_to_parameters(
        second.requested_delta_k
    )
    np.testing.assert_allclose(second.parameters["K"][:2], expected.k)
    np.testing.assert_allclose(second.parameters["D"][:2], expected.d)


def test_condition_a_observes_current_k_through_the_inverse_calibration() -> None:
    bridge = RealRobotOuterBridge0811(
        condition="A",
        task_center_xy_m=(0.6, -0.05),
        a_checkpoint=A_CHECKPOINT,
    )

    lower = bridge.step(_sample(0.0, current_k_n_per_m=300.0))
    assert lower is not None and lower.raw_observation is not None
    assert lower.raw_observation["current_delta_k_norm"] == -1.0
    assert lower.history_previous_actions is not None
    assert lower.history_previous_actions[-1] == -1.0

    bridge.reset()
    neutral = bridge.step(_sample(0.0, current_k_n_per_m=450.0))
    assert neutral is not None and neutral.raw_observation is not None
    np.testing.assert_allclose(neutral.raw_observation["current_delta_k_norm"], 0.0)
    assert neutral.history_previous_actions is not None
    np.testing.assert_allclose(neutral.history_previous_actions[-1], 0.0)

    bridge.reset()
    upper = bridge.step(_sample(0.0, current_k_n_per_m=800.0))
    assert upper is not None and upper.raw_observation is not None
    assert upper.raw_observation["current_delta_k_norm"] == 1.0
    assert upper.history_previous_actions is not None
    assert upper.history_previous_actions[-1] == 1.0


def test_condition_b_loads_its_independent_checkpoint_without_gaze_input() -> None:
    low_gaze = RealRobotOuterBridge0811(
        condition="B",
        task_center_xy_m=(0.6, -0.05),
        b_checkpoint=B_CHECKPOINT,
    )
    high_gaze = RealRobotOuterBridge0811(
        condition="B",
        task_center_xy_m=(0.6, -0.05),
        b_checkpoint=B_CHECKPOINT,
    )
    assert low_gaze.learner is not None and high_gaze.learner is not None
    update_count = low_gaze.learner.update_count

    low_first = low_gaze.step(_sample(0.0, gaze_relative_error=0.0))
    high_first = high_gaze.step(_sample(0.0, gaze_relative_error=1.0))
    low_second = low_gaze.step(_sample(0.5, gaze_relative_error=0.0))
    high_second = high_gaze.step(_sample(0.5, gaze_relative_error=1.0))

    assert low_first is not None and high_first is not None
    assert low_second is not None and high_second is not None
    assert low_gaze.observation_dimension == 12
    assert low_gaze.history.observations.shape == (8, 12)
    assert low_gaze.checkpoint_sha256 == EXPECTED_B_CHECKPOINT_SHA256
    assert low_gaze.learner.update_count == update_count
    assert low_first.requested_delta_k == high_first.requested_delta_k
    assert low_second.requested_delta_k == high_second.requested_delta_k
    assert low_second.observation_order is not None
    assert len(low_second.observation_order) == 12
    assert low_second.raw_observation is not None
    assert "e_c_relative" not in low_second.raw_observation
    assert low_second.normalized_observation == high_second.normalized_observation
    for name in ("K", "D", "M"):
        np.testing.assert_array_equal(
            low_second.parameters[name], high_second.parameters[name]
        )


def test_0811_runtime_uses_the_new_bridge_and_persists_inner_telemetry() -> None:
    main_source = MAIN_0811.read_text(encoding="utf-8")
    inner_source = INNER_0811.read_text(encoding="utf-8")

    assert "from sac_runtime import SACBridge" not in main_source
    assert "RealRobotOuterBridge0811" in main_source
    assert 'choices=["off", "A", "B", "C", "D"]' in main_source
    assert 'choices=["shadow", "active"]' in main_source
    assert 'if outer_active and use_robot and not spasm_active:' in main_source
    assert '--outer-a-base-k' not in main_source
    assert '--outer-a-base-d' not in main_source
    assert '--outer-b-base-k' not in main_source
    assert '--outer-b-base-d' not in main_source
    assert '--outer-c-low-k' not in main_source
    assert '--outer-c-high-k' not in main_source
    assert '"outer_impedance_mapping"' in main_source
    assert "if enable_mcts:" in main_source
    assert "legacy_v9_control_enabled = False" in main_source
    assert "does not permit legacy V9 MCTS/difficulty control" in main_source
    assert "if legacy_v9_control_enabled and difficulty_level != _last_d_level:" in main_source
    assert "if legacy_v9_control_enabled and is_transitioning:" in main_source
    assert "if legacy_v9_control_enabled:\n                try:\n                    mcts_action_data" in main_source
    assert "RealRobotPaperTrace0811" in main_source
    assert "write_paper_sidecars" in main_source
    assert '"outer_raw_observation_json"' in main_source
    assert '"outer_history_observations_json"' in main_source
    assert '"gaze_target_relative_error"' in main_source
    assert '"interaction_force_interpretation"' in main_source
    assert "EXPECTED_B_CHECKPOINT_SHA256" in main_source
    assert '"outer_b_checkpoint_sha256"' in main_source
    assert 'parser.add_argument("--task-id"' in main_source
    assert '"record_key": record_key' in main_source
    assert '"task_id": args.task_id' in main_source
    for field in (
        "command_fx",
        "command_fy",
        "command_fz",
        "command_force_norm",
        "K_0",
        "D_0",
        "M_0",
        "force_sensor_raw_fx_n",
        "force_sensor_raw_tx_nm",
        "position_force_x_n",
        "damping_force_x_n",
        "inertia_force_x_n",
        "pre_limit_force_x_n",
        "command_send_duration_s",
    ):
        assert f"'{field}'" in inner_source
