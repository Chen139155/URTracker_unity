import numpy as np

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_bridge.observation_contract import ObservationContract
from v10_env.force_frame import TaskForceFrame
from v10_env.impedance import compute_impedance_wrench
from v10_env.reward import compute_aan_reward
from v10_safety.safety_layer import SafetyLayer, SafetyState


def test_core_pipeline_smoke() -> None:
    force_projection = TaskForceFrame().project(
        force_xy_n=[4.0, -2.0],
        endpoint_xy_m=[0.00, 0.00],
        target_xy_m=[0.01, 0.00],
        target_velocity_xy_mps=[0.00, 0.05],
    )
    raw_observation = {
        "e_m_m": 0.012,
        "e_c_m": 0.020,
        "e_current_m": 0.010,
        "e_bar_m": 0.011,
        "e_rate_mps": -0.002,
        "rho": 0.4,
        "is_active": 1.0,
        "f_motion_n": force_projection.motion_n,
        "f_correction_n": force_projection.correction_n,
    }
    observation = ObservationContract().normalize(raw_observation)
    assert observation.shape == (9,)

    action_contract = ActionContract(
        "kd_v1",
        rate_limits_per_second={"delta_k": 100.0, "delta_d": 100.0},
    )
    base = ImpedanceParameters(
        k=np.array([600.0, 600.0]),
        d=np.array([225.0, 225.0]),
        m=np.array([100.0, 100.0]),
    )
    safety = SafetyLayer(
        action_contract=action_contract,
        base_parameters=base,
    )
    decision = safety.step(
        timestamp_seconds=0.0,
        dt_seconds=0.02,
        measured_force_xy_n=[4.0, -2.0],
        raw_policy_action=[0.1, -0.05],
    )
    assert decision.state in {SafetyState.NORMAL, SafetyState.CLIPPED}

    wrench = compute_impedance_wrench(
        parameters=decision.applied_parameters,
        target_position_m=[0.01, 0.00],
        endpoint_position_m=[0.00, 0.00],
        target_velocity_mps=[0.00, 0.05],
        endpoint_velocity_mps=[0.00, 0.02],
        include_inertia=False,
        axis_force_limit_n=[15.0, 15.0],
    )
    reward = compute_aan_reward(
        error_m=raw_observation["e_current_m"],
        robot_command_force_n=wrench.applied_n,
        action=decision.action.applied,
        previous_action=[0.0, 0.0],
    )
    assert np.isfinite(reward.total)
    assert reward.total <= 0.0
