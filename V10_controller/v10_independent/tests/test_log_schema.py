from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_safety.log_schema import StepLogRecord, decision_fields
from v10_safety.safety_layer import SafetyLayer


def test_log_schema_keeps_policy_and_applied_parameters_separate() -> None:
    base = ImpedanceParameters(k=[600.0, 600.0], d=[225.0, 225.0], m=[100.0, 100.0])
    layer = SafetyLayer(action_contract=ActionContract("kd_v1"), base_parameters=base)
    decision = layer.step(
        timestamp_seconds=0.0,
        dt_seconds=0.02,
        measured_force_xy_n=[31.0, 0.0],
        raw_policy_action=[0.0, 0.0],
    )
    fields = decision_fields(decision)
    assert fields["policy_k"] != fields["applied_k"]
    assert fields["policy_command_suppressed"]


def test_step_log_record_is_serializable() -> None:
    record = StepLogRecord(
        run_id="e0",
        timestamp_seconds=1.0,
        dt_seconds=0.02,
        deadline_lateness_seconds=0.0,
        missed_periods=0,
        raw_observation={"e_m_m": 0.01},
        normalized_observation=[0.1] * 9,
        raw_policy_action=[0.0, 0.0],
        processed_policy_action=[0.0, 0.0],
        policy_k=[600.0, 600.0],
        policy_d=[225.0, 225.0],
        policy_m=[100.0, 100.0],
        applied_k=[600.0, 600.0],
        applied_d=[225.0, 225.0],
        applied_m=[100.0, 100.0],
        force_motion_n=0.0,
        force_correction_n=0.0,
        force_magnitude_n=0.0,
        position_force_n=[1.0, 0.0],
        damping_force_n=[0.0, 0.0],
        inertia_force_n=[0.0, 0.0],
        pre_limit_command_force_n=[1.0, 0.0],
        applied_command_force_n=[1.0, 0.0],
        safety_state="normal",
        safety_trigger_reason="",
        policy_command_suppressed=False,
        model_hash="model",
        config_hash="config",
        observation_contract_version="0.3-candidate",
        action_contract_version="0.3-candidate",
    )
    payload = record.to_flat_dict()
    assert payload["run_id"] == "e0"
    assert payload["normalized_observation"] == [0.1] * 9
