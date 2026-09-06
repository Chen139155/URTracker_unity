from dataclasses import asdict
import json
from pathlib import Path

from v10_env.config import V10EnvConfig


def test_yaml_observation_scales_are_used_by_environment_contract(tmp_path) -> None:
    config = V10EnvConfig.from_yaml(
        Path(__file__).resolve().parents[1] / "configs" / "v10_default.yaml"
    )
    assert config.observation_scales.e_m_m == 0.05
    assert config.observation_scales.e_c_m == 0.05
    assert config.observation_scales.force_n == 30.0
    assert config.observation_scales.task_support_n == 10.850979408344735
    assert (
        config.observation_profile
        == "global_target_task_local_interaction_robot_force_gaze_applied_k"
    )
    assert config.mechanical_window_seconds == 1.0
    assert config.patient_response_window_seconds == 4.0
    assert config.patient.proportional_gain_n_m_per_rad == (24.0, 18.0)
    assert config.patient.passive_joint_stiffness_n_m_per_rad == (2.70, 1.80)
    assert config.reward_action_smoothness_weight == 0.1
    assert config.reward_tracking_within_tolerance_weight == 0.70

    exported = tmp_path / "config.json"
    exported.write_text(json.dumps(asdict(config)), encoding="utf-8")
    restored = V10EnvConfig.from_json(exported)
    assert restored == config


def test_legacy_export_keeps_legacy_scales_and_reward_semantics(tmp_path) -> None:
    legacy = asdict(V10EnvConfig())
    legacy.pop("observation_scales")
    legacy.pop("reward_tracking_within_tolerance_weight")
    legacy.pop("reward_tracking_excess_weight")
    legacy["reward_assistance_matching_weight"] = 1.0
    legacy["reward_robot_penalty_need_exponent"] = 2.0
    exported = tmp_path / "legacy.json"
    exported.write_text(json.dumps(legacy), encoding="utf-8")

    restored = V10EnvConfig.from_json(exported)
    assert restored.observation_scales.e_m_m == 0.35
    assert restored.observation_scales.force_n == 30.0
    assert restored.reward_tracking_within_tolerance_weight == 0.0
    assert restored.reward_tracking_excess_weight == 2.0
    assert not hasattr(restored, "reward_assistance_matching_weight")
    assert not hasattr(restored, "reward_robot_penalty_need_exponent")


def test_legacy_patient_fatigue_fields_are_ignored(tmp_path) -> None:
    legacy = asdict(V10EnvConfig())
    legacy["patient"]["fatigue_rate_per_joule"] = 0.001
    legacy["patient"]["minimum_fatigue_factor"] = 0.5
    exported = tmp_path / "legacy_patient.json"
    exported.write_text(json.dumps(legacy), encoding="utf-8")

    restored = V10EnvConfig.from_json(exported)
    assert restored == V10EnvConfig()
