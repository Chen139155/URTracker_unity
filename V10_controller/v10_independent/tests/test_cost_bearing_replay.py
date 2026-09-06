from __future__ import annotations

import numpy as np

from v10_candidates.action_conditioned_patient import (
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)
from v10_candidates.cost_bearing_replay import (
    CostBearingEpisodeSequenceReplay,
    TrackingCostActionRepeatWrapper,
)
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv


def _episode() -> dict[str, np.ndarray]:
    observations = np.arange(51 * 3, dtype=np.float32).reshape(51, 3) / 100.0
    actions = np.linspace(-0.5, 0.5, 50, dtype=np.float32).reshape(50, 1)
    components = -np.ones((50, 3), dtype=np.float64)
    terminated = np.zeros(50, dtype=bool)
    truncated = np.zeros(50, dtype=bool)
    truncated[-1] = True
    return {
        "observations": observations,
        "commanded_actions": actions,
        "executed_actions": actions.copy(),
        "rewards": components.sum(axis=1),
        "reward_components": components,
        "terminated": terminated,
        "truncated": truncated,
        "tracking_costs": np.arange(50, dtype=np.float64) / 1000.0,
    }


def test_cost_bearing_replay_preserves_contiguous_cost_alignment() -> None:
    replay = CostBearingEpisodeSequenceReplay(3, 1, seed=9)
    episode = _episode()
    replay.add_episode(session_id="one", scenario_group_id="group", **episode)
    batch = replay.sample(6)
    for row, indices in enumerate(batch.decision_indices):
        np.testing.assert_array_equal(
            batch.tracking_costs[row], episode["tracking_costs"][indices]
        )
    tensors = batch.tensors()
    assert tensors["tracking_costs"].shape == (6, 12)


def test_cost_bearing_replay_rejects_negative_cost() -> None:
    replay = CostBearingEpisodeSequenceReplay(3, 1, seed=9)
    episode = _episode()
    episode["tracking_costs"][2] = -0.1
    with np.testing.assert_raises(ValueError):
        replay.add_episode(session_id="one", scenario_group_id="group", **episode)


def test_action_repeat_preserves_paper_aan_physical_traces() -> None:
    config = V10EnvConfig(episode_seconds=0.1)
    env = TrackingCostActionRepeatWrapper(
        V10AssistEnv(config, seed=17),
        repeat_steps=5,
        micro_discount_gamma=1.0,
    )
    try:
        env.reset(seed=17, options={"ability": 0.4})
        _, _, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
    finally:
        env.close()
    assert truncated and not terminated
    scalar_fields = (
        "macro_tracking_errors_m",
        "macro_robot_forces_n",
        "macro_task_direction_speeds_mps",
        "macro_patient_active_task_forces_signed_n",
        "macro_robot_task_forces_signed_n",
        "macro_patient_active_task_supports_n",
        "macro_robot_task_supports_n",
        "macro_patient_active_support_shares",
        "macro_patient_active_task_powers_w",
        "macro_robot_task_powers_w",
        "macro_patient_recruitment_fractions",
        "macro_patient_relative_task_demands",
        "macro_patient_capacity_limited",
        "macro_patient_active_torque_limited",
        "macro_gaze_relative_errors",
        "macro_gaze_attention_states",
        "macro_task_support_bases",
    )
    vector_fields = (
        "macro_endpoint_positions_m",
        "macro_target_positions_m",
        "macro_endpoint_velocities_mps",
        "macro_target_velocities_mps",
        "macro_task_direction_units_xy",
        "macro_interaction_forces_n",
        "macro_robot_force_vectors_n",
        "macro_patient_active_force_vectors_n",
    )
    assert all(len(info[field]) == 5 for field in scalar_fields)
    assert all(np.asarray(info[field]).shape == (5, 2) for field in vector_fields)
    assert np.all(info["macro_patient_active_task_supports_n"] >= 0.0)
    assert np.all(info["macro_robot_task_supports_n"] >= 0.0)
    assert np.all((info["macro_patient_active_support_shares"] >= 0.0))
    assert np.all((info["macro_patient_active_support_shares"] <= 1.0))
    assert info["macro_patient_active_task_support_impulse_n_s"] == np.sum(
        info["macro_patient_active_task_supports_n"]
    ) * config.outer_dt
    assert info["macro_robot_task_support_impulse_n_s"] == np.sum(
        info["macro_robot_task_supports_n"]
    ) * config.outer_dt
    assert info["macro_patient_active_task_positive_work_j"] == np.sum(
        info["macro_patient_active_task_powers_w"]
    ) * config.outer_dt


def test_versioned_simulation_paper_trace_is_complete_and_task_aligned() -> None:
    config = V10EnvConfig(episode_seconds=0.1)
    env = TrackingCostActionRepeatWrapper(
        V10AssistEnv(config, seed=19),
        repeat_steps=5,
        micro_discount_gamma=1.0,
        record_paper_physical_trace=True,
    )
    try:
        env.reset(seed=19, options={"ability": 0.4})
        _, _, _, _, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
    finally:
        env.close()

    rows = info["macro_paper_physical_trace"]
    assert len(rows) == 5
    assert [row["sample_index_in_decision"] for row in rows] == list(range(5))
    assert all(row["decision_index"] == 0 for row in rows)
    for row in rows:
        assert isinstance(row["robot_force_rate_limited"], bool)
        normal = np.asarray(row["task_normal_unit_xy"], dtype=float)
        tangent = np.asarray(row["task_tangent_unit_xy"], dtype=float)
        np.testing.assert_allclose(np.linalg.norm(normal), 1.0, atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(tangent), 1.0, atol=1e-8)
        np.testing.assert_allclose(np.dot(normal, tangent), 0.0, atol=1e-8)
        np.testing.assert_allclose(
            row["tracking_error_xy_m"],
            np.asarray(row["target_position_xy_m"])
            - np.asarray(row["endpoint_position_xy_m"]),
        )
        np.testing.assert_allclose(
            row["robot_force_normal_n"],
            np.dot(row["robot_applied_force_xy_n"], normal),
        )
    assert "left_eye_gaze_point_xy" in info["real_only_unavailable_fields"]
    assert "patient_nominal_ability" in info["simulation_audit_only_fields"]


def test_action_repeat_preserves_candidate_response_audit_trace() -> None:
    config = V10EnvConfig(episode_seconds=0.1)
    env = TrackingCostActionRepeatWrapper(
        ActionConditionedPatientEnv(
            config,
            response_branch=PatientResponseBranch.CHALLENGE_RESPONSIVE,
            ability=0.2,
            seed=23,
        ),
        repeat_steps=5,
        micro_discount_gamma=1.0,
    )
    try:
        env.reset(seed=23)
        _, _, _, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
    finally:
        env.close()

    assert truncated
    fields = (
        "macro_candidate_response_branches",
        "macro_candidate_source_sequence_indices",
        "macro_candidate_source_start_indices",
        "macro_candidate_current_source_sequence_indices",
        "macro_candidate_response_eligible",
        "macro_candidate_response_triggered",
        "macro_candidate_response_failure_reasons",
        "macro_candidate_response_times_seconds",
        "macro_candidate_event_baseline_durations_seconds",
        "macro_candidate_event_baseline_delta_ks",
        "macro_candidate_event_baseline_robot_supports_n",
        "macro_candidate_condition_elapsed_seconds",
        "macro_candidate_recovery_source_sequence_indices",
        "macro_candidate_recovery_source_indices",
        "macro_candidate_continuity_step_changes",
        "macro_candidate_continuity_velocity_changes",
        "macro_candidate_continuity_step_limits",
        "macro_candidate_continuity_velocity_limits",
        "macro_candidate_recovery_candidate_counts",
    )
    assert all(len(info[field]) == 5 for field in fields)
    assert info["macro_candidate_response_branches"] == [
        PatientResponseBranch.CHALLENGE_RESPONSIVE.value
    ] * 5
    assert info["macro_candidate_response_triggered"][-1] == info[
        "candidate_response_triggered"
    ]
    assert info["macro_candidate_current_source_sequence_indices"][-1] == info[
        "candidate_current_source_sequence_index"
    ]
