from __future__ import annotations

import numpy as np
import torch

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_candidates.continuous_task_first import (
    ContinuousTaskFirstNetworks,
    MeasuredTaskModeSupervisor,
    TaskMode,
    build_continuous_action_block_record,
    continuous_update_responsibility,
    select_continuous_task_first_target,
)
from v10_safety.safety_layer import SafetyConfig, SafetyLayer


def test_measured_mode_requires_two_qualified_blocks_and_exits_immediately() -> None:
    supervisor = MeasuredTaskModeSupervisor()

    first = supervisor.observe_completed_block(0.019)
    assert first.current_mode is TaskMode.CONFIRM
    assert first.next_block_holds_current_stiffness

    failed_confirmation = supervisor.observe_completed_block(0.021)
    assert failed_confirmation.current_mode is TaskMode.RECOVERY

    supervisor.observe_completed_block(0.018)
    entered = supervisor.observe_completed_block(0.020)
    assert entered.current_mode is TaskMode.THERAPY
    assert not entered.next_block_holds_current_stiffness

    stayed = supervisor.observe_completed_block(0.010)
    assert stayed.current_mode is TaskMode.THERAPY
    exited = supervisor.observe_completed_block(0.020001)
    assert exited.current_mode is TaskMode.RECOVERY


def test_selector_preserves_recovery_confirmation_and_therapy_priority() -> None:
    common = {
        "actor_target_residual": -0.6,
        "recovery_target_residual": 1.0,
        "current_applied_residual": -0.2,
        "actor_tracking_first": -0.1,
        "actor_tracking_second": -0.2,
    }
    recovery = select_continuous_task_first_target(mode=TaskMode.RECOVERY, **common)
    assert recovery.selected_target_residual == 1.0
    assert recovery.selection_branch == "measured_recovery"

    confirm = select_continuous_task_first_target(mode=TaskMode.CONFIRM, **common)
    assert confirm.selected_target_residual == -0.2
    assert confirm.selection_branch == "measured_confirmation_hold"

    therapy = select_continuous_task_first_target(mode=TaskMode.THERAPY, **common)
    assert therapy.selected_target_residual == -0.6
    assert therapy.selection_branch == "qualified_continuous_actor"

    overridden = select_continuous_task_first_target(
        mode=TaskMode.THERAPY,
        **{**common, "actor_tracking_second": 0.01},
    )
    assert overridden.selected_target_residual == 1.0
    assert overridden.tracking_override_applied
    assert overridden.mode is TaskMode.THERAPY


def test_actor_and_temperature_are_therapy_feasible_only() -> None:
    for mode in (TaskMode.RECOVERY, TaskMode.CONFIRM):
        responsibility = continuous_update_responsibility(
            mode=mode, actor_proposal_feasible=True
        )
        assert responsibility.update_tracking_critics
        assert responsibility.update_therapeutic_critics
        assert not responsibility.update_actor
        assert not responsibility.update_temperature

    infeasible = continuous_update_responsibility(
        mode=TaskMode.THERAPY, actor_proposal_feasible=False
    )
    assert not infeasible.update_actor
    assert not infeasible.update_temperature

    feasible = continuous_update_responsibility(
        mode=TaskMode.THERAPY, actor_proposal_feasible=True
    )
    assert feasible.update_actor
    assert feasible.update_temperature


def test_continuous_networks_emit_interior_action_and_separate_critics() -> None:
    networks = ContinuousTaskFirstNetworks(13, hidden_dim=8, head_dim=8)
    with torch.no_grad():
        for parameter in networks.actor.parameters():
            parameter.zero_()
        networks.actor.mean.bias.fill_(float(np.arctanh(0.123)))
    observations = torch.zeros(2, 8, 13)
    previous_actions = torch.zeros(2, 8, 1)

    action, _ = networks.actor.deterministic(observations, previous_actions)

    assert action.shape == (2, 8, 1)
    assert torch.allclose(action, torch.full_like(action, 0.123), atol=1e-6)
    tracking_ids = {id(value) for value in networks.tracking_critics.parameters()}
    therapeutic_ids = {id(value) for value in networks.therapeutic_critics.parameters()}
    assert tracking_ids.isdisjoint(therapeutic_ids)


def test_block_record_keeps_raw_target_and_rate_limited_physical_ramp() -> None:
    contract = ActionContract("k_coupled_d_fixed_m_dk_m080_p120")
    base = ImpedanceParameters(
        k=np.array([30.0, 30.0]),
        d=np.array([4.488365792853191, 4.488365792853191]),
        m=np.array([0.16787856242045548, 0.16787856242045548]),
    )
    layer = SafetyLayer(
        action_contract=contract,
        base_parameters=base,
        config=SafetyConfig(force_threshold_n=1.0e6),
    )
    time = 0.0
    # Establish the lower endpoint before starting the recorded target block.
    for _ in range(8):
        layer.step(
            timestamp_seconds=time,
            dt_seconds=0.02,
            measured_force_xy_n=[0.0, 0.0],
            raw_policy_action=[-0.8],
        )
        time += 0.02

    decisions = []
    for _ in range(25):
        decisions.append(
            layer.step(
                timestamp_seconds=time,
                dt_seconds=0.02,
                measured_force_xy_n=[0.0, 0.0],
                raw_policy_action=[1.2],
            )
        )
        time += 0.02
    record = build_continuous_action_block_record(
        action_contract=contract,
        requested_normalized_target=1.0,
        decisions=decisions,
        dt_seconds=0.02,
    )

    assert record.requested_residual_target == 1.2
    assert record.physical_sample_count == 25
    assert np.isclose(record.applied_residual_trace[0], -0.7)
    assert np.isclose(record.applied_residual_trace[19], 1.2)
    assert np.isclose(record.applied_k_trace_n_per_m[0], 9.0)
    assert np.isclose(record.applied_k_trace_n_per_m[19], 66.0)
    assert all(record.rate_limited_trace[:19])
    assert np.allclose(record.replay_commanded_action, [1.0])
