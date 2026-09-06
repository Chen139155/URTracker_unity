from types import MethodType
from unittest import mock

import numpy as np
import torch

from v10_candidates.discrete_recurrent_sac import OrderedHistory
from v10_candidates.task_first_discrete_sac import (
    TaskFirstDiscreteSAC,
    TaskFirstHistoryTransitionReplay,
    compute_therapeutic_reward,
)


def _replay() -> TaskFirstHistoryTransitionReplay:
    replay = TaskFirstHistoryTransitionReplay(3, 8, 4, capacity=64, seed=4)
    for index in range(32):
        history = OrderedHistory(3, 8, 4)
        history.append(
            np.asarray([index / 32.0, 0.2, -0.1], dtype=np.float32), None
        )
        state = history.snapshot()
        action = index % 8
        history.append(
            np.asarray([(index + 1) / 32.0, 0.1, 0.0], dtype=np.float32),
            action,
        )
        replay.add(
            observations=state[0],
            previous_actions=state[1],
            valid=state[2],
            action=action,
            next_observations=history.observations,
            next_previous_actions=history.previous_actions,
            next_valid=history.valid,
            terminated=index % 8 == 7,
            tracking_violation_fraction=float(action) / 7.0,
            tracking_signed_median_margin=float(action) / 7.0 - 0.5,
            mean_robot_force_n=0.2 + action * 0.1,
            mean_patient_active_task_support_n=1.0 + action * 0.2,
            patient_task_support_impulse_n_s=0.5 + action * 0.02,
            robot_task_support_impulse_n_s=0.3 + action * 0.03,
            therapeutic_reward=0.1 - action * 0.01,
        )
    return replay


def test_task_first_replay_keeps_tracking_and_force_outcomes_separate() -> None:
    batch = _replay().sample(16)
    assert batch.tracking_violation_fractions.shape == (16,)
    assert batch.tracking_signed_median_margins.shape == (16,)
    assert batch.mean_robot_forces_n.shape == (16,)
    assert batch.mean_patient_active_task_supports_n.shape == (16,)
    assert batch.patient_task_support_impulses_n_s.shape == (16,)
    assert batch.robot_task_support_impulses_n_s.shape == (16,)
    assert batch.therapeutic_rewards.shape == (16,)
    assert np.all(batch.tracking_violation_fractions >= 0.0)
    assert np.all(batch.mean_robot_forces_n >= 0.0)
    assert np.all(batch.mean_patient_active_task_supports_n >= 0.0)
    assert np.all(batch.patient_task_support_impulses_n_s >= 0.0)
    assert np.all(batch.robot_task_support_impulses_n_s >= 0.0)


def test_therapeutic_reward_has_the_approved_physical_directions() -> None:
    baseline = compute_therapeutic_reward(
        patient_task_support_impulse_n_s=1.0,
        robot_task_support_impulse_n_s=0.4,
        executed_delta_k=0.2,
        previous_executed_delta_k=0.0,
    )
    more_patient = compute_therapeutic_reward(
        patient_task_support_impulse_n_s=1.2,
        robot_task_support_impulse_n_s=0.4,
        executed_delta_k=0.2,
        previous_executed_delta_k=0.0,
    )
    more_robot = compute_therapeutic_reward(
        patient_task_support_impulse_n_s=1.0,
        robot_task_support_impulse_n_s=0.6,
        executed_delta_k=0.2,
        previous_executed_delta_k=0.0,
    )
    larger_jump = compute_therapeutic_reward(
        patient_task_support_impulse_n_s=1.0,
        robot_task_support_impulse_n_s=0.4,
        executed_delta_k=0.6,
        previous_executed_delta_k=0.0,
    )
    assert more_patient > baseline > more_robot
    assert larger_jump < baseline


def test_feasibility_mask_uses_existing_task_thresholds() -> None:
    tracking = torch.tensor([[-0.01, 0.0, 0.01, -0.20]])
    mask = TaskFirstDiscreteSAC.feasible_mask(tracking)
    torch.testing.assert_close(
        mask,
        torch.tensor([[True, True, False, True]]),
    )


def test_tracking_target_is_the_current_decision_block_only() -> None:
    data = {
        "tracking_signed_median_margins": torch.tensor([-0.25, 0.75]),
    }
    target = TaskFirstDiscreteSAC._tracking_target(data)
    torch.testing.assert_close(target, data["tracking_signed_median_margins"])


def test_signed_margin_preserves_recovery_order_outside_tolerance() -> None:
    improving_errors = np.linspace(0.035, 0.025, 25)
    worsening_errors = np.linspace(0.035, 0.040, 25)
    assert np.mean(improving_errors > 0.020) == 1.0
    assert np.mean(worsening_errors > 0.020) == 1.0
    improving_margin = np.median(improving_errors) / 0.020 - 1.0
    worsening_margin = np.median(worsening_errors) / 0.020 - 1.0
    assert improving_margin < worsening_margin


def test_tracking_values_keep_signed_margin_and_use_conservative_twin() -> None:
    first = torch.tensor([[-0.2, 0.3]])
    second = torch.tensor([[-0.1, 0.2]])
    torch.testing.assert_close(
        TaskFirstDiscreteSAC._tracking_values((first, second)),
        torch.tensor([[-0.1, 0.3]]),
    )


def test_joint_update_changes_actor_and_both_value_groups() -> None:
    torch.set_num_threads(1)
    learner = TaskFirstDiscreteSAC(3, 8, seed=9)
    replay = _replay()
    original_policy_values = learner._policy_values

    def all_feasible_values(self, observations, previous_actions, valid, *, targets):
        tracking, secondary = original_policy_values(
            observations, previous_actions, valid, targets=targets
        )
        return -torch.abs(tracking) - 0.1, secondary

    learner._policy_values = MethodType(all_feasible_values, learner)
    modules = (
        learner.actor,
        learner.tracking_critics,
        learner.force_critics,
    )
    before = [
        [parameter.detach().clone() for parameter in module.parameters()]
        for module in modules
    ]
    result = learner.update(replay.sample(16))
    assert result.all_finite
    assert learner.update_count == 1
    for old_parameters, module in zip(before, modules, strict=True):
        assert any(
            not torch.equal(old, new)
            for old, new in zip(old_parameters, module.parameters(), strict=True)
        )
    assert (
        learner.state_dict()["objective"]
        == "tracking_feasibility_then_minimum_robot_force"
    )


def test_patient_support_mode_reverses_only_the_secondary_preference() -> None:
    learner = TaskFirstDiscreteSAC(
        3,
        8,
        seed=10,
        secondary_objective="maximum_patient_active_task_support",
    )
    values = torch.tensor([[0.3, 1.2, 0.7]])
    torch.testing.assert_close(learner._secondary_actor_cost(values), -values)
    fallback = learner._fallback_indices(
        torch.tensor([[0.8, 0.8, 0.9]]),
        values,
        maximize_secondary=True,
    )
    torch.testing.assert_close(fallback, torch.tensor([1]))
    assert (
        learner.state_dict()["objective"]
        == "tracking_feasibility_then_maximum_patient_active_task_support"
    )


def test_therapeutic_return_mode_uses_signed_conservative_twins() -> None:
    learner = TaskFirstDiscreteSAC(
        3,
        8,
        seed=12,
        gamma=0.95,
        secondary_objective="maximum_therapeutic_return",
    )
    first = torch.tensor([[-0.2, 0.4, 0.1]])
    second = torch.tensor([[-0.3, 0.2, 0.5]])
    torch.testing.assert_close(
        learner._conservative_return_values((first, second)),
        torch.tensor([[-0.3, 0.2, 0.1]]),
    )
    values = torch.tensor([[-0.3, 0.2, 0.1]])
    torch.testing.assert_close(learner._secondary_actor_cost(values), -values)
    assert (
        learner.state_dict()["objective"]
        == "tracking_feasibility_then_maximum_therapeutic_return"
    )
    assert learner.state_dict()["decision_discount_gamma"] == 0.95


def test_unknown_secondary_objective_is_rejected() -> None:
    try:
        TaskFirstDiscreteSAC(3, 8, seed=11, secondary_objective="unknown")
    except ValueError as error:
        assert "unsupported secondary objective" in str(error)
    else:
        raise AssertionError("unknown secondary objective was accepted")


def test_qualified_mean_excludes_recovery_rows_from_actor_gradient() -> None:
    values = torch.tensor([2.0, 100.0, 4.0], requires_grad=True)
    has_feasible = torch.tensor([True, False, True])
    loss = TaskFirstDiscreteSAC._qualified_mean(values, has_feasible)
    assert loss is not None
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(3.0))
    torch.testing.assert_close(values.grad, torch.tensor([0.5, 0.0, 0.5]))


def test_recovery_only_batch_skips_actor_and_alpha_optimizer_steps() -> None:
    learner = TaskFirstDiscreteSAC(
        3,
        8,
        seed=13,
        gamma=0.95,
        secondary_objective="maximum_therapeutic_return",
    )

    def no_feasible_values(self, observations, previous_actions, valid, *, targets):
        batch_size = observations.shape[0]
        tracking = torch.ones(
            (batch_size, self.action_count), dtype=torch.float32
        )
        therapeutic = torch.zeros_like(tracking)
        return tracking, therapeutic

    learner._policy_values = MethodType(no_feasible_values, learner)
    actor_before = [parameter.detach().clone() for parameter in learner.actor.parameters()]
    alpha_before = learner.log_alpha.detach().clone()
    with (
        mock.patch.object(
            learner.actor_optimizer,
            "step",
            wraps=learner.actor_optimizer.step,
        ) as actor_step,
        mock.patch.object(
            learner.alpha_optimizer,
            "step",
            wraps=learner.alpha_optimizer.step,
        ) as alpha_step,
    ):
        result = learner.update(_replay().sample(16))

    actor_step.assert_not_called()
    alpha_step.assert_not_called()
    assert not result.actor_update_applied
    assert not result.alpha_update_applied
    assert result.qualified_actor_fraction == 0.0
    assert result.all_finite
    for before, after in zip(
        actor_before, learner.actor.parameters(), strict=True
    ):
        torch.testing.assert_close(before, after)
    torch.testing.assert_close(alpha_before, learner.log_alpha.detach())


def test_recovery_action_is_independent_of_actor_logits() -> None:
    learner = TaskFirstDiscreteSAC(
        3,
        8,
        seed=14,
        gamma=0.95,
        secondary_objective="maximum_therapeutic_return",
    )
    tracking = torch.tensor(
        [[0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.1, 0.2]],
        dtype=torch.float32,
    )

    def no_feasible_values(self, observations, previous_actions, valid, *, targets):
        return tracking, torch.zeros_like(tracking)

    learner._policy_values = MethodType(no_feasible_values, learner)
    history = OrderedHistory(3, 8, 4)
    history.append(np.zeros(3, dtype=np.float32), None)
    actor_logits = torch.tensor(
        [[100.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, 0.0]]
    )
    with mock.patch.object(learner.actor, "forward", return_value=actor_logits):
        deterministic = learner.act(*history.snapshot(), deterministic=True)
        stochastic = learner.act(*history.snapshot(), deterministic=False)
    assert deterministic == 6
    assert stochastic == 6


def test_qualified_action_mask_blocks_infeasible_high_logit_action() -> None:
    learner = TaskFirstDiscreteSAC(
        3,
        8,
        seed=15,
        gamma=0.95,
        secondary_objective="maximum_therapeutic_return",
    )
    tracking = torch.tensor(
        [[-0.2, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.1]],
        dtype=torch.float32,
    )

    def partly_feasible_values(self, observations, previous_actions, valid, *, targets):
        return tracking, torch.zeros_like(tracking)

    learner._policy_values = MethodType(partly_feasible_values, learner)
    history = OrderedHistory(3, 8, 4)
    history.append(np.zeros(3, dtype=np.float32), None)
    actor_logits = torch.tensor(
        [[0.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0, -1.0]]
    )
    with mock.patch.object(learner.actor, "forward", return_value=actor_logits):
        selected = learner.act(*history.snapshot(), deterministic=True)
    assert selected == 0
