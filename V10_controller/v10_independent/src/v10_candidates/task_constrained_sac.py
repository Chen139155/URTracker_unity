"""Recurrent SAC with task qualification separated from assistance cost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .recurrent_sac import (
    RecurrentGaussianActor,
    RecurrentTwinCritic,
    frozen_target_copy,
    trainable_parameter_count,
)
from .stage1_sac import Stage1SACLearner
from .task_standard_replay import TaskStandardSequenceBatch


@dataclass(frozen=True)
class TaskConstrainedSACUpdateResult:
    reward_critic_loss: float
    tracking_critic_loss: float
    actor_loss: float
    alpha_loss: float
    alpha: float
    lagrange_multiplier: float
    predicted_tracking_violation_fraction: float
    constraint_multiplier_updated: bool
    all_finite: bool


@dataclass(frozen=True)
class TaskConstraintMultiplierUpdateResult:
    session_id: str
    session_mean_tracking_error_m: float
    session_tracking_violation_fraction: float
    constraint_violation: float
    lagrange_loss: float
    lagrange_multiplier_before: float
    lagrange_multiplier_after: float
    all_finite: bool


class TaskConstrainedSACLearner(Stage1SACLearner):
    """Optimize assistance while enforcing mean tracking error <= tolerance."""

    def __init__(self, observation_dim: int, action_dim: int, **kwargs: Any) -> None:
        super().__init__("recurrent", observation_dim, action_dim, **kwargs)
        learning_rate = float(kwargs.get("learning_rate", 3e-4))
        self.tracking_critics = RecurrentTwinCritic(
            observation_dim,
            action_dim,
            head_activation=self.critic_head_activation,
        )
        self.target_tracking_critics = frozen_target_copy(self.tracking_critics)
        self.tracking_critic_optimizer = torch.optim.Adam(
            self.tracking_critics.parameters(), lr=learning_rate
        )
        self.log_lagrange = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lagrange_optimizer = torch.optim.Adam(
            (self.log_lagrange,), lr=learning_rate
        )
        self.tracking_violation_fraction_budget = 0.5
        self.trajectory_tolerance_m = 0.020
        self.constraint_multiplier_update_count = 0
        self._multiplier_updated_session_ids: set[str] = set()

    @property
    def lagrange_multiplier(self) -> torch.Tensor:
        return self.log_lagrange.exp()

    @staticmethod
    def assistance_rewards(reward_components: torch.Tensor) -> torch.Tensor:
        if reward_components.shape[-1] != 3:
            raise ValueError("reward components must contain tracking, force, smoothness")
        return reward_components[..., 1] + reward_components[..., 2]

    @staticmethod
    def _positive_tracking_value(raw_value: torch.Tensor) -> torch.Tensor:
        return F.softplus(raw_value)

    @staticmethod
    def tracking_value_target(
        tracking_costs: torch.Tensor,
        bootstrap: torch.Tensor,
        next_tracking_first: torch.Tensor,
        next_tracking_second: torch.Tensor,
        macro_gamma: float,
    ) -> torch.Tensor:
        """Return a discounted-average tolerance-violation target."""

        return (
            (1.0 - macro_gamma) * tracking_costs
            + macro_gamma
            * bootstrap
            * torch.maximum(next_tracking_first, next_tracking_second)
        )

    def update_constraint_multiplier(
        self,
        *,
        session_id: str,
        complete_session_tracking_errors_m: np.ndarray,
        session_ended: bool,
    ) -> TaskConstraintMultiplierUpdateResult:
        """Update the constraint multiplier once from one completed session."""

        session_id = str(session_id).strip()
        errors = np.asarray(complete_session_tracking_errors_m, dtype=np.float64)
        if not session_id:
            raise ValueError("session_id must be non-empty")
        if not session_ended:
            raise ValueError("constraint multiplier requires a completed session")
        if session_id in self._multiplier_updated_session_ids:
            raise ValueError("constraint multiplier already updated for this session")
        if (
            errors.ndim != 1
            or len(errors) == 0
            or not np.all(np.isfinite(errors))
            or np.any(errors < 0.0)
        ):
            raise ValueError("complete-session tracking errors must be finite")

        mean_error = float(np.mean(errors))
        violation_fraction = float(np.mean(errors > self.trajectory_tolerance_m))
        violation = (
            violation_fraction - self.tracking_violation_fraction_budget
        )
        before = float(self.lagrange_multiplier.detach())
        violation_tensor = torch.tensor(violation, dtype=torch.float32)
        lagrange_loss = -self.log_lagrange * violation_tensor
        self.lagrange_optimizer.zero_grad(set_to_none=True)
        lagrange_loss.backward()
        self.lagrange_optimizer.step()
        with torch.no_grad():
            self.log_lagrange.clamp_(-20.0, 20.0)
        after = float(self.lagrange_multiplier.detach())
        self.constraint_multiplier_update_count += 1
        self._multiplier_updated_session_ids.add(session_id)
        return TaskConstraintMultiplierUpdateResult(
            session_id=session_id,
            session_mean_tracking_error_m=mean_error,
            session_tracking_violation_fraction=violation_fraction,
            constraint_violation=violation,
            lagrange_loss=float(lagrange_loss.detach()),
            lagrange_multiplier_before=before,
            lagrange_multiplier_after=after,
            all_finite=bool(
                np.all(
                    np.isfinite(
                        (mean_error, violation_fraction, violation, before, after)
                    )
                )
            ),
        )

    def parameter_summary(self) -> dict[str, int]:
        summary = super().parameter_summary()
        summary.update(
            {
                "tracking_twin_critics": trainable_parameter_count(
                    self.tracking_critics
                ),
                "target_tracking_critics": trainable_parameter_count(
                    self.target_tracking_critics
                ),
                "lagrange": int(self.log_lagrange.numel()),
            }
        )
        return summary

    def update(
        self, batch: TaskStandardSequenceBatch
    ) -> TaskConstrainedSACUpdateResult:
        tensors = batch.tensors()
        burn_in = int(np.flatnonzero(batch.loss_mask[0])[0])
        if not np.all(batch.loss_mask[:, burn_in:]):
            raise ValueError("constrained batch must have one contiguous unroll mask")

        actor = self.actor
        reward_critics = self.critics
        target_reward_critics = self.target_critics
        tracking_critics = self.tracking_critics
        target_tracking_critics = self.target_tracking_critics
        assert isinstance(actor, RecurrentGaussianActor)
        assert isinstance(reward_critics, RecurrentTwinCritic)
        assert isinstance(target_reward_critics, RecurrentTwinCritic)

        observations = tensors["observations"]
        previous_actions = tensors["previous_actions"]
        replay_actions = tensors["commanded_actions"][:, burn_in:]
        assistance_rewards = self.assistance_rewards(
            tensors["reward_components"][:, burn_in:]
        ).unsqueeze(-1)
        tracking_costs = tensors["tracking_violation_fractions"][
            :, burn_in:
        ].unsqueeze(-1)
        bootstrap = tensors["bootstrap_mask"][:, burn_in:].unsqueeze(-1)

        actor_encoded = self._burn_in_encoded(
            actor, observations, previous_actions, burn_in
        )
        with torch.no_grad():
            next_actions, next_log_probability = actor.sample_from_encoded(
                actor_encoded[:, 1:]
            )
            target_reward_first_encoded = self._burn_in_encoded(
                target_reward_critics.first, observations, previous_actions, burn_in
            )
            target_reward_second_encoded = self._burn_in_encoded(
                target_reward_critics.second, observations, previous_actions, burn_in
            )
            target_reward_first = self._critic_to_actual(
                target_reward_critics.first.values_from_encoded(
                    target_reward_first_encoded[:, 1:], next_actions
                )
            )
            target_reward_second = self._critic_to_actual(
                target_reward_critics.second.values_from_encoded(
                    target_reward_second_encoded[:, 1:], next_actions
                )
            )
            reward_target_actual = assistance_rewards + self.macro_gamma * bootstrap * (
                torch.minimum(target_reward_first, target_reward_second)
                - self.alpha.detach() * next_log_probability
            )
            reward_target = self._actual_to_critic(reward_target_actual)

            target_tracking_first_encoded = self._burn_in_encoded(
                target_tracking_critics.first,
                observations,
                previous_actions,
                burn_in,
            )
            target_tracking_second_encoded = self._burn_in_encoded(
                target_tracking_critics.second,
                observations,
                previous_actions,
                burn_in,
            )
            target_tracking_first = self._positive_tracking_value(
                target_tracking_critics.first.values_from_encoded(
                    target_tracking_first_encoded[:, 1:], next_actions
                )
            )
            target_tracking_second = self._positive_tracking_value(
                target_tracking_critics.second.values_from_encoded(
                    target_tracking_second_encoded[:, 1:], next_actions
                )
            )
            tracking_target = self.tracking_value_target(
                tracking_costs,
                bootstrap,
                target_tracking_first,
                target_tracking_second,
                self.macro_gamma,
            )

        reward_first_encoded = self._burn_in_encoded(
            reward_critics.first, observations, previous_actions, burn_in
        )
        reward_second_encoded = self._burn_in_encoded(
            reward_critics.second, observations, previous_actions, burn_in
        )
        reward_first = reward_critics.first.values_from_encoded(
            reward_first_encoded[:, :-1], replay_actions
        )
        reward_second = reward_critics.second.values_from_encoded(
            reward_second_encoded[:, :-1], replay_actions
        )
        reward_critic_loss = 0.5 * (
            torch.mean((reward_first - reward_target).square())
            + torch.mean((reward_second - reward_target).square())
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        reward_critic_loss.backward()
        self.critic_optimizer.step()

        tracking_first_encoded = self._burn_in_encoded(
            tracking_critics.first, observations, previous_actions, burn_in
        )
        tracking_second_encoded = self._burn_in_encoded(
            tracking_critics.second, observations, previous_actions, burn_in
        )
        tracking_first = self._positive_tracking_value(
            tracking_critics.first.values_from_encoded(
                tracking_first_encoded[:, :-1], replay_actions
            )
        )
        tracking_second = self._positive_tracking_value(
            tracking_critics.second.values_from_encoded(
                tracking_second_encoded[:, :-1], replay_actions
            )
        )
        tracking_critic_loss = 0.5 * (
            torch.mean((tracking_first - tracking_target).square())
            + torch.mean((tracking_second - tracking_target).square())
        )
        self.tracking_critic_optimizer.zero_grad(set_to_none=True)
        tracking_critic_loss.backward()
        self.tracking_critic_optimizer.step()

        self._set_requires_grad(reward_critics, False)
        self._set_requires_grad(tracking_critics, False)
        policy_actions, log_probability = actor.sample_from_encoded(
            actor_encoded[:, :-1]
        )
        policy_reward_first = self._critic_to_actual(
            reward_critics.first.values_from_encoded(
                reward_first_encoded[:, :-1].detach(), policy_actions
            )
        )
        policy_reward_second = self._critic_to_actual(
            reward_critics.second.values_from_encoded(
                reward_second_encoded[:, :-1].detach(), policy_actions
            )
        )
        policy_tracking_first = self._positive_tracking_value(
            tracking_critics.first.values_from_encoded(
                tracking_first_encoded[:, :-1].detach(), policy_actions
            )
        )
        policy_tracking_second = self._positive_tracking_value(
            tracking_critics.second.values_from_encoded(
                tracking_second_encoded[:, :-1].detach(), policy_actions
            )
        )
        policy_tracking = torch.maximum(
            policy_tracking_first, policy_tracking_second
        )
        actor_loss = torch.mean(
            self.alpha.detach() * log_probability
            - torch.minimum(policy_reward_first, policy_reward_second)
            + self.lagrange_multiplier.detach() * policy_tracking
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self._set_requires_grad(reward_critics, True)
        self._set_requires_grad(tracking_critics, True)

        predicted_tracking_cost = policy_tracking.detach().mean()

        alpha_loss = -torch.mean(
            self.log_alpha * (log_probability.detach() + self.target_entropy)
        )
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for source, target in zip(
                reward_critics.parameters(),
                target_reward_critics.parameters(),
                strict=True,
            ):
                target.mul_(1.0 - self.tau).add_(source, alpha=self.tau)
            for source, target in zip(
                tracking_critics.parameters(),
                target_tracking_critics.parameters(),
                strict=True,
            ):
                target.mul_(1.0 - self.tau).add_(source, alpha=self.tau)

        self.update_count += 1
        values = (
            reward_critic_loss,
            tracking_critic_loss,
            actor_loss,
            alpha_loss,
            self.alpha,
            self.lagrange_multiplier,
            predicted_tracking_cost,
        )
        modules = (
            actor,
            reward_critics,
            target_reward_critics,
            tracking_critics,
            target_tracking_critics,
        )
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for module in modules
            for parameter in module.parameters()
        )
        return TaskConstrainedSACUpdateResult(
            reward_critic_loss=float(reward_critic_loss.detach()),
            tracking_critic_loss=float(tracking_critic_loss.detach()),
            actor_loss=float(actor_loss.detach()),
            alpha_loss=float(alpha_loss.detach()),
            alpha=float(self.alpha.detach()),
            lagrange_multiplier=float(self.lagrange_multiplier.detach()),
            predicted_tracking_violation_fraction=float(predicted_tracking_cost),
            constraint_multiplier_updated=False,
            all_finite=bool(all_finite),
        )

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state.update(
            {
                "tracking_critics": self.tracking_critics.state_dict(),
                "target_tracking_critics": self.target_tracking_critics.state_dict(),
                "log_lagrange": self.log_lagrange.detach().clone(),
                "tracking_violation_fraction_budget": (
                    self.tracking_violation_fraction_budget
                ),
                "trajectory_tolerance_m": self.trajectory_tolerance_m,
                "constraint_multiplier_update_count": (
                    self.constraint_multiplier_update_count
                ),
                "multiplier_updated_session_ids": sorted(
                    self._multiplier_updated_session_ids
                ),
                "objective": "task_qualified_then_minimum_assistance",
            }
        )
        return state
