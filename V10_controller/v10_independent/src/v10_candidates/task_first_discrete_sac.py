"""Task-first recurrent discrete SAC for the isolated learning pilot."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .discrete_recurrent_sac import (
    DiscreteHistoryActor,
    DiscreteHistoryTwinCritic,
    HistoryTransitionBatch,
    HistoryTransitionReplay,
)


THERAPEUTIC_FORCE_SCALE_N = 15.0
THERAPEUTIC_DECISION_SECONDS = 0.5
THERAPEUTIC_SMOOTHNESS_WEIGHT = 0.1


def compute_therapeutic_reward(
    *,
    patient_task_support_impulse_n_s: float,
    robot_task_support_impulse_n_s: float,
    executed_delta_k: float,
    previous_executed_delta_k: float,
    force_scale_n: float = THERAPEUTIC_FORCE_SCALE_N,
    decision_seconds: float = THERAPEUTIC_DECISION_SECONDS,
    smoothness_weight: float = THERAPEUTIC_SMOOTHNESS_WEIGHT,
) -> float:
    """Return the approved patient-contribution-minus-robot-substitution score."""

    values = np.asarray(
        (
            patient_task_support_impulse_n_s,
            robot_task_support_impulse_n_s,
            executed_delta_k,
            previous_executed_delta_k,
            force_scale_n,
            decision_seconds,
            smoothness_weight,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("therapeutic reward inputs must be finite")
    if (
        patient_task_support_impulse_n_s < 0.0
        or robot_task_support_impulse_n_s < 0.0
        or force_scale_n <= 0.0
        or decision_seconds <= 0.0
        or smoothness_weight < 0.0
    ):
        raise ValueError("therapeutic reward scales and impulses are invalid")
    return float(
        (
            patient_task_support_impulse_n_s
            - robot_task_support_impulse_n_s
        )
        / (force_scale_n * decision_seconds)
        - smoothness_weight * abs(executed_delta_k - previous_executed_delta_k)
    )


@dataclass(frozen=True)
class TaskFirstHistoryTransitionBatch(HistoryTransitionBatch):
    tracking_violation_fractions: np.ndarray
    tracking_signed_median_margins: np.ndarray
    mean_robot_forces_n: np.ndarray
    mean_patient_active_task_supports_n: np.ndarray
    patient_task_support_impulses_n_s: np.ndarray
    robot_task_support_impulses_n_s: np.ndarray
    therapeutic_rewards: np.ndarray

    def tensors(
        self, device: str | torch.device = "cpu"
    ) -> dict[str, torch.Tensor]:
        tensors = super().tensors(device)
        tensors.update(
            {
                "tracking_violation_fractions": torch.as_tensor(
                    self.tracking_violation_fractions,
                    dtype=torch.float32,
                    device=device,
                ),
                "tracking_signed_median_margins": torch.as_tensor(
                    self.tracking_signed_median_margins,
                    dtype=torch.float32,
                    device=device,
                ),
                "mean_robot_forces_n": torch.as_tensor(
                    self.mean_robot_forces_n,
                    dtype=torch.float32,
                    device=device,
                ),
                "mean_patient_active_task_supports_n": torch.as_tensor(
                    self.mean_patient_active_task_supports_n,
                    dtype=torch.float32,
                    device=device,
                ),
                "patient_task_support_impulses_n_s": torch.as_tensor(
                    self.patient_task_support_impulses_n_s,
                    dtype=torch.float32,
                    device=device,
                ),
                "robot_task_support_impulses_n_s": torch.as_tensor(
                    self.robot_task_support_impulses_n_s,
                    dtype=torch.float32,
                    device=device,
                ),
                "therapeutic_rewards": torch.as_tensor(
                    self.therapeutic_rewards,
                    dtype=torch.float32,
                    device=device,
                ),
            }
        )
        return tensors


class TaskFirstHistoryTransitionReplay(HistoryTransitionReplay):
    """One-step history replay carrying tracking and assistance outcomes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tracking_violation_fractions = np.zeros(self.capacity, dtype=np.float32)
        self.tracking_signed_median_margins = np.zeros(
            self.capacity, dtype=np.float32
        )
        self.mean_robot_forces_n = np.zeros(self.capacity, dtype=np.float32)
        self.mean_patient_active_task_supports_n = np.zeros(
            self.capacity, dtype=np.float32
        )
        self.patient_task_support_impulses_n_s = np.zeros(
            self.capacity, dtype=np.float32
        )
        self.robot_task_support_impulses_n_s = np.zeros(
            self.capacity, dtype=np.float32
        )
        self.therapeutic_rewards = np.zeros(self.capacity, dtype=np.float32)

    def add(
        self,
        *,
        tracking_violation_fraction: float,
        tracking_signed_median_margin: float,
        mean_robot_force_n: float,
        mean_patient_active_task_support_n: float = 0.0,
        patient_task_support_impulse_n_s: float = 0.0,
        robot_task_support_impulse_n_s: float = 0.0,
        therapeutic_reward: float = 0.0,
        **kwargs: Any,
    ) -> None:
        nonnegative_values = np.asarray(
            (
                tracking_violation_fraction,
                mean_robot_force_n,
                mean_patient_active_task_support_n,
                patient_task_support_impulse_n_s,
                robot_task_support_impulse_n_s,
            ),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(nonnegative_values)) or np.any(
            nonnegative_values < 0.0
        ):
            raise ValueError("task-first physical outcomes must be finite and nonnegative")
        if not np.isfinite(tracking_signed_median_margin):
            raise ValueError("tracking signed median margin must be finite")
        if tracking_signed_median_margin < -1.0:
            raise ValueError("tracking signed median margin must not be below -1")
        if tracking_violation_fraction > 1.0:
            raise ValueError("tracking violation fraction must not exceed one")
        if not np.isfinite(therapeutic_reward):
            raise ValueError("therapeutic reward must be finite")
        index = self._cursor
        super().add(reward=0.0, **kwargs)
        self.tracking_violation_fractions[index] = float(tracking_violation_fraction)
        self.tracking_signed_median_margins[index] = float(
            tracking_signed_median_margin
        )
        self.mean_robot_forces_n[index] = float(mean_robot_force_n)
        self.mean_patient_active_task_supports_n[index] = float(
            mean_patient_active_task_support_n
        )
        self.patient_task_support_impulses_n_s[index] = float(
            patient_task_support_impulse_n_s
        )
        self.robot_task_support_impulses_n_s[index] = float(
            robot_task_support_impulse_n_s
        )
        self.therapeutic_rewards[index] = float(therapeutic_reward)

    def sample(self, batch_size: int) -> TaskFirstHistoryTransitionBatch:
        if batch_size <= 0 or batch_size > self._size:
            raise ValueError("batch size must lie inside the populated replay")
        indices = self._rng.integers(0, self._size, size=batch_size)
        return TaskFirstHistoryTransitionBatch(
            observations=self.observations[indices].copy(),
            previous_actions=self.previous_actions[indices].copy(),
            valid=self.valid[indices].copy(),
            actions=self.actions[indices].copy(),
            rewards=self.rewards[indices].copy(),
            next_observations=self.next_observations[indices].copy(),
            next_previous_actions=self.next_previous_actions[indices].copy(),
            next_valid=self.next_valid[indices].copy(),
            terminated=self.terminated[indices].copy(),
            tracking_violation_fractions=(
                self.tracking_violation_fractions[indices].copy()
            ),
            tracking_signed_median_margins=(
                self.tracking_signed_median_margins[indices].copy()
            ),
            mean_robot_forces_n=self.mean_robot_forces_n[indices].copy(),
            mean_patient_active_task_supports_n=(
                self.mean_patient_active_task_supports_n[indices].copy()
            ),
            patient_task_support_impulses_n_s=(
                self.patient_task_support_impulses_n_s[indices].copy()
            ),
            robot_task_support_impulses_n_s=(
                self.robot_task_support_impulses_n_s[indices].copy()
            ),
            therapeutic_rewards=self.therapeutic_rewards[indices].copy(),
        )


@dataclass(frozen=True)
class TaskFirstDiscreteSACUpdate:
    tracking_critic_loss: float
    force_critic_loss: float
    actor_loss: float
    alpha_loss: float
    alpha: float
    entropy: float
    predicted_feasible_fraction: float
    qualified_actor_fraction: float
    actor_update_applied: bool
    alpha_update_applied: bool
    all_finite: bool


class TaskFirstDiscreteSAC:
    """Categorical SAC whose physical objectives are applied lexicographically."""

    tracking_margin_limit = 0.0
    tracking_target_profile = "next_decision_block_signed_median_margin"
    supported_secondary_objectives = frozenset(
        {
            "minimum_robot_force",
            "maximum_patient_active_task_support",
            "maximum_therapeutic_return",
        }
    )

    def __init__(
        self,
        observation_dim: int,
        action_count: int,
        *,
        seed: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99**25,
        tau: float = 0.005,
        target_entropy_fraction: float = 0.98,
        hidden_dim: int = 48,
        secondary_objective: str = "minimum_robot_force",
    ) -> None:
        if secondary_objective not in self.supported_secondary_objectives:
            raise ValueError(f"unsupported secondary objective: {secondary_objective}")
        torch.manual_seed(seed)
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.target_entropy_fraction = float(target_entropy_fraction)
        self.secondary_objective = str(secondary_objective)
        self.actor = DiscreteHistoryActor(observation_dim, action_count, hidden_dim)
        self.tracking_critics = DiscreteHistoryTwinCritic(
            observation_dim, action_count, hidden_dim
        )
        self.force_critics = DiscreteHistoryTwinCritic(
            observation_dim, action_count, hidden_dim
        )
        self.target_tracking_critics = self._target_copy(self.tracking_critics)
        self.target_force_critics = self._target_copy(self.force_critics)
        self.log_alpha = nn.Parameter(torch.tensor(np.log(0.2), dtype=torch.float32))
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=learning_rate
        )
        self.tracking_optimizer = torch.optim.Adam(
            self.tracking_critics.parameters(), lr=learning_rate
        )
        self.force_optimizer = torch.optim.Adam(
            self.force_critics.parameters(), lr=learning_rate
        )
        self.alpha_optimizer = torch.optim.Adam((self.log_alpha,), lr=learning_rate)
        self.update_count = 0

    @staticmethod
    def _target_copy(module: nn.Module) -> nn.Module:
        target = copy.deepcopy(module)
        for parameter in target.parameters():
            parameter.requires_grad_(False)
        return target

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @staticmethod
    def _tracking_values(values: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return torch.maximum(values[0], values[1])

    @staticmethod
    def _positive_values(values: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return torch.maximum(F.softplus(values[0]), F.softplus(values[1]))

    @staticmethod
    def _conservative_return_values(
        values: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        return torch.minimum(values[0], values[1])

    @classmethod
    def feasible_mask(cls, tracking_values: torch.Tensor) -> torch.Tensor:
        return tracking_values <= cls.tracking_margin_limit

    @staticmethod
    def _fallback_indices(
        tracking_values: torch.Tensor,
        secondary_values: torch.Tensor,
        *,
        maximize_secondary: bool,
    ) -> torch.Tensor:
        rows: list[int] = []
        for tracking_row, secondary_row in zip(
            tracking_values.detach().cpu().numpy(),
            secondary_values.detach().cpu().numpy(),
            strict=True,
        ):
            rows.append(
                min(
                    range(len(tracking_row)),
                    key=lambda index: (
                        float(tracking_row[index]),
                        (
                            -float(secondary_row[index])
                            if maximize_secondary
                            else float(secondary_row[index])
                        ),
                    ),
                )
            )
        return torch.as_tensor(rows, dtype=torch.long, device=tracking_values.device)

    def _masked_policy(
        self,
        logits: torch.Tensor,
        tracking_values: torch.Tensor,
        secondary_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = self.feasible_mask(tracking_values)
        has_feasible = torch.any(mask, dim=-1)
        fallback = self._fallback_indices(
            tracking_values,
            secondary_values,
            maximize_secondary=(
                self.secondary_objective
                in {
                    "maximum_patient_active_task_support",
                    "maximum_therapeutic_return",
                }
            ),
        )
        effective_mask = mask.clone()
        if torch.any(~has_feasible):
            rows = torch.nonzero(~has_feasible, as_tuple=False).flatten()
            effective_mask[rows] = False
            effective_mask[rows, fallback[rows]] = True
        masked_logits = logits.masked_fill(~effective_mask, -1.0e9)
        log_probabilities = F.log_softmax(masked_logits, dim=-1)
        probabilities = log_probabilities.exp()
        return probabilities, log_probabilities, has_feasible, fallback

    def _policy_values(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        valid: torch.Tensor,
        *,
        targets: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tracking_module = (
            self.target_tracking_critics if targets else self.tracking_critics
        )
        force_module = self.target_force_critics if targets else self.force_critics
        tracking = self._tracking_values(
            tracking_module(observations, previous_actions, valid)
        )
        force_outputs = force_module(observations, previous_actions, valid)
        force = (
            self._conservative_return_values(force_outputs)
            if self.secondary_objective == "maximum_therapeutic_return"
            else self._positive_values(force_outputs)
        )
        return tracking, force

    def _secondary_outcomes(self, data: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.secondary_objective == "maximum_patient_active_task_support":
            return data["mean_patient_active_task_supports_n"]
        if self.secondary_objective == "maximum_therapeutic_return":
            return data["therapeutic_rewards"]
        return data["mean_robot_forces_n"]

    def _secondary_actor_cost(self, values: torch.Tensor) -> torch.Tensor:
        if self.secondary_objective in {
            "maximum_patient_active_task_support",
            "maximum_therapeutic_return",
        }:
            return -values
        return values

    @staticmethod
    def _tracking_target(data: dict[str, torch.Tensor]) -> torch.Tensor:
        """Use the current block's signed median margin from 20 mm."""
        return data["tracking_signed_median_margins"]

    def act(
        self,
        observations: np.ndarray,
        previous_actions: np.ndarray,
        valid: np.ndarray,
        *,
        deterministic: bool,
    ) -> int:
        tensors = (
            torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
            torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0),
        )
        with torch.no_grad():
            logits = self.actor(*tensors)
            tracking, force = self._policy_values(*tensors, targets=False)
            probabilities, _, has_feasible, fallback = self._masked_policy(
                logits, tracking, force
            )
            if not bool(has_feasible.item()):
                return int(fallback.item())
            if deterministic:
                return int(torch.argmax(probabilities, dim=-1).item())
            return int(Categorical(probs=probabilities).sample().item())

    @staticmethod
    def _qualified_mean(
        values: torch.Tensor, has_feasible: torch.Tensor
    ) -> torch.Tensor | None:
        """Average only states whose tracking mask admits an action."""

        if not bool(torch.any(has_feasible)):
            return None
        return torch.mean(values[has_feasible])

    @staticmethod
    def _chosen_loss(
        critics: DiscreteHistoryTwinCritic,
        data: dict[str, torch.Tensor],
        actions: torch.Tensor,
        target: torch.Tensor,
        transform,
    ) -> torch.Tensor:
        first, second = critics(
            data["observations"], data["previous_actions"], data["valid"]
        )
        chosen_first = transform(first).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        chosen_second = transform(second).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        return 0.5 * (
            F.smooth_l1_loss(chosen_first, target)
            + F.smooth_l1_loss(chosen_second, target)
        )

    @staticmethod
    def _optimize(
        loss: torch.Tensor, optimizer: torch.optim.Optimizer, module: nn.Module
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(module.parameters(), 10.0)
        optimizer.step()

    def update(
        self, batch: TaskFirstHistoryTransitionBatch
    ) -> TaskFirstDiscreteSACUpdate:
        data = batch.tensors()
        done = data["terminated"]
        with torch.no_grad():
            next_logits = self.actor(
                data["next_observations"],
                data["next_previous_actions"],
                data["next_valid"],
            )
            next_tracking, next_force = self._policy_values(
                data["next_observations"],
                data["next_previous_actions"],
                data["next_valid"],
                targets=True,
            )
            next_probabilities, _, _, _ = self._masked_policy(
                next_logits, next_tracking, next_force
            )
            expected_force = torch.sum(next_probabilities * next_force, dim=-1)
            tracking_target = self._tracking_target(data)
            force_target = (
                (1.0 - self.gamma) * self._secondary_outcomes(data)
                + self.gamma * (1.0 - done) * expected_force
            )

        actions = data["actions"]
        tracking_loss = self._chosen_loss(
            self.tracking_critics, data, actions, tracking_target, lambda value: value
        )
        self._optimize(
            tracking_loss, self.tracking_optimizer, self.tracking_critics
        )
        secondary_transform = (
            (lambda value: value)
            if self.secondary_objective == "maximum_therapeutic_return"
            else F.softplus
        )
        force_loss = self._chosen_loss(
            self.force_critics,
            data,
            actions,
            force_target,
            secondary_transform,
        )
        self._optimize(force_loss, self.force_optimizer, self.force_critics)

        logits = self.actor(
            data["observations"], data["previous_actions"], data["valid"]
        )
        with torch.no_grad():
            policy_tracking, policy_force = self._policy_values(
                data["observations"],
                data["previous_actions"],
                data["valid"],
                targets=False,
            )
        probabilities, log_probabilities, has_feasible, fallback = (
            self._masked_policy(
                logits, policy_tracking, policy_force
            )
        )
        feasible_row_loss = torch.sum(
            probabilities
            * (
                self._secondary_actor_cost(policy_force)
                + self.alpha.detach() * log_probabilities
            ),
            dim=-1,
        )
        qualified_actor_loss = self._qualified_mean(
            feasible_row_loss, has_feasible
        )
        actor_update_applied = qualified_actor_loss is not None
        if qualified_actor_loss is None:
            actor_loss = logits.sum() * 0.0
        else:
            actor_loss = qualified_actor_loss
            self._optimize(actor_loss, self.actor_optimizer, self.actor)

        entropy = -torch.sum(
            probabilities.detach() * log_probabilities.detach(), dim=-1
        )
        feasible_counts = torch.sum(probabilities > 0.0, dim=-1).float()
        target_entropy = self.target_entropy_fraction * torch.log(feasible_counts)
        qualified_alpha_loss = self._qualified_mean(
            self.log_alpha * (entropy - target_entropy), has_feasible
        )
        alpha_update_applied = qualified_alpha_loss is not None
        if qualified_alpha_loss is None:
            alpha_loss = self.log_alpha * 0.0
            reported_entropy = entropy.sum() * 0.0
        else:
            alpha_loss = qualified_alpha_loss
            reported_entropy = torch.mean(entropy[has_feasible])
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()

        with torch.no_grad():
            for source_module, target_module in (
                (self.tracking_critics, self.target_tracking_critics),
                (self.force_critics, self.target_force_critics),
            ):
                for source, target in zip(
                    source_module.parameters(), target_module.parameters(), strict=True
                ):
                    target.mul_(1.0 - self.tau).add_(source, alpha=self.tau)
        self.update_count += 1
        values = (
            tracking_loss,
            force_loss,
            actor_loss,
            alpha_loss,
            self.alpha,
            reported_entropy,
        )
        modules = (
            self.actor,
            self.tracking_critics,
            self.force_critics,
        )
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for module in modules
            for parameter in module.parameters()
        )
        return TaskFirstDiscreteSACUpdate(
            tracking_critic_loss=float(tracking_loss.detach()),
            force_critic_loss=float(force_loss.detach()),
            actor_loss=float(actor_loss.detach()),
            alpha_loss=float(alpha_loss.detach()),
            alpha=float(self.alpha.detach()),
            entropy=float(reported_entropy.detach()),
            predicted_feasible_fraction=float(torch.mean(has_feasible.float()).detach()),
            qualified_actor_fraction=float(
                torch.mean(has_feasible.float()).detach()
            ),
            actor_update_applied=actor_update_applied,
            alpha_update_applied=alpha_update_applied,
            all_finite=bool(all_finite),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "tracking_critics": self.tracking_critics.state_dict(),
            "force_critics": self.force_critics.state_dict(),
            "target_tracking_critics": self.target_tracking_critics.state_dict(),
            "target_force_critics": self.target_force_critics.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "update_count": self.update_count,
            "objective": {
                "maximum_patient_active_task_support": (
                    "tracking_feasibility_then_maximum_patient_active_task_support"
                ),
                "maximum_therapeutic_return": (
                    "tracking_feasibility_then_maximum_therapeutic_return"
                ),
                "minimum_robot_force": (
                    "tracking_feasibility_then_minimum_robot_force"
                ),
            }[self.secondary_objective],
            "secondary_objective": self.secondary_objective,
            "decision_discount_gamma": self.gamma,
            "tracking_margin_limit": self.tracking_margin_limit,
            "tracking_target_profile": self.tracking_target_profile,
        }
