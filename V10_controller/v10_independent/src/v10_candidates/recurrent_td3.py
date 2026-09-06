"""Isolated recurrent TD3 learner for the balanced V10 diagnostic."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from .recurrent_sac import (
    RecurrentSequenceBatch,
    RecurrentTwinCritic,
    frozen_target_copy,
    trainable_parameter_count,
)


class RecurrentDeterministicActor(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 32,
        head_dim: int = 32,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.recurrent = nn.GRU(
            input_size=self.observation_dim + self.action_dim,
            hidden_size=self.hidden_dim,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, head_dim),
            nn.Tanh(),
        )
        self.mean = nn.Linear(head_dim, self.action_dim)

    def encode(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if observations.ndim != 3 or previous_actions.ndim != 3:
            raise ValueError("sequence inputs must have batch, time, and feature axes")
        if observations.shape[:2] != previous_actions.shape[:2]:
            raise ValueError("observation and previous-action sequences must align")
        if observations.shape[-1] != self.observation_dim:
            raise ValueError("unexpected observation dimension")
        if previous_actions.shape[-1] != self.action_dim:
            raise ValueError("unexpected previous-action dimension")
        return self.recurrent(
            torch.cat((observations, previous_actions), dim=-1), hidden
        )

    def actions_from_encoded(self, encoded: torch.Tensor) -> torch.Tensor:
        if encoded.ndim != 3 or encoded.shape[-1] != self.hidden_dim:
            raise ValueError("encoded states must have batch, time, and hidden axes")
        return torch.tanh(self.mean(self.head(encoded)))

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded, next_hidden = self.encode(observations, previous_actions, hidden)
        return self.actions_from_encoded(encoded), next_hidden

    def step(
        self,
        observation: torch.Tensor,
        previous_action: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if observation.ndim != 2 or previous_action.ndim != 2:
            raise ValueError("step inputs must have batch and feature axes")
        actions, next_hidden = self.forward(
            observation.unsqueeze(1), previous_action.unsqueeze(1), hidden
        )
        return actions[:, 0], next_hidden


def _frozen_actor_copy(actor: RecurrentDeterministicActor) -> RecurrentDeterministicActor:
    target = copy.deepcopy(actor)
    target.eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    return target


@dataclass(frozen=True)
class TD3UpdateResult:
    critic_loss: float
    actor_loss: float | None
    actor_updated: bool
    q_target_mean: float
    all_finite: bool


class RecurrentTD3Learner:
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        seed: int,
        learning_rate: float = 3e-4,
        tau: float = 0.005,
        macro_gamma: float = 0.99**25,
        policy_delay: int = 2,
        target_policy_noise: float = 0.2,
        target_noise_clip: float = 0.5,
    ) -> None:
        if policy_delay <= 0:
            raise ValueError("policy delay must be positive")
        if target_policy_noise < 0.0 or target_noise_clip < 0.0:
            raise ValueError("target noise settings must be nonnegative")
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.tau = float(tau)
        self.macro_gamma = float(macro_gamma)
        self.policy_delay = int(policy_delay)
        self.target_policy_noise = float(target_policy_noise)
        self.target_noise_clip = float(target_noise_clip)
        self.actor = RecurrentDeterministicActor(observation_dim, action_dim)
        self.target_actor = _frozen_actor_copy(self.actor)
        self.critics = RecurrentTwinCritic(observation_dim, action_dim)
        self.target_critics = frozen_target_copy(self.critics)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=learning_rate
        )
        self.update_count = 0
        self.actor_update_count = 0

    @staticmethod
    def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)

    @staticmethod
    def _burn_in_encoded(
        module: Any,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        burn_in: int,
    ) -> torch.Tensor:
        with torch.no_grad():
            _, hidden = module.encode(
                observations[:, :burn_in], previous_actions[:, :burn_in]
            )
        encoded, _ = module.encode(
            observations[:, burn_in:],
            previous_actions[:, burn_in:],
            hidden.detach(),
        )
        return encoded

    @staticmethod
    def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        with torch.no_grad():
            for source_parameter, target_parameter in zip(
                source.parameters(), target.parameters(), strict=True
            ):
                target_parameter.mul_(1.0 - tau).add_(
                    source_parameter, alpha=tau
                )

    def load_phase0_sac_state(self, state: dict[str, Any]) -> None:
        actor_result = self.actor.load_state_dict(state["actor"], strict=False)
        if actor_result.missing_keys or set(actor_result.unexpected_keys) != {
            "log_std.weight",
            "log_std.bias",
        }:
            raise ValueError("Phase-0 SAC Actor is incompatible with TD3 Actor")
        self.critics.load_state_dict(state["critics"])
        self.target_critics.load_state_dict(state["target_critics"])
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.update_count = int(state["update_count"])
        self.actor_update_count = 0

    def parameter_summary(self) -> dict[str, int]:
        return {
            "actor": trainable_parameter_count(self.actor),
            "target_actor": trainable_parameter_count(self.target_actor),
            "twin_critics": trainable_parameter_count(self.critics),
            "target_critics": trainable_parameter_count(self.target_critics),
            "entropy": 0,
        }

    def update(self, batch: RecurrentSequenceBatch) -> TD3UpdateResult:
        tensors = batch.tensors()
        burn_in = int(np.flatnonzero(batch.loss_mask[0])[0])
        if not np.all(batch.loss_mask[:, burn_in:]):
            raise ValueError("TD3 batch must have one contiguous unroll mask")
        observations = tensors["observations"]
        previous_actions = tensors["previous_actions"]
        replay_actions = tensors["commanded_actions"][:, burn_in:]
        rewards = tensors["rewards"][:, burn_in:].unsqueeze(-1)
        bootstrap = tensors["bootstrap_mask"][:, burn_in:].unsqueeze(-1)

        with torch.no_grad():
            target_actor_encoded = self._burn_in_encoded(
                self.target_actor, observations, previous_actions, burn_in
            )
            next_actions = self.target_actor.actions_from_encoded(
                target_actor_encoded[:, 1:]
            )
            noise = torch.randn_like(next_actions) * self.target_policy_noise
            noise = torch.clamp(
                noise, -self.target_noise_clip, self.target_noise_clip
            )
            next_actions = torch.clamp(next_actions + noise, -1.0, 1.0)
            target_first_encoded = self._burn_in_encoded(
                self.target_critics.first, observations, previous_actions, burn_in
            )
            target_second_encoded = self._burn_in_encoded(
                self.target_critics.second, observations, previous_actions, burn_in
            )
            target_first = self.target_critics.first.values_from_encoded(
                target_first_encoded[:, 1:], next_actions
            )
            target_second = self.target_critics.second.values_from_encoded(
                target_second_encoded[:, 1:], next_actions
            )
            target_q = rewards + self.macro_gamma * bootstrap * torch.minimum(
                target_first, target_second
            )

        first_encoded = self._burn_in_encoded(
            self.critics.first, observations, previous_actions, burn_in
        )
        second_encoded = self._burn_in_encoded(
            self.critics.second, observations, previous_actions, burn_in
        )
        first = self.critics.first.values_from_encoded(
            first_encoded[:, :-1], replay_actions
        )
        second = self.critics.second.values_from_encoded(
            second_encoded[:, :-1], replay_actions
        )
        critic_loss = 0.5 * (
            torch.mean((first - target_q).square())
            + torch.mean((second - target_q).square())
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        self.update_count += 1

        actor_loss: torch.Tensor | None = None
        actor_updated = self.update_count % self.policy_delay == 0
        if actor_updated:
            self._set_requires_grad(self.critics, False)
            actor_encoded = self._burn_in_encoded(
                self.actor, observations, previous_actions, burn_in
            )
            policy_actions = self.actor.actions_from_encoded(actor_encoded[:, :-1])
            policy_first_encoded = self._burn_in_encoded(
                self.critics.first, observations, previous_actions, burn_in
            )
            policy_values = self.critics.first.values_from_encoded(
                policy_first_encoded[:, :-1].detach(), policy_actions
            )
            actor_loss = -torch.mean(policy_values)
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            self._set_requires_grad(self.critics, True)
            self.actor_update_count += 1
            self._soft_update(self.actor, self.target_actor, self.tau)
            self._soft_update(self.critics, self.target_critics, self.tau)

        values = [critic_loss, target_q]
        if actor_loss is not None:
            values.append(actor_loss)
        modules = (self.actor, self.target_actor, self.critics, self.target_critics)
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for module in modules
            for parameter in module.parameters()
        )
        return TD3UpdateResult(
            critic_loss=float(critic_loss.detach().cpu().item()),
            actor_loss=(
                None if actor_loss is None else float(actor_loss.detach().cpu().item())
            ),
            actor_updated=actor_updated,
            q_target_mean=float(target_q.detach().mean().cpu().item()),
            all_finite=bool(all_finite),
        )

    def deterministic_action(
        self,
        observation: np.ndarray,
        previous_action: np.ndarray,
        hidden: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, torch.Tensor | None]:
        observation_tensor = torch.as_tensor(
            observation, dtype=torch.float32
        ).reshape(1, -1)
        previous_tensor = torch.as_tensor(
            previous_action, dtype=torch.float32
        ).reshape(1, -1)
        with torch.no_grad():
            action, next_hidden = self.actor.step(
                observation_tensor, previous_tensor, hidden
            )
        return action[0].cpu().numpy().astype(np.float32), next_hidden

    def critic_action_values(
        self,
        observations: np.ndarray,
        previous_actions: np.ndarray,
        candidate_actions: np.ndarray,
    ) -> np.ndarray:
        observations = np.asarray(observations, dtype=np.float32)
        previous_actions = np.asarray(previous_actions, dtype=np.float32)
        candidate_actions = np.asarray(candidate_actions, dtype=np.float32)
        if observations.ndim != 2 or observations.shape[1] != self.observation_dim:
            raise ValueError("observations must be an ordered history")
        if previous_actions.shape != (len(observations), self.action_dim):
            raise ValueError("previous actions must align with observations")
        if candidate_actions.ndim != 2 or candidate_actions.shape[1] != self.action_dim:
            raise ValueError("candidate actions must have one row per action")
        observation_tensor = torch.as_tensor(observations).unsqueeze(0)
        previous_tensor = torch.as_tensor(previous_actions).unsqueeze(0)
        candidate_tensor = torch.as_tensor(candidate_actions)
        with torch.no_grad():
            first_encoded, _ = self.critics.first.encode(
                observation_tensor, previous_tensor
            )
            second_encoded, _ = self.critics.second.encode(
                observation_tensor, previous_tensor
            )
            first = self.critics.first.values_from_encoded(
                first_encoded[:, -1:].expand(len(candidate_actions), -1, -1),
                candidate_tensor.unsqueeze(1),
            )
            second = self.critics.second.values_from_encoded(
                second_encoded[:, -1:].expand(len(candidate_actions), -1, -1),
                candidate_tensor.unsqueeze(1),
            )
        return torch.minimum(first, second).reshape(-1).cpu().numpy().astype(np.float64)

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "critics": self.critics.state_dict(),
            "target_critics": self.target_critics.state_dict(),
            "update_count": self.update_count,
            "actor_update_count": self.actor_update_count,
            "policy_delay": self.policy_delay,
            "target_policy_noise": self.target_policy_noise,
            "target_noise_clip": self.target_noise_clip,
        }

