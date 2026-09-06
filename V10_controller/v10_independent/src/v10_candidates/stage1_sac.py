"""Isolated parameter-matched SAC learners for the Stage 1 comparison."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .recurrent_sac import (
    CriticHeadActivation,
    LOG_STD_MAX,
    LOG_STD_MIN,
    EpisodeSequenceReplay,
    RecurrentGaussianActor,
    RecurrentSequenceBatch,
    RecurrentTwinCritic,
    frozen_target_copy,
    trainable_parameter_count,
)


Architecture = Literal["feedforward", "recurrent"]


class FeedForwardGaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.network = nn.Sequential(
            nn.Linear(self.state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 72),
            nn.Tanh(),
        )
        self.mean = nn.Linear(72, self.action_dim)
        self.log_std = nn.Linear(72, self.action_dim)

    def _distribution_parameters(
        self, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.network(states)
        return self.mean(features), torch.clamp(
            self.log_std(features), LOG_STD_MIN, LOG_STD_MAX
        )

    def sample(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self._distribution_parameters(states)
        distribution = Normal(mean, log_std.exp())
        pre_tanh = distribution.rsample()
        action = torch.tanh(pre_tanh)
        log_probability = (
            distribution.log_prob(pre_tanh)
            - torch.log(1.0 - action.square() + 1e-6)
        ).sum(dim=-1, keepdim=True)
        return action, log_probability

    def deterministic(self, states: torch.Tensor) -> torch.Tensor:
        mean, _ = self._distribution_parameters(states)
        return torch.tanh(mean)


class FeedForwardQCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 72),
            nn.Tanh(),
            nn.Linear(72, 1),
        )

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((states, actions), dim=-1))


class FeedForwardTwinCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.first = FeedForwardQCritic(state_dim, action_dim)
        self.second = FeedForwardQCritic(state_dim, action_dim)

    def forward(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.first(states, actions), self.second(states, actions)


def frozen_feedforward_target(critic: FeedForwardTwinCritic) -> FeedForwardTwinCritic:
    target = copy.deepcopy(critic)
    target.eval()
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    return target


@dataclass(frozen=True)
class SACUpdateResult:
    critic_loss: float
    actor_loss: float
    alpha_loss: float
    alpha: float
    q_target_mean: float
    log_probability_mean: float
    all_finite: bool


class Stage1SACLearner:
    """One shared SAC update schedule with architecture-specific encoders."""

    def __init__(
        self,
        architecture: Architecture,
        observation_dim: int,
        action_dim: int,
        *,
        seed: int,
        learning_rate: float = 3e-4,
        tau: float = 0.005,
        macro_gamma: float = 0.99**25,
        target_entropy: float = -1.0,
        critic_head_activation: CriticHeadActivation = "tanh",
        critic_value_mean: float = 0.0,
        critic_value_scale: float = 1.0,
    ) -> None:
        if architecture not in ("feedforward", "recurrent"):
            raise ValueError("unknown Stage 1 architecture")
        if architecture == "feedforward" and critic_head_activation != "tanh":
            raise ValueError("critic head activation is only configurable for recurrent architecture")
        if not np.isfinite(critic_value_mean):
            raise ValueError("critic_value_mean must be finite")
        if not np.isfinite(critic_value_scale) or critic_value_scale <= 0.0:
            raise ValueError("critic_value_scale must be finite and positive")
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.architecture = architecture
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.state_dim = self.observation_dim + self.action_dim
        self.tau = float(tau)
        self.macro_gamma = float(macro_gamma)
        self.target_entropy = float(target_entropy)
        self.critic_head_activation = critic_head_activation
        self.critic_value_mean = float(critic_value_mean)
        self.critic_value_scale = float(critic_value_scale)
        if architecture == "feedforward":
            self.actor: nn.Module = FeedForwardGaussianActor(
                self.state_dim, self.action_dim
            )
            self.critics: nn.Module = FeedForwardTwinCritic(
                self.state_dim, self.action_dim
            )
            self.target_critics: nn.Module = frozen_feedforward_target(self.critics)
        else:
            self.actor = RecurrentGaussianActor(self.observation_dim, self.action_dim)
            self.critics = RecurrentTwinCritic(
                self.observation_dim,
                self.action_dim,
                head_activation=critic_head_activation,
            )
            self.target_critics = frozen_target_copy(self.critics)
        self.log_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=learning_rate)
        self.alpha_optimizer = torch.optim.Adam((self.log_alpha,), lr=learning_rate)
        self.update_count = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def set_critic_value_normalization(self, mean: float, scale: float) -> None:
        """Freeze the affine scale used only inside the recurrent Critic loss."""
        if not np.isfinite(mean):
            raise ValueError("critic value mean must be finite")
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("critic value scale must be finite and positive")
        self.critic_value_mean = float(mean)
        self.critic_value_scale = float(scale)

    def _critic_to_actual(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.critic_value_scale + self.critic_value_mean

    def _actual_to_critic(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self.critic_value_mean) / self.critic_value_scale

    def parameter_summary(self) -> dict[str, int]:
        return {
            "actor": trainable_parameter_count(self.actor),
            "twin_critics": trainable_parameter_count(self.critics),
            "target_critics": trainable_parameter_count(self.target_critics),
            "entropy": int(self.log_alpha.numel()),
        }

    @staticmethod
    def _state_tensor(
        observations: torch.Tensor, previous_actions: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat((observations, previous_actions), dim=-1)

    @staticmethod
    def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)

    def _feedforward_update(
        self, tensors: dict[str, torch.Tensor], burn_in: int
    ) -> SACUpdateResult:
        actor = self.actor
        critics = self.critics
        target_critics = self.target_critics
        assert isinstance(actor, FeedForwardGaussianActor)
        assert isinstance(critics, FeedForwardTwinCritic)
        assert isinstance(target_critics, FeedForwardTwinCritic)
        unroll = tensors["commanded_actions"].shape[1] - burn_in
        states = self._state_tensor(
            tensors["observations"][:, burn_in : burn_in + unroll],
            tensors["previous_actions"][:, burn_in : burn_in + unroll],
        )
        next_states = self._state_tensor(
            tensors["observations"][:, burn_in + 1 : burn_in + unroll + 1],
            tensors["previous_actions"][:, burn_in + 1 : burn_in + unroll + 1],
        )
        replay_actions = tensors["commanded_actions"][:, burn_in:]
        rewards = tensors["rewards"][:, burn_in:].unsqueeze(-1)
        bootstrap = tensors["bootstrap_mask"][:, burn_in:].unsqueeze(-1)
        with torch.no_grad():
            next_actions, next_log_probability = actor.sample(next_states)
            target_first, target_second = target_critics(next_states, next_actions)
            target_q = rewards + self.macro_gamma * bootstrap * (
                torch.minimum(target_first, target_second)
                - self.alpha.detach() * next_log_probability
            )
        first, second = critics(states, replay_actions)
        critic_loss = 0.5 * (
            torch.mean((first - target_q).square())
            + torch.mean((second - target_q).square())
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self._set_requires_grad(critics, False)
        policy_actions, log_probability = actor.sample(states)
        policy_first, policy_second = critics(states, policy_actions)
        actor_loss = torch.mean(
            self.alpha.detach() * log_probability
            - torch.minimum(policy_first, policy_second)
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self._set_requires_grad(critics, True)
        return self._finish_update(
            critic_loss, actor_loss, log_probability, target_q
        )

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

    def _recurrent_update(
        self, tensors: dict[str, torch.Tensor], burn_in: int
    ) -> SACUpdateResult:
        actor = self.actor
        critics = self.critics
        target_critics = self.target_critics
        assert isinstance(actor, RecurrentGaussianActor)
        assert isinstance(critics, RecurrentTwinCritic)
        assert isinstance(target_critics, RecurrentTwinCritic)
        observations = tensors["observations"]
        previous_actions = tensors["previous_actions"]
        replay_actions = tensors["commanded_actions"][:, burn_in:]
        rewards = tensors["rewards"][:, burn_in:].unsqueeze(-1)
        bootstrap = tensors["bootstrap_mask"][:, burn_in:].unsqueeze(-1)

        actor_encoded = self._burn_in_encoded(
            actor, observations, previous_actions, burn_in
        )
        with torch.no_grad():
            next_actions, next_log_probability = actor.sample_from_encoded(
                actor_encoded[:, 1:]
            )
            target_first_encoded = self._burn_in_encoded(
                target_critics.first, observations, previous_actions, burn_in
            )
            target_second_encoded = self._burn_in_encoded(
                target_critics.second, observations, previous_actions, burn_in
            )
            target_first_normalized = target_critics.first.values_from_encoded(
                target_first_encoded[:, 1:], next_actions
            )
            target_second_normalized = target_critics.second.values_from_encoded(
                target_second_encoded[:, 1:], next_actions
            )
            target_q_actual = rewards + self.macro_gamma * bootstrap * (
                torch.minimum(
                    self._critic_to_actual(target_first_normalized),
                    self._critic_to_actual(target_second_normalized),
                )
                - self.alpha.detach() * next_log_probability
            )
            target_q = self._actual_to_critic(target_q_actual)

        first_encoded = self._burn_in_encoded(
            critics.first, observations, previous_actions, burn_in
        )
        second_encoded = self._burn_in_encoded(
            critics.second, observations, previous_actions, burn_in
        )
        first = critics.first.values_from_encoded(first_encoded[:, :-1], replay_actions)
        second = critics.second.values_from_encoded(second_encoded[:, :-1], replay_actions)
        critic_loss = 0.5 * (
            torch.mean((first - target_q).square())
            + torch.mean((second - target_q).square())
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self._set_requires_grad(critics, False)
        policy_actions, log_probability = actor.sample_from_encoded(
            actor_encoded[:, :-1]
        )
        policy_first_normalized = critics.first.values_from_encoded(
            first_encoded[:, :-1].detach(), policy_actions
        )
        policy_second_normalized = critics.second.values_from_encoded(
            second_encoded[:, :-1].detach(), policy_actions
        )
        policy_first = self._critic_to_actual(policy_first_normalized)
        policy_second = self._critic_to_actual(policy_second_normalized)
        actor_loss = torch.mean(
            self.alpha.detach() * log_probability
            - torch.minimum(policy_first, policy_second)
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self._set_requires_grad(critics, True)
        return self._finish_update(
            critic_loss, actor_loss, log_probability, target_q_actual
        )

    def _finish_update(
        self,
        critic_loss: torch.Tensor,
        actor_loss: torch.Tensor,
        log_probability: torch.Tensor,
        target_q: torch.Tensor,
    ) -> SACUpdateResult:
        alpha_loss = -torch.mean(
            self.log_alpha * (log_probability.detach() + self.target_entropy)
        )
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            for source, target in zip(
                self.critics.parameters(),
                self.target_critics.parameters(),
                strict=True,
            ):
                target.mul_(1.0 - self.tau).add_(source, alpha=self.tau)
        self.update_count += 1
        values = (
            critic_loss,
            actor_loss,
            alpha_loss,
            self.alpha,
            target_q,
            log_probability,
        )
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for module in (self.actor, self.critics, self.target_critics)
            for parameter in module.parameters()
        )
        return SACUpdateResult(
            critic_loss=float(critic_loss.detach().cpu().item()),
            actor_loss=float(actor_loss.detach().cpu().item()),
            alpha_loss=float(alpha_loss.detach().cpu().item()),
            alpha=float(self.alpha.detach().cpu().item()),
            q_target_mean=float(target_q.detach().mean().cpu().item()),
            log_probability_mean=float(
                log_probability.detach().mean().cpu().item()
            ),
            all_finite=bool(all_finite),
        )

    def update(self, batch: RecurrentSequenceBatch) -> SACUpdateResult:
        tensors = batch.tensors()
        burn_in = int(np.flatnonzero(batch.loss_mask[0])[0])
        if not np.all(batch.loss_mask[:, burn_in:]):
            raise ValueError("Stage 1 batch must have one contiguous unroll mask")
        if self.architecture == "feedforward":
            return self._feedforward_update(tensors, burn_in)
        return self._recurrent_update(tensors, burn_in)

    def stochastic_action(
        self,
        observation: np.ndarray,
        previous_action: np.ndarray,
        hidden: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, torch.Tensor | None]:
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        previous_tensor = torch.as_tensor(previous_action, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            if self.architecture == "feedforward":
                assert isinstance(self.actor, FeedForwardGaussianActor)
                action, _ = self.actor.sample(
                    torch.cat((observation_tensor, previous_tensor), dim=-1)
                )
                next_hidden = None
            else:
                assert isinstance(self.actor, RecurrentGaussianActor)
                action, _, next_hidden = self.actor.sample_step(
                    observation_tensor, previous_tensor, hidden
                )
        return action[0].cpu().numpy().astype(np.float32), next_hidden

    def deterministic_action(
        self,
        observation: np.ndarray,
        previous_action: np.ndarray,
        hidden: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, torch.Tensor | None]:
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        previous_tensor = torch.as_tensor(previous_action, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            if self.architecture == "feedforward":
                assert isinstance(self.actor, FeedForwardGaussianActor)
                action = self.actor.deterministic(
                    torch.cat((observation_tensor, previous_tensor), dim=-1)
                )
                next_hidden = None
            else:
                assert isinstance(self.actor, RecurrentGaussianActor)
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
        """Return conservative Q values for candidates after an ordered history."""

        observations = np.asarray(observations, dtype=np.float32)
        previous_actions = np.asarray(previous_actions, dtype=np.float32)
        candidate_actions = np.asarray(candidate_actions, dtype=np.float32)
        if observations.ndim != 2 or observations.shape[1] != self.observation_dim:
            raise ValueError("observations must be an ordered two-dimensional history")
        if previous_actions.shape != (len(observations), self.action_dim):
            raise ValueError("previous_actions must align with the observation history")
        if candidate_actions.ndim != 2 or candidate_actions.shape[1] != self.action_dim:
            raise ValueError("candidate_actions must have one row per candidate")
        if len(observations) == 0 or len(candidate_actions) == 0:
            raise ValueError("history and candidate action set must be non-empty")

        observation_tensor = torch.as_tensor(observations).unsqueeze(0)
        previous_tensor = torch.as_tensor(previous_actions).unsqueeze(0)
        candidate_tensor = torch.as_tensor(candidate_actions)
        with torch.no_grad():
            if self.architecture == "feedforward":
                assert isinstance(self.critics, FeedForwardTwinCritic)
                state = self._state_tensor(
                    observation_tensor[:, -1], previous_tensor[:, -1]
                ).expand(len(candidate_actions), -1)
                first, second = self.critics(state, candidate_tensor)
            else:
                assert isinstance(self.critics, RecurrentTwinCritic)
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
                first = self._critic_to_actual(first)
                second = self._critic_to_actual(second)
        return torch.minimum(first, second).reshape(-1).cpu().numpy().astype(np.float64)

    def state_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "critic_head_activation": self.critic_head_activation,
            "critic_value_mean": self.critic_value_mean,
            "critic_value_scale": self.critic_value_scale,
            "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(),
            "target_critics": self.target_critics.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "update_count": self.update_count,
        }


def replay_from_arrays(
    arrays: dict[str, np.ndarray],
    *,
    observation_dim: int,
    action_dim: int,
    seed: int,
) -> EpisodeSequenceReplay:
    replay = EpisodeSequenceReplay(
        observation_dim,
        action_dim,
        burn_in_steps=4,
        unroll_steps=8,
        expected_episode_steps=50,
        seed=seed,
    )
    component_names = (
        "r_tracking",
        "r_robot_contribution",
        "r_action_smoothness",
    )
    for name in component_names:
        if name not in arrays:
            raise ValueError(f"Stage 1 replay is missing reward component {name}")
    for episode_id in np.unique(arrays["episode_ids"]):
        indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        if not np.array_equal(arrays["step_indices"][indices], np.arange(50)):
            raise ValueError("Stage 1 replay episode is incomplete or unordered")
        observations = np.concatenate(
            (
                arrays["observations"][indices[:1]],
                arrays["next_observations"][indices],
            ),
            axis=0,
        )
        base_id = (
            int(arrays["base_scenario_ids"][indices[0]])
            if "base_scenario_ids" in arrays
            else int(arrays["scenario_ids"][indices[0]])
        )
        replay.add_episode(
            session_id=f"episode-{int(episode_id)}",
            scenario_group_id=f"base-{base_id}",
            observations=observations,
            commanded_actions=arrays["commanded_actions"][indices],
            executed_actions=arrays["actions"][indices],
            rewards=arrays["rewards"][indices],
            reward_components=np.column_stack(
                [arrays[name][indices] for name in component_names]
            ),
            terminated=arrays["terminated"][indices],
            truncated=arrays["truncated"][indices],
        )
    return replay
