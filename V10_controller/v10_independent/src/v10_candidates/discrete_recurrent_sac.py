"""Joint discrete SAC with ordered observable history."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F


@dataclass(frozen=True)
class HistoryTransitionBatch:
    observations: np.ndarray
    previous_actions: np.ndarray
    valid: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    next_previous_actions: np.ndarray
    next_valid: np.ndarray
    terminated: np.ndarray

    def tensors(self, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        return {
            "observations": torch.as_tensor(self.observations, dtype=torch.float32, device=device),
            "previous_actions": torch.as_tensor(self.previous_actions, dtype=torch.long, device=device),
            "valid": torch.as_tensor(self.valid, dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions, dtype=torch.long, device=device),
            "rewards": torch.as_tensor(self.rewards, dtype=torch.float32, device=device),
            "next_observations": torch.as_tensor(self.next_observations, dtype=torch.float32, device=device),
            "next_previous_actions": torch.as_tensor(self.next_previous_actions, dtype=torch.long, device=device),
            "next_valid": torch.as_tensor(self.next_valid, dtype=torch.float32, device=device),
            "terminated": torch.as_tensor(self.terminated, dtype=torch.float32, device=device),
        }


class HistoryTransitionReplay:
    """Fixed-size replay of one-step transitions with their ordered histories."""

    def __init__(
        self,
        observation_dim: int,
        action_count: int,
        history_steps: int,
        *,
        capacity: int = 4096,
        seed: int = 0,
    ) -> None:
        if min(observation_dim, action_count, history_steps, capacity) <= 0:
            raise ValueError("replay dimensions and capacity must be positive")
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        self.history_steps = int(history_steps)
        self.capacity = int(capacity)
        self._rng = np.random.default_rng(seed)
        self._cursor = 0
        self._size = 0
        history_shape = (capacity, history_steps)
        self.observations = np.zeros((*history_shape, observation_dim), dtype=np.float32)
        self.previous_actions = np.full(history_shape, action_count, dtype=np.int64)
        self.valid = np.zeros(history_shape, dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((*history_shape, observation_dim), dtype=np.float32)
        self.next_previous_actions = np.full(history_shape, action_count, dtype=np.int64)
        self.next_valid = np.zeros(history_shape, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        *,
        observations: np.ndarray,
        previous_actions: np.ndarray,
        valid: np.ndarray,
        action: int,
        reward: float,
        next_observations: np.ndarray,
        next_previous_actions: np.ndarray,
        next_valid: np.ndarray,
        terminated: bool,
    ) -> None:
        expected_observations = (self.history_steps, self.observation_dim)
        expected_history = (self.history_steps,)
        arrays = {
            "observations": np.asarray(observations, dtype=np.float32),
            "previous_actions": np.asarray(previous_actions, dtype=np.int64),
            "valid": np.asarray(valid, dtype=np.float32),
            "next_observations": np.asarray(next_observations, dtype=np.float32),
            "next_previous_actions": np.asarray(next_previous_actions, dtype=np.int64),
            "next_valid": np.asarray(next_valid, dtype=np.float32),
        }
        if arrays["observations"].shape != expected_observations:
            raise ValueError("observation history has the wrong shape")
        if arrays["next_observations"].shape != expected_observations:
            raise ValueError("next observation history has the wrong shape")
        for name in ("previous_actions", "valid", "next_previous_actions", "next_valid"):
            if arrays[name].shape != expected_history:
                raise ValueError(f"{name} has the wrong shape")
        if not 0 <= int(action) < self.action_count:
            raise ValueError("action index is outside the discrete grid")
        if not np.isfinite(float(reward)):
            raise ValueError("reward must be finite")
        if not all(np.isfinite(arrays[name]).all() for name in ("observations", "valid", "next_observations", "next_valid")):
            raise ValueError("history contains a non-finite value")

        index = self._cursor
        for name, value in arrays.items():
            getattr(self, name)[index] = value
        self.actions[index] = int(action)
        self.rewards[index] = float(reward)
        self.terminated[index] = float(bool(terminated))
        self._cursor = (self._cursor + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> HistoryTransitionBatch:
        if batch_size <= 0 or batch_size > self._size:
            raise ValueError("batch size must lie inside the populated replay")
        indices = self._rng.integers(0, self._size, size=batch_size)
        return HistoryTransitionBatch(
            observations=self.observations[indices].copy(),
            previous_actions=self.previous_actions[indices].copy(),
            valid=self.valid[indices].copy(),
            actions=self.actions[indices].copy(),
            rewards=self.rewards[indices].copy(),
            next_observations=self.next_observations[indices].copy(),
            next_previous_actions=self.next_previous_actions[indices].copy(),
            next_valid=self.next_valid[indices].copy(),
            terminated=self.terminated[indices].copy(),
        )


class OrderedHistory:
    """Deployment-side history builder shared by collection and evaluation."""

    def __init__(self, observation_dim: int, action_count: int, history_steps: int) -> None:
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        self.history_steps = int(history_steps)
        self.observations = np.zeros((history_steps, observation_dim), dtype=np.float32)
        self.previous_actions = np.full(history_steps, action_count, dtype=np.int64)
        self.valid = np.zeros(history_steps, dtype=np.float32)

    def append(self, observation: np.ndarray, previous_action: int | None) -> None:
        value = np.asarray(observation, dtype=np.float32)
        if value.shape != (self.observation_dim,) or not np.isfinite(value).all():
            raise ValueError("observation has the wrong shape or is not finite")
        action_index = self.action_count if previous_action is None else int(previous_action)
        if not 0 <= action_index <= self.action_count:
            raise ValueError("previous action index is invalid")
        self.observations[:-1] = self.observations[1:]
        self.previous_actions[:-1] = self.previous_actions[1:]
        self.valid[:-1] = self.valid[1:]
        self.observations[-1] = value
        self.previous_actions[-1] = action_index
        self.valid[-1] = 1.0

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.observations.copy(), self.previous_actions.copy(), self.valid.copy()


class _HistoryEncoder(nn.Module):
    def __init__(self, observation_dim: int, action_count: int, hidden_dim: int) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        embedding_dim = 4
        self.action_embedding = nn.Embedding(action_count + 1, embedding_dim)
        self.recurrent = nn.GRU(
            observation_dim + embedding_dim + 1,
            hidden_dim,
            batch_first=True,
        )

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if observations.ndim != 3 or observations.shape[-1] != self.observation_dim:
            raise ValueError("observations must be [batch, history, observation_dim]")
        if previous_actions.shape != observations.shape[:2] or valid.shape != observations.shape[:2]:
            raise ValueError("history tensors must align")
        embedded = self.action_embedding(previous_actions)
        sequence = torch.cat((observations, embedded, valid.unsqueeze(-1)), dim=-1)
        _, hidden = self.recurrent(sequence)
        return hidden[-1]


class DiscreteHistoryActor(nn.Module):
    def __init__(self, observation_dim: int, action_count: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.encoder = _HistoryEncoder(observation_dim, action_count, hidden_dim)
        self.logits = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, action_count))
        nn.init.zeros_(self.logits[-1].weight)
        nn.init.zeros_(self.logits[-1].bias)

    def forward(self, observations: torch.Tensor, previous_actions: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encoder(observations, previous_actions, valid))

    def probabilities(self, observations: torch.Tensor, previous_actions: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_probabilities = F.log_softmax(self(observations, previous_actions, valid), dim=-1)
        return log_probabilities.exp(), log_probabilities


class DiscreteHistoryQCritic(nn.Module):
    def __init__(self, observation_dim: int, action_count: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.encoder = _HistoryEncoder(observation_dim, action_count, hidden_dim)
        self.values = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, action_count))

    def forward(self, observations: torch.Tensor, previous_actions: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.values(self.encoder(observations, previous_actions, valid))


class DiscreteHistoryTwinCritic(nn.Module):
    def __init__(self, observation_dim: int, action_count: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.first = DiscreteHistoryQCritic(observation_dim, action_count, hidden_dim)
        self.second = DiscreteHistoryQCritic(observation_dim, action_count, hidden_dim)

    def forward(self, observations: torch.Tensor, previous_actions: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.first(observations, previous_actions, valid), self.second(observations, previous_actions, valid)


@dataclass(frozen=True)
class DiscreteSACUpdate:
    critic_loss: float
    actor_loss: float
    alpha_loss: float
    alpha: float
    entropy: float
    target_q_mean: float
    all_finite: bool


class DiscreteRecurrentSAC:
    """Categorical SAC that updates Actor and twin Critics on every call."""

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
    ) -> None:
        torch.manual_seed(seed)
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.target_entropy = float(target_entropy_fraction * np.log(action_count))
        self.actor = DiscreteHistoryActor(observation_dim, action_count, hidden_dim)
        self.critics = DiscreteHistoryTwinCritic(observation_dim, action_count, hidden_dim)
        self.target_critics = copy.deepcopy(self.critics)
        for parameter in self.target_critics.parameters():
            parameter.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(np.log(0.2), dtype=torch.float32))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=learning_rate)
        self.alpha_optimizer = torch.optim.Adam((self.log_alpha,), lr=learning_rate)
        self.update_count = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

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
            if deterministic:
                return int(torch.argmax(logits, dim=-1).item())
            return int(Categorical(logits=logits).sample().item())

    def action_probabilities(self, observations: np.ndarray, previous_actions: np.ndarray, valid: np.ndarray) -> np.ndarray:
        tensors = (
            torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
            torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0),
        )
        with torch.no_grad():
            probabilities, _ = self.actor.probabilities(*tensors)
        return probabilities[0].cpu().numpy().astype(np.float64)

    def update(self, batch: HistoryTransitionBatch) -> DiscreteSACUpdate:
        data = batch.tensors()
        with torch.no_grad():
            next_probabilities, next_log_probabilities = self.actor.probabilities(
                data["next_observations"], data["next_previous_actions"], data["next_valid"]
            )
            target_first, target_second = self.target_critics(
                data["next_observations"], data["next_previous_actions"], data["next_valid"]
            )
            next_values = torch.sum(
                next_probabilities
                * (torch.minimum(target_first, target_second) - self.alpha.detach() * next_log_probabilities),
                dim=-1,
            )
            target_q = data["rewards"] + self.gamma * (1.0 - data["terminated"]) * next_values

        first, second = self.critics(data["observations"], data["previous_actions"], data["valid"])
        chosen_first = first.gather(1, data["actions"].unsqueeze(-1)).squeeze(-1)
        chosen_second = second.gather(1, data["actions"].unsqueeze(-1)).squeeze(-1)
        critic_loss = 0.5 * (F.smooth_l1_loss(chosen_first, target_q) + F.smooth_l1_loss(chosen_second, target_q))
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), 10.0)
        self.critic_optimizer.step()

        probabilities, log_probabilities = self.actor.probabilities(
            data["observations"], data["previous_actions"], data["valid"]
        )
        with torch.no_grad():
            policy_first, policy_second = self.critics(
                data["observations"], data["previous_actions"], data["valid"]
            )
            policy_values = torch.minimum(policy_first, policy_second)
        actor_loss = torch.mean(
            torch.sum(probabilities * (self.alpha.detach() * log_probabilities - policy_values), dim=-1)
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_optimizer.step()

        entropy = -torch.mean(torch.sum(probabilities.detach() * log_probabilities.detach(), dim=-1))
        alpha_loss = self.log_alpha * (entropy - self.target_entropy)
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for source, target in zip(self.critics.parameters(), self.target_critics.parameters(), strict=True):
                target.mul_(1.0 - self.tau).add_(source, alpha=self.tau)
        self.update_count += 1
        values = (critic_loss, actor_loss, alpha_loss, self.alpha, entropy, target_q)
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for module in (self.actor, self.critics, self.target_critics)
            for parameter in module.parameters()
        )
        return DiscreteSACUpdate(
            critic_loss=float(critic_loss.detach()),
            actor_loss=float(actor_loss.detach()),
            alpha_loss=float(alpha_loss.detach()),
            alpha=float(self.alpha.detach()),
            entropy=float(entropy.detach()),
            target_q_mean=float(target_q.mean().detach()),
            all_finite=all_finite,
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(),
            "target_critics": self.target_critics.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "update_count": self.update_count,
        }
