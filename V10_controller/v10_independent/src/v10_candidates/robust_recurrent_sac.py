"""Training-only robust aggregation for balanced recurrent SAC."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from .balanced_recurrent_replay import BalancedEpisodeSequenceReplay
from .recurrent_sac import (
    RecurrentGaussianActor,
    RecurrentSequenceBatch,
    RecurrentTwinCritic,
)
from .stage1_sac import SACUpdateResult, Stage1SACLearner


class StratifiedBalancedEpisodeReplay(BalancedEpisodeSequenceReplay):
    """Draw the same number of recurrent windows from every training stratum."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        expected_episode_count: int,
        expected_strata: Sequence[str],
        burn_in_steps: int = 4,
        unroll_steps: int = 8,
        expected_episode_steps: int = 50,
        seed: int = 0,
    ) -> None:
        strata = tuple(str(value) for value in expected_strata)
        if not strata or len(set(strata)) != len(strata):
            raise ValueError("expected strata must be non-empty and unique")
        super().__init__(
            observation_dim,
            action_dim,
            expected_episode_count=expected_episode_count,
            burn_in_steps=burn_in_steps,
            unroll_steps=unroll_steps,
            expected_episode_steps=expected_episode_steps,
            seed=seed,
        )
        self.expected_strata = strata
        self._stratum_episode_indices: dict[str, np.ndarray] = {}
        self._stratum_episode_orders: dict[str, np.ndarray] = {}
        self._stratum_episode_cursors = {name: 0 for name in strata}

    def add_episode(self, **kwargs: Any) -> None:
        stratum = str(kwargs.get("scenario_group_id", ""))
        if stratum not in self.expected_strata:
            raise ValueError(f"episode uses unknown training stratum: {stratum}")
        super().add_episode(**kwargs)

    def _initialize_sampling(self) -> None:
        super()._initialize_sampling()
        counts = []
        for stratum in self.expected_strata:
            indices = np.asarray(
                [
                    index
                    for index, episode in enumerate(self._episodes)
                    if episode.scenario_group_id == stratum
                ],
                dtype=np.int64,
            )
            if len(indices) == 0:
                raise RuntimeError(f"training stratum has no episode: {stratum}")
            self._stratum_episode_indices[stratum] = indices
            self._stratum_episode_orders[stratum] = self._rng.permutation(indices)
            counts.append(len(indices))
        if len(set(counts)) != 1:
            raise RuntimeError("all training strata must contain equal episode counts")

    def _next_stratum_episode(self, stratum: str) -> int:
        indices = self._stratum_episode_indices[stratum]
        cursor = self._stratum_episode_cursors[stratum]
        if cursor >= len(indices):
            self._stratum_episode_orders[stratum] = self._rng.permutation(indices)
            cursor = 0
        episode_index = int(self._stratum_episode_orders[stratum][cursor])
        self._stratum_episode_cursors[stratum] = cursor + 1
        return episode_index

    def _draw_choices(self, count: int) -> list[tuple[int, int]]:
        if count <= 0 or count % len(self.expected_strata) != 0:
            raise ValueError("batch size must be a positive multiple of stratum count")
        if not self._sampling_started:
            self._initialize_sampling()
        assert self._start_draw_counts is not None
        choices = []
        repeats = count // len(self.expected_strata)
        for _ in range(repeats):
            for stratum in self.expected_strata:
                episode_index = self._next_stratum_episode(stratum)
                start = self._next_start(episode_index)
                self._episode_draw_counts[episode_index] += 1
                self._start_draw_counts[episode_index, start] += 1
                choices.append((episode_index, start))
        order = self._rng.permutation(len(choices))
        return [choices[int(index)] for index in order]

    def sampling_audit(self) -> dict[str, Any]:
        audit = super().sampling_audit()
        audit["expected_strata"] = list(self.expected_strata)
        audit["stratum_draw_counts"] = {
            stratum: int(
                sum(
                    self._episode_draw_counts[index]
                    for index, episode in enumerate(self._episodes)
                    if episode.scenario_group_id == stratum
                )
            )
            for stratum in self.expected_strata
        }
        values = np.asarray(list(audit["stratum_draw_counts"].values()))
        audit["stratum_draw_count_span"] = int(np.ptp(values))
        return audit


class RobustRecurrentSACLearner(Stage1SACLearner):
    """Recurrent SAC minimizing the largest patient-stratum training loss."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        expected_strata: Sequence[str],
        seed: int,
        learning_rate: float = 3e-4,
        tau: float = 0.005,
        macro_gamma: float = 0.99**25,
        target_entropy: float = -1.0,
    ) -> None:
        strata = tuple(str(value) for value in expected_strata)
        if not strata or len(set(strata)) != len(strata):
            raise ValueError("expected strata must be non-empty and unique")
        super().__init__(
            "recurrent",
            observation_dim,
            action_dim,
            seed=seed,
            learning_rate=learning_rate,
            tau=tau,
            macro_gamma=macro_gamma,
            target_entropy=target_entropy,
        )
        self.expected_strata = strata
        self.last_robust_summary: dict[str, Any] = {}

    def _stratum_maximum(
        self,
        values: torch.Tensor,
        labels: tuple[str, ...],
    ) -> tuple[torch.Tensor, dict[str, float], str]:
        means = []
        summary: dict[str, float] = {}
        for stratum in self.expected_strata:
            indices = [index for index, label in enumerate(labels) if label == stratum]
            if not indices:
                raise ValueError(f"batch omits required training stratum: {stratum}")
            mean = values[indices].mean()
            means.append(mean)
            summary[stratum] = float(mean.detach().cpu().item())
        stacked = torch.stack(means)
        worst_index = int(torch.argmax(stacked.detach()).cpu().item())
        return stacked[worst_index], summary, self.expected_strata[worst_index]

    def update(self, batch: RecurrentSequenceBatch) -> SACUpdateResult:
        unknown = set(batch.scenario_group_ids) - set(self.expected_strata)
        if unknown:
            raise ValueError(f"batch contains unknown training strata: {sorted(unknown)}")
        tensors = batch.tensors()
        burn_in = int(np.flatnonzero(batch.loss_mask[0])[0])
        if not np.all(batch.loss_mask[:, burn_in:]):
            raise ValueError("robust batch must have one contiguous unroll mask")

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
            target_first = target_critics.first.values_from_encoded(
                target_first_encoded[:, 1:], next_actions
            )
            target_second = target_critics.second.values_from_encoded(
                target_second_encoded[:, 1:], next_actions
            )
            target_q = rewards + self.macro_gamma * bootstrap * (
                torch.minimum(target_first, target_second)
                - self.alpha.detach() * next_log_probability
            )

        first_encoded = self._burn_in_encoded(
            critics.first, observations, previous_actions, burn_in
        )
        second_encoded = self._burn_in_encoded(
            critics.second, observations, previous_actions, burn_in
        )
        first = critics.first.values_from_encoded(
            first_encoded[:, :-1], replay_actions
        )
        second = critics.second.values_from_encoded(
            second_encoded[:, :-1], replay_actions
        )
        per_value_critic_loss = 0.5 * (
            (first - target_q).square() + (second - target_q).square()
        )
        critic_loss, critic_groups, worst_critic = self._stratum_maximum(
            per_value_critic_loss, batch.scenario_group_ids
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self._set_requires_grad(critics, False)
        policy_actions, log_probability = actor.sample_from_encoded(
            actor_encoded[:, :-1]
        )
        policy_first = critics.first.values_from_encoded(
            first_encoded[:, :-1].detach(), policy_actions
        )
        policy_second = critics.second.values_from_encoded(
            second_encoded[:, :-1].detach(), policy_actions
        )
        per_value_actor_loss = self.alpha.detach() * log_probability - torch.minimum(
            policy_first, policy_second
        )
        actor_loss, actor_groups, worst_actor = self._stratum_maximum(
            per_value_actor_loss, batch.scenario_group_ids
        )
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        self._set_requires_grad(critics, True)

        self.last_robust_summary = {
            "critic_group_losses": critic_groups,
            "actor_group_losses": actor_groups,
            "worst_critic_stratum": worst_critic,
            "worst_actor_stratum": worst_actor,
        }
        return self._finish_update(
            critic_loss, actor_loss, log_probability, target_q
        )
