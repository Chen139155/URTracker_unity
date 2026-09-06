"""Isolated exactly balanced sampling for complete recurrent episodes."""

from __future__ import annotations

from typing import Any

import numpy as np

from .recurrent_sac import EpisodeSequenceReplay, RecurrentSequenceBatch


def _concatenate_batches(
    batches: list[RecurrentSequenceBatch],
) -> RecurrentSequenceBatch:
    if not batches:
        raise ValueError("at least one recurrent batch is required")
    array_names = (
        "observations",
        "previous_actions",
        "commanded_actions",
        "executed_actions",
        "rewards",
        "reward_components",
        "terminated",
        "truncated",
        "bootstrap_mask",
        "loss_mask",
        "decision_indices",
    )
    values = {
        name: np.concatenate([getattr(batch, name) for batch in batches], axis=0)
        for name in array_names
    }
    return RecurrentSequenceBatch(
        **values,
        session_ids=tuple(
            session_id for batch in batches for session_id in batch.session_ids
        ),
        scenario_group_ids=tuple(
            group_id
            for batch in batches
            for group_id in batch.scenario_group_ids
        ),
    )


class FactorBalancedEpisodeReplay:
    """Dynamic replay with exactly equal sequence draws from each factor cell."""

    def __init__(
        self,
        factor_keys: tuple[str, ...],
        observation_dim: int,
        action_dim: int,
        *,
        burn_in_steps: int = 4,
        unroll_steps: int = 8,
        expected_episode_steps: int = 50,
        seed: int = 0,
    ) -> None:
        if not factor_keys or len(set(factor_keys)) != len(factor_keys):
            raise ValueError("factor keys must be non-empty and unique")
        self.factor_keys = tuple(factor_keys)
        child_seeds = np.random.SeedSequence(seed).spawn(len(self.factor_keys))
        self._replays = {
            key: EpisodeSequenceReplay(
                observation_dim,
                action_dim,
                burn_in_steps=burn_in_steps,
                unroll_steps=unroll_steps,
                expected_episode_steps=expected_episode_steps,
                seed=int(child_seed.generate_state(1, dtype=np.uint64)[0]),
            )
            for key, child_seed in zip(self.factor_keys, child_seeds, strict=True)
        }
        self._draw_counts = {key: 0 for key in self.factor_keys}

    def add_episode(self, factor_key: str, **episode: Any) -> None:
        if factor_key not in self._replays:
            raise ValueError(f"unknown replay factor: {factor_key}")
        self._replays[factor_key].add_episode(**episode)

    @property
    def episode_counts(self) -> dict[str, int]:
        return {
            key: replay.episode_count for key, replay in self._replays.items()
        }

    def sample(self, per_factor_batch_size: int) -> RecurrentSequenceBatch:
        if per_factor_batch_size <= 0:
            raise ValueError("per-factor batch size must be positive")
        batches = []
        for key in self.factor_keys:
            batch = self._replays[key].sample(per_factor_batch_size)
            batches.append(batch)
            self._draw_counts[key] += per_factor_batch_size
        return _concatenate_batches(batches)

    def audit(self) -> dict[str, Any]:
        episode_counts = self.episode_counts
        draw_values = np.asarray(list(self._draw_counts.values()), dtype=np.int64)
        episode_values = np.asarray(list(episode_counts.values()), dtype=np.int64)
        return {
            "factor_keys": list(self.factor_keys),
            "episode_counts": episode_counts,
            "episode_count_span": int(np.ptp(episode_values)),
            "sequence_draw_counts": dict(self._draw_counts),
            "sequence_draw_count_span": int(np.ptp(draw_values)),
        }


class BalancedEpisodeSequenceReplay(EpisodeSequenceReplay):
    """Cycle episodes and valid starts before either item is reused."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        *,
        expected_episode_count: int,
        burn_in_steps: int = 4,
        unroll_steps: int = 8,
        expected_episode_steps: int = 50,
        seed: int = 0,
    ) -> None:
        if expected_episode_count <= 0:
            raise ValueError("expected episode count must be positive")
        super().__init__(
            observation_dim,
            action_dim,
            burn_in_steps=burn_in_steps,
            unroll_steps=unroll_steps,
            expected_episode_steps=expected_episode_steps,
            seed=seed,
        )
        self.expected_episode_count = int(expected_episode_count)
        self._episode_order = np.empty(0, dtype=np.int64)
        self._episode_cursor = 0
        self._start_orders: list[np.ndarray] = []
        self._start_cursors = np.zeros(self.expected_episode_count, dtype=np.int64)
        self._episode_draw_counts = np.zeros(
            self.expected_episode_count, dtype=np.int64
        )
        self._start_draw_counts: np.ndarray | None = None
        self._sampling_started = False

    def add_episode(self, **kwargs: Any) -> None:
        if self._sampling_started:
            raise RuntimeError("cannot add episodes after balanced sampling starts")
        if self.episode_count >= self.expected_episode_count:
            raise ValueError("balanced replay already has its complete episode set")
        super().add_episode(**kwargs)

    @property
    def valid_start_count(self) -> int:
        return self.expected_episode_steps - self.sequence_steps + 1

    def _initialize_sampling(self) -> None:
        if self.episode_count != self.expected_episode_count:
            raise RuntimeError(
                "balanced sampling requires the complete declared episode set"
            )
        self._sampling_started = True
        self._start_orders = [
            self._rng.permutation(self.valid_start_count).astype(np.int64)
            for _ in range(self.expected_episode_count)
        ]
        self._start_draw_counts = np.zeros(
            (self.expected_episode_count, self.valid_start_count),
            dtype=np.int64,
        )

    def _next_episode(self) -> int:
        if self._episode_cursor >= len(self._episode_order):
            self._episode_order = self._rng.permutation(
                self.expected_episode_count
            ).astype(np.int64)
            self._episode_cursor = 0
        episode_index = int(self._episode_order[self._episode_cursor])
        self._episode_cursor += 1
        return episode_index

    def _next_start(self, episode_index: int) -> int:
        cursor = int(self._start_cursors[episode_index])
        if cursor >= self.valid_start_count:
            self._start_orders[episode_index] = self._rng.permutation(
                self.valid_start_count
            ).astype(np.int64)
            cursor = 0
        start = int(self._start_orders[episode_index][cursor])
        self._start_cursors[episode_index] = cursor + 1
        return start

    def _draw_choices(self, count: int) -> list[tuple[int, int]]:
        if count <= 0:
            raise ValueError("draw count must be positive")
        if not self._sampling_started:
            self._initialize_sampling()
        assert self._start_draw_counts is not None
        choices = []
        for _ in range(count):
            episode_index = self._next_episode()
            start = self._next_start(episode_index)
            self._episode_draw_counts[episode_index] += 1
            self._start_draw_counts[episode_index, start] += 1
            choices.append((episode_index, start))
        return choices

    def sample(self, batch_size: int) -> RecurrentSequenceBatch:
        choices = self._draw_choices(batch_size)
        length = self.sequence_steps
        observations = []
        previous_actions = []
        commanded_actions = []
        executed_actions = []
        rewards = []
        reward_components = []
        terminated = []
        truncated = []
        decision_indices = []
        session_ids = []
        scenario_group_ids = []
        for episode_index, start in choices:
            episode = self._episodes[episode_index]
            stop = start + length
            episode_previous = np.vstack(
                (
                    np.zeros((1, self.action_dim), dtype=np.float32),
                    episode.commanded_actions,
                )
            )
            observations.append(episode.observations[start : stop + 1])
            previous_actions.append(episode_previous[start : stop + 1])
            commanded_actions.append(episode.commanded_actions[start:stop])
            executed_actions.append(episode.executed_actions[start:stop])
            rewards.append(episode.rewards[start:stop])
            reward_components.append(episode.reward_components[start:stop])
            terminated.append(episode.terminated[start:stop])
            truncated.append(episode.truncated[start:stop])
            decision_indices.append(np.arange(start, stop, dtype=np.int64))
            session_ids.append(episode.session_id)
            scenario_group_ids.append(episode.scenario_group_id)

        terminated_array = np.stack(terminated)
        loss_mask = np.zeros((batch_size, length), dtype=bool)
        loss_mask[:, self.burn_in_steps :] = True
        return RecurrentSequenceBatch(
            observations=np.stack(observations),
            previous_actions=np.stack(previous_actions),
            commanded_actions=np.stack(commanded_actions),
            executed_actions=np.stack(executed_actions),
            rewards=np.stack(rewards),
            reward_components=np.stack(reward_components),
            terminated=terminated_array,
            truncated=np.stack(truncated),
            bootstrap_mask=(~terminated_array).astype(np.float32),
            loss_mask=loss_mask,
            decision_indices=np.stack(decision_indices),
            session_ids=tuple(session_ids),
            scenario_group_ids=tuple(scenario_group_ids),
        )

    def sampling_audit(self) -> dict[str, Any]:
        start_counts = (
            np.zeros(
                (self.expected_episode_count, self.valid_start_count),
                dtype=np.int64,
            )
            if self._start_draw_counts is None
            else self._start_draw_counts
        )
        per_episode_start_spans = np.ptp(start_counts, axis=1)
        return {
            "sampling_started": bool(self._sampling_started),
            "total_draw_count": int(np.sum(self._episode_draw_counts)),
            "episode_draw_counts": self._episode_draw_counts.tolist(),
            "episode_draw_count_min": int(np.min(self._episode_draw_counts)),
            "episode_draw_count_max": int(np.max(self._episode_draw_counts)),
            "episode_draw_count_span": int(np.ptp(self._episode_draw_counts)),
            "valid_start_count": self.valid_start_count,
            "maximum_within_episode_start_count_span": int(
                np.max(per_episode_start_spans)
            ),
            "start_draw_counts": start_counts.tolist(),
        }
