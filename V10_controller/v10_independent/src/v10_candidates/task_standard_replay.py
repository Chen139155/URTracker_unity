"""Recurrent replay carrying the fixed 20 mm task-standard cost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .recurrent_sac import EpisodeSequenceReplay, RecurrentSequenceBatch


@dataclass(frozen=True)
class TaskStandardSequenceBatch(RecurrentSequenceBatch):
    tracking_violation_fractions: np.ndarray
    tracking_sample_counts: np.ndarray

    def tensors(self, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        tensors = super().tensors(device)
        tensors["tracking_violation_fractions"] = torch.as_tensor(
            self.tracking_violation_fractions, dtype=torch.float32, device=device
        )
        tensors["tracking_sample_counts"] = torch.as_tensor(
            self.tracking_sample_counts, dtype=torch.int64, device=device
        )
        return tensors


class TaskStandardEpisodeSequenceReplay(EpisodeSequenceReplay):
    """Episode replay with error divided by the fixed task tolerance."""

    def __init__(
        self,
        *args: Any,
        trajectory_tolerance_m: float = 0.020,
        expected_physical_steps_per_decision: int = 25,
        **kwargs: Any,
    ) -> None:
        if not np.isfinite(trajectory_tolerance_m) or trajectory_tolerance_m <= 0.0:
            raise ValueError("trajectory tolerance must be finite and positive")
        super().__init__(*args, **kwargs)
        self.trajectory_tolerance_m = float(trajectory_tolerance_m)
        if expected_physical_steps_per_decision <= 0:
            raise ValueError("expected physical steps must be positive")
        self.expected_physical_steps_per_decision = int(
            expected_physical_steps_per_decision
        )
        self._tracking_violation_fractions: dict[str, np.ndarray] = {}
        self._tracking_sample_counts: dict[str, np.ndarray] = {}

    def add_episode(
        self,
        *,
        tracking_violation_counts: np.ndarray,
        tracking_sample_counts: np.ndarray,
        **kwargs: Any,
    ) -> None:
        session_id = str(kwargs.get("session_id", ""))
        violations = np.asarray(tracking_violation_counts, dtype=np.int64)
        counts = np.asarray(tracking_sample_counts, dtype=np.int64)
        if violations.shape != (self.expected_episode_steps,):
            raise ValueError(
                "tracking_violation_counts must have shape "
                f"{(self.expected_episode_steps,)}"
            )
        if counts.shape != violations.shape or np.any(
            counts != self.expected_physical_steps_per_decision
        ):
            raise ValueError(
                "every tracking mean must contain the expected physical sample count"
            )
        if np.any(violations < 0) or np.any(violations > counts):
            raise ValueError("tracking violations must lie within the sample count")
        super().add_episode(**kwargs)
        self._tracking_violation_fractions[session_id] = (
            violations.astype(np.float64) / counts
        )
        self._tracking_sample_counts[session_id] = counts.copy()

    def sample(self, batch_size: int) -> TaskStandardSequenceBatch:
        base = super().sample(batch_size)
        ratios = np.stack(
            [
                self._tracking_violation_fractions[session_id][indices]
                for session_id, indices in zip(
                    base.session_ids, base.decision_indices, strict=True
                )
            ]
        )
        counts = np.stack(
            [
                self._tracking_sample_counts[session_id][indices]
                for session_id, indices in zip(
                    base.session_ids, base.decision_indices, strict=True
                )
            ]
        )
        return TaskStandardSequenceBatch(
            observations=base.observations,
            previous_actions=base.previous_actions,
            commanded_actions=base.commanded_actions,
            executed_actions=base.executed_actions,
            rewards=base.rewards,
            reward_components=base.reward_components,
            terminated=base.terminated,
            truncated=base.truncated,
            bootstrap_mask=base.bootstrap_mask,
            loss_mask=base.loss_mask,
            decision_indices=base.decision_indices,
            session_ids=base.session_ids,
            scenario_group_ids=base.scenario_group_ids,
            tracking_violation_fractions=ratios,
            tracking_sample_counts=counts,
        )
