"""Delayed-feasibility A whose gaze input uses the approved causal processor."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .delayed_feasible_gaze_task_first_sac import (
    DeviceDelayedFeasibleGazeTaskFirstSAC,
)
from .gaze_processor_task_first_sac import CausalGazeProcessor, _split_observation
from .recurrent_sac import RecurrentTwinCritic


class ProcessedGazeRecurrentTwinCritic(nn.Module):
    """New twin Critic with no path from raw gaze around the causal processor."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        head_dim: int,
    ) -> None:
        super().__init__()
        self.processor = CausalGazeProcessor()
        self.core = RecurrentTwinCritic(
            13,
            1,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )

    def processed_observations(self, observations: torch.Tensor) -> torch.Tensor:
        gaze, mechanical = _split_observation(observations)
        return torch.cat((mechanical, self.processor(gaze)), dim=-1)

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.core(
            self.processed_observations(observations),
            previous_actions,
            actions,
        )


class DeviceProcessedDelayedFeasibleGazeTaskFirstSAC(
    DeviceDelayedFeasibleGazeTaskFirstSAC
):
    """The approved delayed-feasibility learner with processed gaze only."""

    def __init__(
        self,
        *args: Any,
        learning_rate: float = 3e-4,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, learning_rate=learning_rate, **kwargs)
        self.delayed_feasibility_critics = ProcessedGazeRecurrentTwinCritic(
            hidden_dim=self.delayed_hidden_dim,
            head_dim=self.delayed_hidden_dim,
        ).to(self.device)
        self.delayed_optimizer = torch.optim.Adam(
            self.delayed_feasibility_critics.parameters(),
            lr=learning_rate,
        )
        self.delayed_update_count = 0

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["delayed_feasibility"]["gaze_input"] = (
            "causal_0p50s_trailing_median_excess_above_0p35"
        )
        state["delayed_feasibility"]["raw_gaze_bypass"] = False
        return state

