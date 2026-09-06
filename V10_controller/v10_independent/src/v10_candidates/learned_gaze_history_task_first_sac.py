"""Learned gaze-history value adapter on the frozen condition-B controller."""

from __future__ import annotations

import copy
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .continuous_task_first_sac import (
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSACUpdate,
    MODE_TO_INDEX,
    TaskMode,
    _critic_last_values,
)
from .device_continuous_task_first_sac import (
    DeviceContinuousTaskFirstSAC,
    resolve_torch_device,
)
from .gaze_processor_task_first_sac import (
    CausalGazeProcessor,
    DEFAULT_GAZE_WINDOW_STEPS,
    DEFAULT_MILD_GAZE_THRESHOLD,
    MECHANICAL_OBSERVATION_DIM,
    MULTIMODAL_OBSERVATION_DIM,
    _split_observation,
)
from .recurrent_sac import (
    RecurrentGaussianActor,
    RecurrentQCritic,
    RecurrentTwinCritic,
)


class FrozenMechanicalActor(nn.Module):
    """Expose B's Actor through A's 13-D observation contract."""

    def __init__(self, state: dict[str, torch.Tensor], *, hidden_dim: int) -> None:
        super().__init__()
        self.core = RecurrentGaussianActor(
            MECHANICAL_OBSERVATION_DIM, 1, hidden_dim=hidden_dim, head_dim=hidden_dim
        )
        self.core.load_state_dict(state, strict=True)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _mechanical(observations: torch.Tensor) -> torch.Tensor:
        return _split_observation(observations)[1]

    def distribution_parameters(self, observations, previous_actions, hidden=None):
        return self.core.distribution_parameters(
            self._mechanical(observations), previous_actions, hidden
        )

    def sample(self, observations, previous_actions, hidden=None):
        return self.core.sample(self._mechanical(observations), previous_actions, hidden)

    def deterministic(self, observations, previous_actions, hidden=None):
        return self.core.deterministic(
            self._mechanical(observations), previous_actions, hidden
        )


class FrozenMechanicalTwinCritic(nn.Module):
    """Expose B's tracking Critics without allowing gaze to change feasibility."""

    def __init__(self, state: dict[str, torch.Tensor], *, hidden_dim: int) -> None:
        super().__init__()
        self.core = RecurrentTwinCritic(
            MECHANICAL_OBSERVATION_DIM,
            1,
            hidden_dim=hidden_dim,
            head_dim=hidden_dim,
        )
        self.core.load_state_dict(state, strict=True)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, observations, previous_actions, actions):
        mechanical = _split_observation(observations)[1]
        return self.core(mechanical, previous_actions, actions)


class GazeHistoryAdvantageAdapter(nn.Module):
    """Causal, normal-zero and action-centred gaze-history value correction."""

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        gaze_window_steps: int = DEFAULT_GAZE_WINDOW_STEPS,
        gaze_mild_threshold: float = DEFAULT_MILD_GAZE_THRESHOLD,
        maximum_value_correction: float = 1.0,
    ) -> None:
        super().__init__()
        if maximum_value_correction <= 0.0:
            raise ValueError("maximum value correction must be positive")
        self.processor = CausalGazeProcessor(
            window_steps=gaze_window_steps,
            mild_threshold=gaze_mild_threshold,
        )
        self.maximum_value_correction = float(maximum_value_correction)
        # processed gaze + the 12 B mechanics + previous requested action
        self.recurrent = nn.GRU(
            input_size=1 + MECHANICAL_OBSERVATION_DIM + 1,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # A starts as the exact B controller. Earlier layers can begin learning
        # after the zero output layer receives its first gradient.
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        gaze, mechanical = _split_observation(observations)
        processed = self.processor(gaze)
        encoded, _ = self.recurrent(
            torch.cat((processed, mechanical, previous_actions), dim=-1)
        )
        proposed = self.value(torch.cat((encoded, actions), dim=-1))
        reference = self.value(torch.cat((encoded, torch.zeros_like(actions)), dim=-1))
        action_centred = proposed - reference
        # A correction is possible only after an approved non-normal gaze value
        # has appeared in the causal history. This is a sensing boundary, not an
        # action rule: sign, magnitude and time course remain learned.
        history_has_gaze = (
            torch.cummax(processed, dim=1).values > 0.0
        ).to(dtype=observations.dtype)
        return (
            history_has_gaze
            * self.maximum_value_correction
            * torch.tanh(action_centred)
        )


class GazeHistoryQCritic(nn.Module):
    def __init__(
        self,
        base_state: dict[str, torch.Tensor],
        *,
        hidden_dim: int,
        adapter_hidden_dim: int,
        gaze_window_steps: int,
        gaze_mild_threshold: float,
    ) -> None:
        super().__init__()
        self.base = RecurrentQCritic(
            MECHANICAL_OBSERVATION_DIM,
            1,
            hidden_dim=hidden_dim,
            head_dim=hidden_dim,
        )
        self.base.load_state_dict(base_state, strict=True)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.adapter = GazeHistoryAdvantageAdapter(
            hidden_dim=adapter_hidden_dim,
            gaze_window_steps=gaze_window_steps,
            gaze_mild_threshold=gaze_mild_threshold,
        )

    def forward(self, observations, previous_actions, actions, hidden=None):
        if hidden is not None:
            raise ValueError("the gaze-history adapter uses the supplied ordered history")
        mechanical = _split_observation(observations)[1]
        base_values, _ = self.base(mechanical, previous_actions, actions)
        correction = self.adapter(observations, previous_actions, actions)
        return base_values + correction, None


def _one_critic_state(
    twin_state: dict[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
    stem = f"{prefix}."
    result = {
        name.removeprefix(stem): value
        for name, value in twin_state.items()
        if name.startswith(stem)
    }
    if not result:
        raise ValueError(f"B twin Critic is missing {prefix}")
    return result


class GazeHistoryTwinCritic(nn.Module):
    def __init__(
        self,
        base_state: dict[str, torch.Tensor],
        *,
        hidden_dim: int,
        adapter_hidden_dim: int,
        gaze_window_steps: int,
        gaze_mild_threshold: float,
    ) -> None:
        super().__init__()
        kwargs = {
            "hidden_dim": hidden_dim,
            "adapter_hidden_dim": adapter_hidden_dim,
            "gaze_window_steps": gaze_window_steps,
            "gaze_mild_threshold": gaze_mild_threshold,
        }
        self.first = GazeHistoryQCritic(
            _one_critic_state(base_state, "first"), **kwargs
        )
        self.second = GazeHistoryQCritic(
            _one_critic_state(base_state, "second"), **kwargs
        )

    def forward(self, observations, previous_actions, actions):
        first, _ = self.first(observations, previous_actions, actions)
        second, _ = self.second(observations, previous_actions, actions)
        return first, second

    def adapter_parameters(self) -> Iterable[nn.Parameter]:
        return (*self.first.adapter.parameters(), *self.second.adapter.parameters())

    def base_state_dict(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for prefix, critic in (("first", self.first), ("second", self.second)):
            result.update(
                {f"{prefix}.{name}": value for name, value in critic.base.state_dict().items()}
            )
        return result


class DeviceLearnedGazeHistoryTaskFirstSAC(DeviceContinuousTaskFirstSAC):
    """Frozen B plus a learned, delayed-return therapeutic gaze adapter."""

    def __init__(
        self,
        *,
        base_training_state: dict[str, Any],
        action_contract: Any,
        seed: int,
        gamma: float,
        learning_rate: float = 3e-4,
        tau: float = 0.005,
        hidden_dim: int = 48,
        adapter_hidden_dim: int = 32,
        device: str = "cuda",
        gaze_window_steps: int = DEFAULT_GAZE_WINDOW_STEPS,
        gaze_mild_threshold: float = DEFAULT_MILD_GAZE_THRESHOLD,
    ) -> None:
        super().__init__(
            MULTIMODAL_OBSERVATION_DIM,
            action_contract=action_contract,
            seed=seed,
            gamma=gamma,
            learning_rate=learning_rate,
            tau=tau,
            initial_alpha=0.2,
            target_entropy=-1.0,
            hidden_dim=hidden_dim,
            device=device,
        )
        self.device = resolve_torch_device(device)
        self.adapter_hidden_dim = int(adapter_hidden_dim)
        self.gaze_window_steps = int(gaze_window_steps)
        self.gaze_mild_threshold = float(gaze_mild_threshold)
        self.actor = FrozenMechanicalActor(
            base_training_state["actor"], hidden_dim=hidden_dim
        )
        self.tracking_critics = FrozenMechanicalTwinCritic(
            base_training_state["tracking_critics"], hidden_dim=hidden_dim
        )
        self.target_tracking_critics = FrozenMechanicalTwinCritic(
            base_training_state["target_tracking_critics"], hidden_dim=hidden_dim
        )
        therapy_kwargs = {
            "hidden_dim": hidden_dim,
            "adapter_hidden_dim": adapter_hidden_dim,
            "gaze_window_steps": gaze_window_steps,
            "gaze_mild_threshold": gaze_mild_threshold,
        }
        self.therapeutic_critics = GazeHistoryTwinCritic(
            base_training_state["therapeutic_critics"], **therapy_kwargs
        )
        self.target_therapeutic_critics = GazeHistoryTwinCritic(
            base_training_state["target_therapeutic_critics"], **therapy_kwargs
        )
        # Replace the parent's now-unused 13-D modules so no hidden trainable
        # parameter survives outside the approved adapter path.
        self.networks = nn.ModuleDict(
            {
                "actor": self.actor,
                "tracking_critics": self.tracking_critics,
                "therapeutic_critics": self.therapeutic_critics,
            }
        )
        self.networks.to(self.device)
        self.target_tracking_critics.to(self.device)
        self.target_therapeutic_critics.to(self.device)
        for parameter in self.target_therapeutic_critics.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():
            self.log_alpha.copy_(base_training_state["log_alpha"].to(self.device))
        self.log_alpha.requires_grad_(False)
        self.therapeutic_optimizer = torch.optim.Adam(
            self.therapeutic_critics.adapter_parameters(), lr=learning_rate
        )
        self.update_count = 0

    def update(self, batch: ContinuousTaskFirstBatch) -> ContinuousTaskFirstSACUpdate:
        data = batch.tensors(self.device)
        tracking_first, tracking_second = _critic_last_values(
            self.tracking_critics,
            data["observations"],
            data["previous_actions"],
            data["valid"],
            data["actions"],
        )
        tracking_prediction = torch.maximum(tracking_first, tracking_second)
        tracking_target = data["tracking_signed_margins"]
        tracking_loss = 0.5 * (
            F.smooth_l1_loss(tracking_first, tracking_target)
            + F.smooth_l1_loss(tracking_second, tracking_target)
        )

        with torch.no_grad():
            next_action, next_log_probability, target_actor_path = self._target_next_path(data)
            target_first, target_second = _critic_last_values(
                self.target_therapeutic_critics,
                data["next_observations"],
                data["next_previous_actions"],
                data["next_valid"],
                next_action,
            )
            target_value = torch.minimum(target_first, target_second)
            target_value = target_value - self.alpha.detach() * next_log_probability
            therapeutic_target = data["therapeutic_rewards"] + self.gamma * (
                1.0 - data["terminated"]
            ) * target_value

        therapeutic_first, therapeutic_second = _critic_last_values(
            self.therapeutic_critics,
            data["observations"],
            data["previous_actions"],
            data["valid"],
            data["actions"],
        )
        therapeutic_loss = 0.5 * (
            F.smooth_l1_loss(therapeutic_first, therapeutic_target)
            + F.smooth_l1_loss(therapeutic_second, therapeutic_target)
        )
        self.therapeutic_optimizer.zero_grad(set_to_none=True)
        therapeutic_loss.backward()
        nn.utils.clip_grad_norm_(
            tuple(self.therapeutic_critics.adapter_parameters()), 10.0
        )
        self.therapeutic_optimizer.step()

        with torch.no_grad():
            online = tuple(self.therapeutic_critics.adapter_parameters())
            target = tuple(self.target_therapeutic_critics.adapter_parameters())
            for source, destination in zip(online, target, strict=True):
                destination.mul_(1.0 - self.tau).add_(source, alpha=self.tau)
        self.update_count += 1

        therapeutic_prediction = torch.minimum(
            therapeutic_first.detach(), therapeutic_second.detach()
        )
        actor_action, _ = self._actor_action(
            data["observations"],
            data["previous_actions"],
            data["valid"],
            deterministic=True,
        )
        actor_tracking_first, actor_tracking_second = _critic_last_values(
            self.tracking_critics,
            data["observations"],
            data["previous_actions"],
            data["valid"],
            actor_action,
        )
        actor_mask = (
            (data["modes"] == MODE_TO_INDEX[TaskMode.THERAPY])
            & (torch.maximum(actor_tracking_first, actor_tracking_second) <= 0.0)
        )
        zero = therapeutic_loss.detach() * 0.0
        values = (
            tracking_loss,
            therapeutic_loss,
            therapeutic_target,
            therapeutic_prediction,
        )
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for parameter in self.therapeutic_critics.adapter_parameters()
        )
        return ContinuousTaskFirstSACUpdate(
            tracking_critic_loss=float(tracking_loss.detach()),
            therapeutic_critic_loss=float(therapeutic_loss.detach()),
            actor_loss=float(zero),
            alpha_loss=float(zero),
            alpha=float(self.alpha.detach()),
            entropy=0.0,
            actor_update_applied=False,
            alpha_update_applied=False,
            current_feasible_actor_fraction=float(actor_mask.float().mean()),
            target_actor_path_fraction=float(target_actor_path.float().mean()),
            tracking_prediction_mean=float(tracking_prediction.mean()),
            tracking_target_mean=float(tracking_target.mean()),
            tracking_td_absolute_mean=float(
                torch.mean(torch.abs(tracking_prediction - tracking_target))
            ),
            therapeutic_prediction_mean=float(therapeutic_prediction.mean()),
            therapeutic_target_mean=float(therapeutic_target.mean()),
            therapeutic_td_absolute_mean=float(
                torch.mean(torch.abs(therapeutic_prediction - therapeutic_target))
            ),
            tracking_twin_gap_mean=float(
                torch.mean(torch.abs(tracking_first - tracking_second))
            ),
            therapeutic_twin_gap_mean=float(
                torch.mean(torch.abs(therapeutic_first.detach() - therapeutic_second.detach()))
            ),
            all_finite=bool(all_finite),
        )

    def load_inference_state(self, state: dict[str, Any]) -> None:
        self.therapeutic_critics.load_state_dict(state["therapeutic_critics"], strict=True)
        self.actor.eval()
        self.tracking_critics.eval()
        self.therapeutic_critics.eval()

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": copy.deepcopy(self.actor.state_dict()),
            "tracking_critics": copy.deepcopy(self.tracking_critics.state_dict()),
            "therapeutic_critics": copy.deepcopy(self.therapeutic_critics.state_dict()),
            "target_tracking_critics": copy.deepcopy(
                self.target_tracking_critics.state_dict()
            ),
            "target_therapeutic_critics": copy.deepcopy(
                self.target_therapeutic_critics.state_dict()
            ),
            "therapeutic_optimizer": self.therapeutic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "update_count": self.update_count,
            "gamma": self.gamma,
            "tau": self.tau,
            "adapter": {
                "type": "causal_normal_zero_action_centred_therapeutic_value",
                "history_steps": 40,
                "gaze_window_steps": self.gaze_window_steps,
                "mild_threshold": self.gaze_mild_threshold,
                "hidden_dim": self.adapter_hidden_dim,
            },
        }

    def frozen_base_states(self) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "actor": copy.deepcopy(self.actor.core.state_dict()),
            "tracking_critics": copy.deepcopy(self.tracking_critics.core.state_dict()),
            "target_tracking_critics": copy.deepcopy(
                self.target_tracking_critics.core.state_dict()
            ),
            "therapeutic_critics": copy.deepcopy(
                self.therapeutic_critics.base_state_dict()
            ),
            "target_therapeutic_critics": copy.deepcopy(
                self.target_therapeutic_critics.base_state_dict()
            ),
        }
