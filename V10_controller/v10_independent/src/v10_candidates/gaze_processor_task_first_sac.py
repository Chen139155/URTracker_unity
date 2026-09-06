"""Condition-A gaze input extension of the retained mechanical policy B."""

from __future__ import annotations

import copy
from typing import Any, Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .device_continuous_task_first_sac import (
    DeviceContinuousTaskFirstSAC,
    _move_optimizer_state,
)
from .recurrent_sac import (
    RecurrentGaussianActor,
    RecurrentQCritic,
    RecurrentTwinCritic,
)


GAZE_OBSERVATION_INDEX = 0
MECHANICAL_OBSERVATION_DIM = 12
MULTIMODAL_OBSERVATION_DIM = 13
DEFAULT_GAZE_WINDOW_STEPS = 5
DEFAULT_MILD_GAZE_THRESHOLD = 0.35


class CausalGazeProcessor(nn.Module):
    """Return sustained gaze loss above the approved normal-gaze boundary.

    The five-sample trailing median is the 10 Hz representation of the active
    0.50 s gaze classification window.  Left padding is normal gaze, so no
    future sample can influence the current feature.  Every history whose
    trailing median remains in the approved normal range maps exactly to zero.
    """

    def __init__(
        self,
        *,
        window_steps: int = DEFAULT_GAZE_WINDOW_STEPS,
        mild_threshold: float = DEFAULT_MILD_GAZE_THRESHOLD,
    ) -> None:
        super().__init__()
        if int(window_steps) <= 0:
            raise ValueError("gaze window must contain at least one decision")
        if not 0.0 < float(mild_threshold):
            raise ValueError("mild gaze threshold must be positive")
        self.window_steps = int(window_steps)
        self.mild_threshold = float(mild_threshold)

    def forward(self, gaze: torch.Tensor) -> torch.Tensor:
        if gaze.ndim != 3 or gaze.shape[-1] != 1:
            raise ValueError("gaze input must have shape [batch, time, 1]")
        values = gaze.transpose(1, 2)
        padded = F.pad(values, (self.window_steps - 1, 0), value=0.0)
        windows = padded.unfold(-1, self.window_steps, 1)
        trailing_median = windows.median(dim=-1).values.transpose(1, 2)
        return torch.relu(trailing_median - self.mild_threshold)


def _split_observation(observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if observations.ndim != 3 or observations.shape[-1] != MULTIMODAL_OBSERVATION_DIM:
        raise ValueError("condition A requires a 13-dimensional observation history")
    gaze = observations[..., GAZE_OBSERVATION_INDEX : GAZE_OBSERVATION_INDEX + 1]
    mechanical = observations[..., GAZE_OBSERVATION_INDEX + 1 :]
    return gaze, mechanical


def _extend_recurrent_input(
    target: nn.Module,
    source_state: dict[str, torch.Tensor],
) -> None:
    """Copy B exactly and insert one zero gaze column before action history."""

    target_state = target.state_dict()
    for name, source in source_state.items():
        if name != "recurrent.weight_ih_l0":
            if name not in target_state or target_state[name].shape != source.shape:
                raise ValueError(f"incompatible B parameter: {name}")
            target_state[name] = source.detach().clone()
            continue
        expanded = target_state[name].detach().clone()
        if source.shape[1] != MECHANICAL_OBSERVATION_DIM + 1:
            raise ValueError("B recurrent input is not 12 mechanics plus one action")
        if expanded.shape[1] != MULTIMODAL_OBSERVATION_DIM + 1:
            raise ValueError("A recurrent input is not 13 observations plus one action")
        expanded.zero_()
        expanded[:, :MECHANICAL_OBSERVATION_DIM] = source[
            :, :MECHANICAL_OBSERVATION_DIM
        ]
        expanded[:, -1] = source[:, -1]
        target_state[name] = expanded
    target.load_state_dict(target_state, strict=True)


def _gaze_column_gradient(gradient: torch.Tensor) -> torch.Tensor:
    masked = torch.zeros_like(gradient)
    masked[:, MECHANICAL_OBSERVATION_DIM] = gradient[
        :, MECHANICAL_OBSERVATION_DIM
    ]
    return masked


class GazeInputActor(nn.Module):
    """B Actor with one processed-gaze input column and no output residual."""

    def __init__(
        self,
        base_state: dict[str, torch.Tensor],
        *,
        hidden_dim: int = 48,
        head_dim: int = 48,
        gaze_window_steps: int = DEFAULT_GAZE_WINDOW_STEPS,
        gaze_mild_threshold: float = DEFAULT_MILD_GAZE_THRESHOLD,
    ) -> None:
        super().__init__()
        self.observation_dim = MULTIMODAL_OBSERVATION_DIM
        self.action_dim = 1
        self.hidden_dim = int(hidden_dim)
        self.gaze_processor = CausalGazeProcessor(
            window_steps=gaze_window_steps,
            mild_threshold=gaze_mild_threshold,
        )
        self.core = RecurrentGaussianActor(
            MULTIMODAL_OBSERVATION_DIM,
            self.action_dim,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )
        _extend_recurrent_input(self.core, base_state)
        self._freeze_except_gaze_column()

    @property
    def gaze_input_parameter(self) -> nn.Parameter:
        return self.core.recurrent.weight_ih_l0

    def _freeze_except_gaze_column(self) -> None:
        for parameter in self.core.parameters():
            parameter.requires_grad_(parameter is self.gaze_input_parameter)
        if not hasattr(self, "_gaze_hook"):
            self._gaze_hook = self.gaze_input_parameter.register_hook(
                _gaze_column_gradient
            )

    def _processed_observation(self, observations: torch.Tensor) -> torch.Tensor:
        gaze, mechanical = _split_observation(observations)
        return torch.cat((mechanical, self.gaze_processor(gaze)), dim=-1)

    def distribution_parameters(self, observations, previous_actions, hidden=None):
        return self.core.distribution_parameters(
            self._processed_observation(observations), previous_actions, hidden
        )

    def sample(self, observations, previous_actions, hidden=None):
        return self.core.sample(
            self._processed_observation(observations), previous_actions, hidden
        )

    def deterministic(self, observations, previous_actions, hidden=None):
        return self.core.deterministic(
            self._processed_observation(observations), previous_actions, hidden
        )


class GazeInputQCritic(nn.Module):
    """B Critic with one processed-gaze input column and unchanged value head."""

    def __init__(
        self,
        base_state: dict[str, torch.Tensor],
        *,
        hidden_dim: int = 48,
        head_dim: int = 48,
        gaze_window_steps: int = DEFAULT_GAZE_WINDOW_STEPS,
        gaze_mild_threshold: float = DEFAULT_MILD_GAZE_THRESHOLD,
    ) -> None:
        super().__init__()
        self.gaze_processor = CausalGazeProcessor(
            window_steps=gaze_window_steps,
            mild_threshold=gaze_mild_threshold,
        )
        self.core = RecurrentQCritic(
            MULTIMODAL_OBSERVATION_DIM,
            1,
            hidden_dim=hidden_dim,
            head_dim=head_dim,
        )
        _extend_recurrent_input(self.core, base_state)
        self._freeze_except_gaze_column()

    @property
    def gaze_input_parameter(self) -> nn.Parameter:
        return self.core.recurrent.weight_ih_l0

    def _freeze_except_gaze_column(self) -> None:
        for parameter in self.core.parameters():
            parameter.requires_grad_(parameter is self.gaze_input_parameter)
        if not hasattr(self, "_gaze_hook"):
            self._gaze_hook = self.gaze_input_parameter.register_hook(
                _gaze_column_gradient
            )

    def forward(self, observations, previous_actions, actions, hidden=None):
        gaze, mechanical = _split_observation(observations)
        processed = torch.cat((mechanical, self.gaze_processor(gaze)), dim=-1)
        return self.core(processed, previous_actions, actions, hidden)


class GazeInputTwinCritic(nn.Module):
    def __init__(
        self,
        base_state: dict[str, torch.Tensor],
        *,
        hidden_dim: int = 48,
        head_dim: int = 48,
        gaze_window_steps: int = DEFAULT_GAZE_WINDOW_STEPS,
        gaze_mild_threshold: float = DEFAULT_MILD_GAZE_THRESHOLD,
    ) -> None:
        super().__init__()
        self.first = GazeInputQCritic(
            _one_critic_state(base_state, "first"),
            hidden_dim=hidden_dim,
            head_dim=head_dim,
            gaze_window_steps=gaze_window_steps,
            gaze_mild_threshold=gaze_mild_threshold,
        )
        self.second = GazeInputQCritic(
            _one_critic_state(base_state, "second"),
            hidden_dim=hidden_dim,
            head_dim=head_dim,
            gaze_window_steps=gaze_window_steps,
            gaze_mild_threshold=gaze_mild_threshold,
        )

    def forward(self, observations, previous_actions, actions):
        first, _ = self.first(observations, previous_actions, actions)
        second, _ = self.second(observations, previous_actions, actions)
        return first, second

    def gaze_parameters(self) -> Iterable[nn.Parameter]:
        return (self.first.gaze_input_parameter, self.second.gaze_input_parameter)

    def freeze_except_gaze_columns(self) -> None:
        self.first._freeze_except_gaze_column()
        self.second._freeze_except_gaze_column()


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


class GazeInputNetworks(nn.Module):
    def __init__(
        self,
        base_training_state: dict[str, Any],
        *,
        hidden_dim: int = 48,
        head_dim: int = 48,
        gaze_window_steps: int = DEFAULT_GAZE_WINDOW_STEPS,
        gaze_mild_threshold: float = DEFAULT_MILD_GAZE_THRESHOLD,
    ) -> None:
        super().__init__()
        kwargs = {
            "hidden_dim": hidden_dim,
            "head_dim": head_dim,
            "gaze_window_steps": gaze_window_steps,
            "gaze_mild_threshold": gaze_mild_threshold,
        }
        self.actor = GazeInputActor(base_training_state["actor"], **kwargs)
        self.tracking_critics = GazeInputTwinCritic(
            base_training_state["tracking_critics"], **kwargs
        )
        self.therapeutic_critics = GazeInputTwinCritic(
            base_training_state["therapeutic_critics"], **kwargs
        )


class DeviceGazeProcessorTaskFirstSAC(DeviceContinuousTaskFirstSAC):
    """Condition A: B's controller plus trainable processed-gaze input columns."""

    def __init__(
        self,
        *,
        base_training_state: dict[str, Any],
        action_contract: Any,
        seed: int,
        gamma: float,
        learning_rate: float = 3e-4,
        tau: float = 0.005,
        target_entropy: float = -1.0,
        hidden_dim: int = 48,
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
            target_entropy=target_entropy,
            hidden_dim=hidden_dim,
            device=device,
        )
        self.gaze_window_steps = int(gaze_window_steps)
        self.gaze_mild_threshold = float(gaze_mild_threshold)
        self.networks = GazeInputNetworks(
            base_training_state,
            hidden_dim=hidden_dim,
            head_dim=hidden_dim,
            gaze_window_steps=self.gaze_window_steps,
            gaze_mild_threshold=self.gaze_mild_threshold,
        )
        self.actor = self.networks.actor
        self.tracking_critics = self.networks.tracking_critics
        self.therapeutic_critics = self.networks.therapeutic_critics
        self.target_tracking_critics = GazeInputTwinCritic(
            base_training_state["target_tracking_critics"],
            hidden_dim=hidden_dim,
            head_dim=hidden_dim,
            gaze_window_steps=self.gaze_window_steps,
            gaze_mild_threshold=self.gaze_mild_threshold,
        )
        self.target_therapeutic_critics = GazeInputTwinCritic(
            base_training_state["target_therapeutic_critics"],
            hidden_dim=hidden_dim,
            head_dim=hidden_dim,
            gaze_window_steps=self.gaze_window_steps,
            gaze_mild_threshold=self.gaze_mild_threshold,
        )
        self._frozen_target_tracking_core = self._snapshot_twin_core(
            self.target_tracking_critics
        )
        self._frozen_target_therapeutic_core = self._snapshot_twin_core(
            self.target_therapeutic_critics
        )
        self.networks.to(self.device)
        self.target_tracking_critics.to(self.device)
        self.target_therapeutic_critics.to(self.device)
        for target in (self.target_tracking_critics, self.target_therapeutic_critics):
            target.eval()
            for parameter in target.parameters():
                parameter.requires_grad_(False)
        with torch.no_grad():
            self.log_alpha.copy_(base_training_state["log_alpha"].to(self.device))
        self.actor_optimizer = torch.optim.Adam(
            (self.actor.gaze_input_parameter,), lr=learning_rate
        )
        self.tracking_optimizer = torch.optim.Adam(
            self.tracking_critics.gaze_parameters(), lr=learning_rate
        )
        self.therapeutic_optimizer = torch.optim.Adam(
            self.therapeutic_critics.gaze_parameters(), lr=learning_rate
        )
        self.alpha_optimizer = torch.optim.Adam((self.log_alpha,), lr=0.0)
        self.update_count = 0

    def _restore_trainable_boundaries(self) -> None:
        self.actor._freeze_except_gaze_column()
        self.tracking_critics.freeze_except_gaze_columns()
        self.therapeutic_critics.freeze_except_gaze_columns()

    @staticmethod
    def _snapshot_twin_core(module: GazeInputTwinCritic) -> dict[str, Any]:
        return {
            "first": copy.deepcopy(module.first.core.state_dict()),
            "second": copy.deepcopy(module.second.core.state_dict()),
        }

    @staticmethod
    def _restore_twin_core_except_gaze(
        module: GazeInputTwinCritic, state: dict[str, Any]
    ) -> None:
        with torch.no_grad():
            for name, critic in (("first", module.first), ("second", module.second)):
                gaze_column = critic.gaze_input_parameter[
                    :, MECHANICAL_OBSERVATION_DIM
                ].detach().clone()
                critic.core.load_state_dict(state[name])
                critic.gaze_input_parameter[
                    :, MECHANICAL_OBSERVATION_DIM
                ].copy_(gaze_column)

    def _restore_target_mechanical_bases(self) -> None:
        self._restore_twin_core_except_gaze(
            self.target_tracking_critics, self._frozen_target_tracking_core
        )
        self._restore_twin_core_except_gaze(
            self.target_therapeutic_critics, self._frozen_target_therapeutic_core
        )

    def update(self, batch: Any):
        self._restore_trainable_boundaries()
        result = super().update(batch)
        self._restore_target_mechanical_bases()
        self._restore_trainable_boundaries()
        return result

    def load_training_state(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.tracking_critics.load_state_dict(state["tracking_critics"])
        self.therapeutic_critics.load_state_dict(state["therapeutic_critics"])
        self.target_tracking_critics.load_state_dict(state["target_tracking_critics"])
        self.target_therapeutic_critics.load_state_dict(
            state["target_therapeutic_critics"]
        )
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.tracking_optimizer.load_state_dict(state["tracking_optimizer"])
        self.therapeutic_optimizer.load_state_dict(state["therapeutic_optimizer"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        for optimizer in (
            self.actor_optimizer,
            self.tracking_optimizer,
            self.therapeutic_optimizer,
            self.alpha_optimizer,
        ):
            _move_optimizer_state(optimizer, self.device)
        self.update_count = int(state["update_count"])
        self._restore_target_mechanical_bases()
        self._restore_trainable_boundaries()

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["gaze_processor"] = {
            "window_steps": self.gaze_window_steps,
            "mild_threshold": self.gaze_mild_threshold,
            "attachment": "single_processed_input_column",
        }
        return state
