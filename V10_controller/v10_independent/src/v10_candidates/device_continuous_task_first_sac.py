"""Device-aware execution for the frozen continuous task-first SAC topology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from .continuous_task_first_sac import (
    ContinuousPolicyDecision,
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSAC,
    TaskMode,
)


def resolve_torch_device(requested: str | torch.device) -> torch.device:
    """Resolve an explicit CPU/CUDA/auto request without silent fallback."""

    value = str(requested).strip().lower()
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu, cuda, or auto")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch build cannot use CUDA")
    return torch.device(value)


@dataclass(frozen=True)
class _DeviceBatchView:
    batch: ContinuousTaskFirstBatch
    device: torch.device

    def tensors(self) -> dict[str, torch.Tensor]:
        return self.batch.tensors(self.device)


def _move_optimizer_state(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    for state in optimizer.state.values():
        for key, value in tuple(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


class DeviceContinuousTaskFirstSAC(ContinuousTaskFirstSAC):
    """The approved learner with explicit placement, not a new algorithm."""

    def __init__(self, *args: Any, device: str | torch.device = "auto", **kwargs: Any):
        learning_rate = float(kwargs.get("learning_rate", 3e-4))
        super().__init__(*args, **kwargs)
        self.device = resolve_torch_device(device)
        self.networks.to(self.device)
        self.target_tracking_critics.to(self.device)
        self.target_therapeutic_critics.to(self.device)
        self.log_alpha = nn.Parameter(self.log_alpha.detach().to(self.device))

        # Rebuild fresh optimizers after placement so every parameter and future
        # state tensor is owned by the resolved device.
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=learning_rate
        )
        self.tracking_optimizer = torch.optim.Adam(
            self.tracking_critics.parameters(), lr=learning_rate
        )
        self.therapeutic_optimizer = torch.optim.Adam(
            self.therapeutic_critics.parameters(), lr=learning_rate
        )
        self.alpha_optimizer = torch.optim.Adam((self.log_alpha,), lr=learning_rate)

    def decide(
        self,
        observations: np.ndarray,
        previous_actions: np.ndarray,
        valid: np.ndarray,
        *,
        mode: TaskMode,
        current_applied_residual: float,
        deterministic: bool,
    ) -> ContinuousPolicyDecision:
        obs = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        previous = torch.as_tensor(
            previous_actions, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        mask = torch.as_tensor(
            valid, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return self._decide_from_tensors(
            obs,
            previous,
            mask,
            mode=mode,
            current_applied_residual=float(current_applied_residual),
            deterministic=deterministic,
        )

    def update(self, batch: ContinuousTaskFirstBatch):
        return super().update(_DeviceBatchView(batch, self.device))

    def load_inference_state(self, state: dict[str, Any]) -> None:
        """Load only modules needed by a frozen complete-episode worker."""

        self.actor.load_state_dict(state["actor"])
        self.tracking_critics.load_state_dict(state["tracking_critics"])
        self.therapeutic_critics.load_state_dict(state["therapeutic_critics"])
        self.actor.eval()
        self.tracking_critics.eval()
        self.therapeutic_critics.eval()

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

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["training_device"] = str(self.device)
        return state
